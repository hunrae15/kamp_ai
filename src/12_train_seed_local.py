"""seed 반복 학습 · 채점을 로컬 GPU로 (notebooks/04_seed_*.ipynb 와 같은 일, 문서 8 12.6절).

노트북과 같은 것: 학습 설정(B2와 동일, seed만 다름), 30 epoch · seed · 데이터 · 설정 확인, 06 · 09(--match mask_or_box) 채점,
결과 이름(runs/<모델>_s<seed>/ 등 6개), env JSON을 마지막에 써서 완료 표시로 쓰는 것, 결과가 다 있으면 건너뛰고 일부만 있으면 멈추는 것.
다른 것: Drive·Colab 대신 로컬 경로. 학습·채점은 runs/_work/ 에서 하고, 끝난 뒤 runs/ 로 옮긴다.
yaml 은 data/yolo 의 것(path: /content/yolo)을 그대로 쓰지 않고 path 만 로컬로 바꾼 사본을 runs/_work/yaml/ 에 만든다(파일 이름은 같다).
--workers (기본 2): Windows 는 데이터 로더 프로세스마다 CUDA 라이브러리를 따로 올려 메모리를 많이 쓴다. workers 8 이면
  가상 메모리가 부족해 멈췄다(WinError 1455, 09-30). workers 는 결과에 영향이 거의 없는 설정이라 줄이고 env 에 기록한다.

사용 (GPU 환경 .venv-gpu):
  .venv-gpu/Scripts/python.exe src/12_train_seed_local.py --model M3            # seed 1, 2
  .venv-gpu/Scripts/python.exe src/12_train_seed_local.py --model M4-L --seeds 2
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEN = {"M2": "D", "M3": "D,L,B,F,C,T", "M4-L": "D,B,F,C,T", "M4-B": "D,L,F,C,T",
        "M4-F": "D,L,B,C,T", "M4-C": "D,L,B,F,T", "M4-T": "D,L,B,F,C"}
TRAIN_ARGS = dict(
    epochs=30, batch=16, imgsz=640, deterministic=True, optimizer="auto",
    lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0,
    close_mosaic=10, amp=True, workers=8, patience=100,
    mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.1, degrees=5.0, translate=0.1, scale=0.5,
    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, erasing=0.4,
)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_data(yolo, model):
    seen = SEEN[model]
    synth = [l.strip() for l in (yolo / f"train_synth_{model}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    real = [l.strip() for l in (yolo / "train_ok25.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    missing = [p for p in synth + real if not (yolo / p).exists()]
    fams = sorted({Path(p).stem.split("_")[1] for p in synth})
    print(f"실제 학습 {len(real)}장 + 합성 {len(synth)}장, 합성 계열 {fams}, 없는 파일 {len(missing)}개")
    assert len(synth) == 1500 and not missing
    assert set(fams) == set(seen.split(",")), "목록 계열이 MODEL과 맞지 않음"


def local_yaml(yolo, model, work):
    src = (yolo / f"data_ok25_{model}.yaml").read_text(encoding="utf-8").splitlines()
    lines = [f"path: {yolo.as_posix()}" if l.startswith("path:") else l for l in src]
    out = work / "yaml" / f"data_ok25_{model}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def outputs(runs, run):
    tag = f"yolo_{run}"
    return [runs / run, runs / f"env_{run}.json", runs / f"preds_{tag}.csv", runs / f"eval_{tag}",
            runs / f"preds_synth_{tag}.csv", runs / f"eval_synth_v2_{tag}"]


def run_seed(model, seed, yolo, runs, device, ev, workers):
    import pandas as pd
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO

    run, tag = f"{model}_s{seed}", f"yolo_{model}_s{seed}"
    have = [p.exists() for p in outputs(runs, run)]
    if all(have):
        print(f"[{run}] runs/에 결과가 모두 있음 → 건너뜀")
        return
    if any(have):
        raise FileExistsError(f"[{run}] runs/에 결과가 일부만 있음: {[str(p) for p, h in zip(outputs(runs, run), have) if h]}. "
                              "확인 후 지우고 다시 실행")
    work = runs / "_work"
    data_yaml = local_yaml(yolo, model, work)
    train_args = dict(TRAIN_ARGS, workers=workers)
    env = dict(model=model, run=run, seed=seed, runner="local", workers=workers, ultralytics=ultralytics.__version__,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0), started=time.strftime("%Y-%m-%d %H:%M:%S"))

    # 학습 (runs/_work/train/<run>)
    local = work / "train" / run
    best, res_f = local / "weights" / "best.pt", local / "results.csv"
    if not (res_f.exists() and len(pd.read_csv(res_f)) == 30 and best.exists()):
        shutil.rmtree(local, ignore_errors=True)
        YOLO("yolov8n.pt").train(data=str(data_yaml), project=str(work / "train"), name=run, exist_ok=True,
                                 device=device, seed=seed, **train_args)
    env["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # 완료 확인
    res = pd.read_csv(res_f)
    assert len(res) == 30, f"30 epoch 미완료: {len(res)}줄"
    args = yaml.safe_load(open(local / "args.yaml", encoding="utf-8"))
    assert Path(args["data"]).name == f"data_ok25_{model}.yaml", args["data"]
    assert args["seed"] == seed, args["seed"]
    diff = {k: (args[k], v) for k, v in train_args.items() if k in args and args[k] != v}
    assert not diff, f"설정이 다름: {diff}"
    env.update(best_epoch=int(res["metrics/mAP50-95(B)"].idxmax()) + 1, best_md5=md5(best))

    # 채점: 06 실제, 09 합성 (임계값 = 06의 val 99.5%)
    sc = work / "score"
    sc.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(sc / f"eval_{tag}", ignore_errors=True)
    shutil.rmtree(sc / f"eval_synth_v2_{tag}", ignore_errors=True)
    ev.predict_yolo(str(best), yolo, sc / f"preds_{tag}.csv", device=device)
    ev.evaluate(sc / f"preds_{tag}.csv", yolo, tag, sc / f"eval_{tag}")
    subprocess.run([sys.executable, str(ROOT / "src/09_evaluate_synth.py"), "--predict-yolo", str(best),
                    "--pred", str(sc / f"preds_synth_{tag}.csv"), "--yolo", str(yolo),
                    "--metrics", str(sc / f"eval_{tag}/metrics.json"), "--name", tag, "--seen", SEEN[model],
                    "--match", "mask_or_box", "--out", str(sc / f"eval_synth_v2_{tag}")],
                   check=True, stdout=subprocess.DEVNULL)

    # runs/ 로 옮기기 (env 는 마지막 = 완료 표시)
    shutil.move(str(local), str(runs / run))
    assert md5(runs / run / "weights" / "best.pt") == env["best_md5"]
    for n in [f"preds_{tag}.csv", f"preds_synth_{tag}.csv", f"eval_{tag}", f"eval_synth_v2_{tag}"]:
        shutil.move(str(sc / n), str(runs / n))
    (runs / f"env_{run}.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")

    m06 = json.loads((runs / f"eval_{tag}/metrics.json").read_text(encoding="utf-8"))["val 99.5% 임계값"]
    m09 = json.loads((runs / f"eval_synth_v2_{tag}/metrics.json").read_text(encoding="utf-8"))
    fam = {k: round(100 * v["recall"], 1) for k, v in m09["family"].items()}
    print(f"[{run}] 완료: 최고 epoch {env['best_epoch']}, 임계값 {m06['thr']:.5f}, "
          f"test 재현율 {100 * m06['test']['recall']:.2f}%, 과검률 {100 * m06['test_fpr']:.2f}%")
    print(f"[{run}] 합성 계열별 재현율: {fam}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SEEN))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--yolo", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2, help="데이터 로더 프로세스 수 (노트북은 8)")
    a = ap.parse_args()

    import torch
    assert torch.cuda.is_available(), "CUDA 를 쓸 수 없음. GPU 환경(.venv-gpu)으로 실행할 것"
    assert "--match" in (ROOT / "src/09_evaluate_synth.py").read_text(encoding="utf-8"), "src/09 가 옛 버전"
    yolo = a.yolo.resolve()
    check_data(yolo, a.model)
    spec = importlib.util.spec_from_file_location("ev06", ROOT / "src/06_evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    for s in a.seeds:
        run_seed(a.model, s, yolo, a.runs.resolve(), a.device, ev, a.workers)
    print("모든 seed 완료:", [f"{a.model}_s{s}" for s in a.seeds])


if __name__ == "__main__":
    main()
