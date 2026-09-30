import os
import sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import time
import json
import shutil
import hashlib
from pathlib import Path
import pandas as pd
import yaml
import torch
import ultralytics
from ultralytics import YOLO

MODEL = "M4-T"
SEEDS = [1, 2]
SEEN = {'M2': 'D', 'M3': 'D,L,B,F,C,T', 'M4-L': 'D,B,F,C,T', 'M4-B': 'D,L,F,C,T', 'M4-F': 'D,L,B,C,T', 'M4-C': 'D,L,B,F,T', 'M4-T': 'D,L,B,F,C'}[MODEL]

BASE_DIR = Path(__file__).resolve().parent
RUNS = BASE_DIR / 'runs'
YOLO_DIR = BASE_DIR / 'yolo'
SRC = BASE_DIR
RUNS.mkdir(exist_ok=True)

DATA_YAML = YOLO_DIR / f'data_ok25_{MODEL}.yaml'
assert DATA_YAML.exists(), f"Missing {DATA_YAML}"

TRAIN_ARGS = dict(
    epochs=30, batch=16, imgsz=640, deterministic=True, optimizer='auto',
    lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0,
    close_mosaic=10, amp=True, workers=2, patience=100,
    mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.1, degrees=5.0, translate=0.1, scale=0.5,
    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, erasing=0.4,
)

BASE_ENV = dict(
    model=MODEL,
    ultralytics=ultralytics.__version__,
    torch=torch.__version__,
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
)

# Load 06 evaluate module
import importlib.util
spec = importlib.util.spec_from_file_location('ev06', str(SRC / '06_evaluate.py'))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()

def outputs(run):
    tag = f'yolo_{run}'
    return [
        RUNS / run,
        RUNS / f'env_{run}.json',
        RUNS / f'preds_{tag}.csv',
        RUNS / f'eval_{tag}',
        RUNS / f'preds_synth_{tag}.csv',
        RUNS / f'eval_synth_v2_{tag}'
    ]

def run_seed(seed):
    run = f'{MODEL}_s{seed}'
    tag = f'yolo_{run}'
    
    out_files = outputs(run)
    have = [p.exists() for p in out_files]
    if all(have):
        print(f'[{run}] All output files already exist. Loading existing summary...')
        try:
            env_data = json.load(open(RUNS / f'env_{run}.json', encoding='utf-8'))
            m06 = json.load(open(RUNS / f'eval_{tag}' / 'metrics.json', encoding='utf-8'))['val 99.5% 임계값']
            m09 = json.load(open(RUNS / f'eval_synth_v2_{tag}' / 'metrics.json', encoding='utf-8'))
            fam = {k: round(100 * v['recall'], 1) for k, v in m09['family'].items()}
            log_msg = (
                f"[{run}] 완료: 최고 epoch {env_data.get('best_epoch', '-')}, 임계값 {m06['thr']:.5f}, "
                f"test 재현 {100 * m06['test']['recall']:.2f}%, 오탐 {100 * m06['test_fpr']:.2f}%\n"
                f"[{run}] 합성 계열별 재현: {fam}\n"
            )
            return log_msg
        except Exception as e:
            print(f"[{run}] Warning loading existing summary: {e}")
            return None

    target_dir = RUNS / run
    best = target_dir / 'weights' / 'best.pt'
    res_f = target_dir / 'results.csv'

    # Check if model training is already finished (30 epochs)
    training_done = False
    if best.exists() and res_f.exists():
        try:
            res_df = pd.read_csv(res_f)
            if len(res_df) == 30:
                print(f"[{run}] Training is already complete (30 epochs). Reusing existing weights/best.pt.")
                training_done = True
        except Exception:
            pass

    if any(have):
        print(f'[{run}] Partial outputs exist. Cleaning up partial evaluation files...')
        for p, h in zip(out_files, have):
            if h and (p != target_dir or not training_done):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
                    
    env = dict(BASE_ENV, run=run, seed=seed, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    print(f"\n" + "="*60)
    print(f"🚀 Starting Seed Processing: {run} (Seed: {seed})")
    print(f"   Model: {MODEL} | Seen: {SEEN}")
    print(f"   Config: {DATA_YAML}")
    print("="*60 + "\n")
    
    # Train if not already done
    if not training_done:
        shutil.rmtree(target_dir, ignore_errors=True)
        t0 = time.time()
        yolo_model = YOLO('yolov8n.pt')
        yolo_model.train(
            data=str(DATA_YAML),
            project=str(RUNS),
            name=run,
            exist_ok=True,
            device=0,
            seed=seed,
            **TRAIN_ARGS
        )
        t_train = time.time() - t0
        env['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n✅ [{run}] Training completed in {t_train / 60:.2f} minutes.")
    else:
        env['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n✅ [{run}] Skipping training (already completed 30 epochs).")
    
    # Verify completion
    res = pd.read_csv(res_f)
    assert len(res) == 30, f'30 epochs incomplete: {len(res)} epochs found'
    args = yaml.safe_load(open(target_dir / 'args.yaml', encoding='utf-8'))
    assert Path(args['data']).name == f'data_ok25_{MODEL}.yaml', args['data']
    assert args['seed'] == seed, args['seed']
    diff = {k: (args[k], v) for k, v in TRAIN_ARGS.items() if k in args and args[k] != v}
    assert not diff, f'Args difference: {diff}'
    env.update(best_epoch=int(res['metrics/mAP50-95(B)'].idxmax()) + 1, best_md5=md5(best))

    # Evaluate 06 (Standard val/test/ctrl)
    print(f"[{run}] Running 06_evaluate.py...")
    pred_06 = RUNS / f'preds_{tag}.csv'
    eval_06 = RUNS / f'eval_{tag}'
    ev.predict_yolo(str(best), str(YOLO_DIR), str(pred_06))
    ev.evaluate(Path(pred_06), Path(YOLO_DIR), tag, Path(eval_06))

    # Evaluate 09 (Synthetic v2 with --match mask_or_box)
    print(f"[{run}] Running 09_evaluate_synth.py (--match mask_or_box)...")
    pred_synth = RUNS / f'preds_synth_{tag}.csv'
    eval_synth_v2 = RUNS / f'eval_synth_v2_{tag}'
    
    import subprocess
    cmd = [
        sys.executable, str(SRC / '09_evaluate_synth.py'),
        '--predict-yolo', str(best),
        '--pred', str(pred_synth),
        '--yolo', str(YOLO_DIR),
        '--metrics', str(eval_06 / 'metrics.json'),
        '--name', tag,
        '--seen', SEEN,
        '--match', 'mask_or_box',
        '--out', str(eval_synth_v2)
    ]
    subprocess.run(cmd, check=True)
    
    # Write env_<run>.json
    env_json_path = RUNS / f'env_{run}.json'
    json.dump(env, open(env_json_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # Print summary metrics
    m06 = json.load(open(eval_06 / 'metrics.json', encoding='utf-8'))['val 99.5% 임계값']
    m09 = json.load(open(eval_synth_v2 / 'metrics.json', encoding='utf-8'))
    fam = {k: round(100 * v['recall'], 1) for k, v in m09['family'].items()}
    
    log_msg = (
        f"[{run}] 완료: 최고 epoch {env['best_epoch']}, 임계값 {m06['thr']:.5f}, "
        f"test 재현 {100 * m06['test']['recall']:.2f}%, 오탐 {100 * m06['test_fpr']:.2f}%\n"
        f"[{run}] 합성 계열별 재현: {fam}\n"
    )
    print(log_msg)
    return log_msg

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run 04 seed repetition experiment locally on RTX 5060 Ti")
    parser.add_argument('--model', type=str, default='M4-T', choices=['M2', 'M3', 'M4-L', 'M4-B', 'M4-F', 'M4-C', 'M4-T'], help="Model name (e.g. M4-T, M4-B, M4-C)")
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2], help="Seeds to run")
    args = parser.parse_args()

    global MODEL, SEEN, SEEDS, DATA_YAML, BASE_ENV
    MODEL = args.model
    SEEDS = args.seeds
    SEEN = {'M2': 'D', 'M3': 'D,L,B,F,C,T', 'M4-L': 'D,B,F,C,T', 'M4-B': 'D,L,F,C,T', 'M4-F': 'D,L,B,C,T', 'M4-C': 'D,L,B,F,T', 'M4-T': 'D,L,B,F,C'}[MODEL]
    DATA_YAML = YOLO_DIR / f'data_ok25_{MODEL}.yaml'
    BASE_ENV['model'] = MODEL

    logs = []
    for s in SEEDS:
        log = run_seed(s)
        if log:
            logs.append(log)
    print(f"\n🎉 모든 seed 완료: {[f'{MODEL}_s{s}' for s in SEEDS]}")
    
    # Update 04_seed_<MODEL>.ipynb with execution log
    nb_path = BASE_DIR / f'04_seed_{MODEL}.ipynb'
    if nb_path.exists():
        try:
            with open(nb_path, 'r', encoding='utf-8') as f:
                nb = json.load(f)
            if len(nb['cells']) > 12:
                nb['cells'][12]['outputs'] = [
                    {
                        'output_type': 'stream',
                        'name': 'stdout',
                        'text': logs + [f"모든 seed 완료: {[f'{MODEL}_s{s}' for s in SEEDS]}\n"]
                    }
                ]
            with open(nb_path, 'w', encoding='utf-8') as f:
                json.dump(nb, f, indent=1, ensure_ascii=False)
            print(f"Updated {nb_path.name} with cell execution results.")
        except Exception as e:
            print("Note: Could not update ipynb outputs:", e)

if __name__ == '__main__':
    main()

