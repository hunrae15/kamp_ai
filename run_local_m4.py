import os
import sys
import time
import argparse
import shutil
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

SEEN_MAP = {
    'M3': 'D,L,B,F,C,T',
    'M4-L': 'D,B,F,C,T',
    'M4-T': 'D,L,B,F,C',
    'M4-F': 'D,L,B,C,T',
    'M4-B': 'D,L,F,C,T',
    'M4-C': 'D,L,B,F,T'
}

def train_and_eval(model_name: str):
    base_dir = Path(__file__).resolve().parent
    yolo_dir = base_dir / 'yolo'
    runs_dir = base_dir / 'runs'
    runs_dir.mkdir(exist_ok=True)
    
    seen = SEEN_MAP.get(model_name)
    if not seen:
        raise ValueError(f"Unknown model name: {model_name}. Allowed: {list(SEEN_MAP.keys())}")
        
    yaml_path = yolo_dir / f'data_ok25_{model_name}_local.yaml'
    if not yaml_path.exists():
        # Fallback to standard yaml if local not yet generated
        yaml_path = yolo_dir / f'data_ok25_{model_name}.yaml'
        
    print(f"\n=======================================================")
    print(f"🚀 Starting Local Training: {model_name}")
    print(f"   Seen Families: {seen}")
    print(f"   Data Config  : {yaml_path}")
    print(f"   Target Runs  : {runs_dir / model_name}")
    print(f"=======================================================\n")
    
    # 1. Training Arguments (Exact match to Colab baseline & M4-L)
    train_args = dict(
        data=str(yaml_path),
        epochs=30,
        batch=16,
        imgsz=640,
        seed=0,
        deterministic=True,
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        pose=12.0,
        kobj=1.0,
        label_smoothing=0.0,
        nbs=64,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        bgr=0.0,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        auto_augment='randaugment',
        erasing=0.4,
        crop_fraction=1.0,
        val=True,
        save=True,
        save_period=-1,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        workers=2,
        device=0,
        project=str(runs_dir),
        name=model_name
    )
    
    t0 = time.time()
    model = YOLO('yolo11n.pt')
    model.train(**train_args)
    t_train = time.time() - t0
    print(f"\n✅ Training completed in {t_train / 60:.2f} minutes!")
    
    best_pt = runs_dir / model_name / 'weights' / 'best.pt'
    assert best_pt.exists(), f"Weights not found at {best_pt}"
    
    # 2. Evaluation with 06_evaluate.py
    tag = f'yolo_{model_name}'
    pred06 = runs_dir / f'preds_{tag}.csv'
    eval06_dir = runs_dir / f'eval_{tag}'
    
    import importlib.util
    ev06_path = base_dir / '06_evaluate.py'
    if ev06_path.exists():
        print(f"\n📊 Running 06_evaluate.py...")
        spec = importlib.util.spec_from_file_location('ev06', str(ev06_path))
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        
        ev.predict_yolo(str(best_pt), str(yolo_dir), str(pred06))
        ev.evaluate(Path(pred06), Path(yolo_dir), tag, Path(eval06_dir))
        print(f"✅ 06 Evaluation completed. Results in {eval06_dir}")
        
    # 3. Evaluation with 09_evaluate_synth.py
    pred09 = runs_dir / f'preds_synth_{tag}.csv'
    eval09_dir = runs_dir / f'eval_synth_{tag}'
    
    # Check possible locations for 09_evaluate_synth.py
    cand_09 = [base_dir / '09_evaluate_synth.py', base_dir / 'src' / '09_evaluate_synth.py']
    ev09_path = next((p for p in cand_09 if p.exists()), None)
    
    if ev09_path:
        print(f"\n🔬 Running 09_evaluate_synth.py...")
        import subprocess
        metrics_json = eval06_dir / 'metrics.json'
        cmd = [
            sys.executable, str(ev09_path),
            '--predict-yolo', str(best_pt),
            '--pred', str(pred09),
            '--yolo', str(yolo_dir),
            '--metrics', str(metrics_json),
            '--name', tag,
            '--seen', seen,
            '--out', str(eval09_dir)
        ]
        subprocess.run(cmd, check=True)
        summary_md = eval09_dir / 'summary.md'
        if summary_md.exists():
            print("\n" + "="*50)
            print(f"📄 Synthetic Evaluation Summary for {model_name}:")
            print("="*50)
            print(summary_md.read_text(encoding='utf-8'))
    else:
        print(f"\n⚠️ Notice: 09_evaluate_synth.py not found in local workspace.")
        print(f"   Once copied from Drive to kamp_ai/ or kamp_ai/src/, synthetic evaluation can be run directly.")

    print(f"\n🎉 All tasks for {model_name} completed! Outputs saved in: {runs_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run YOLO training and evaluation locally on RTX 5060 Ti")
    parser.add_argument('--model', type=str, required=True, choices=list(SEEN_MAP.keys()), help="Model to train (e.g. M4-T, M4-F)")
    args = parser.parse_args()
    
    train_and_eval(args.model)
