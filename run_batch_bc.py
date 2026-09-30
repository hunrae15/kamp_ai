import subprocess
import sys

# Ensure UTF-8 output encoding on Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

models = ['M4-B', 'M4-C']

for m in models:
    print(f"\n" + "="*70)
    print(f"🚀 [Batch Runner] Starting Seed Repetition: {m}")
    print("="*70 + "\n")
    cmd = [sys.executable, 'run_seed_04.py', '--model', m]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"❌ Error occurred while running {m}! (Returncode: {res.returncode})")
        sys.exit(res.returncode)
    print(f"\n✅ [Batch Runner] Finished {m} successfully!\n")

print("\n" + "="*70)
print("🎉 [Batch Runner] ALL SEED EXPERIMENTS (M4-B & M4-C) COMPLETED!")
print("="*70)
