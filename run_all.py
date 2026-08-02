"""
ORRERY -- Master Runner
Runs all phases sequentially. Run individual scripts for more control.
Usage: python run_all.py [--phases 0,1,2,3]
"""
import subprocess
import sys
import time
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent

PHASES = {
    0: ("prep_data.py",          "Phase 0 -- Data Prep"),
    1: ("train_arm2_history.py", "Phase 1 -- Arm1 + Arm2 Training"),
    2: ("train_arm3_planets.py", "Phase 2 -- Arm3 Training"),
    3: ("compare_arms.py",       "Phase 3 -- Stats + Figures"),
}

def run_phase(script, label):
    print(f"\n{'='*60}")
    print(f">>  {label}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / script)],
        cwd=str(ROOT),
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n {label} (exit {result.returncode}) -- stopping.")
        sys.exit(result.returncode)
    print(f"\n {label} done in {elapsed:.1f}s")
    return elapsed

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", default="0,1,2,3",
                        help="Comma-separated phase numbers to run (default: 0,1,2,3)")
    args = parser.parse_args()

    phases_to_run = [int(p) for p in args.phases.split(",")]

    total_start = time.time()
    for phase_num in phases_to_run:
        if phase_num not in PHASES:
            print(f"Unknown phase {phase_num}, skipping.")
            continue
        script, label = PHASES[phase_num]
        run_phase(script, label)

    total = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"ALL PHASES COMPLETE in {total/60:.1f} minutes")
    print(f"{'='*60}")
