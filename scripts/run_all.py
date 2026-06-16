#!/usr/bin/env python3
"""
XpookyNet — Run All
=====================
Master script that executes the complete XpookyNet research pipeline:

1. Generate two-qubit dataset
2. Train binary classifier + EoF regressor
3. Generate three-qubit dataset
4. Train multi-class classifier
5. Evaluate noise robustness
6. Evaluate incomplete tomography
7. Generate quantum circuit visualizations
8. Print summary report

Usage:
    python scripts/run_all.py [--quick] [--model xpookynet|extended]
"""

import sys
import os
import subprocess
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_script(script_name, extra_args=None):
    """Run a script and print its output in real-time."""
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "scripts", script_name)]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n{'━' * 70}")
    print(f"  Running: {' '.join(cmd)}")
    print(f"{'━' * 70}\n")

    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n  ⚠ Script {script_name} exited with code {result.returncode}")
        return False
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run complete XpookyNet pipeline")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode with reduced datasets and epochs")
    parser.add_argument("--model", choices=["xpookynet", "extended"],
                        default="xpookynet")
    parser.add_argument("--skip-three-qubit", action="store_true")
    args = parser.parse_args()

    quick_flag = ["--quick"] if args.quick else []
    model_flag = ["--model", args.model]

    total_start = time.time()

    print("╔" + "═" * 68 + "╗")
    print("║" + "  XpookyNet — Complete Research Pipeline".center(68) + "║")
    print("║" + "  Quantum Entanglement Detection via CNNs".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print(f"\n  Mode:  {'QUICK (reduced)' if args.quick else 'FULL'}")
    print(f"  Model: {args.model}")

    steps = [
        ("Step 1: Generate two-qubit dataset",
         "generate_two_qubit_data.py", quick_flag),
        ("Step 2: Train two-qubit models",
         "train_two_qubit.py", model_flag + quick_flag),
    ]

    if not args.skip_three_qubit:
        steps.extend([
            ("Step 3: Generate three-qubit dataset",
             "generate_three_qubit_data.py", quick_flag),
            ("Step 4: Train three-qubit classifier",
             "train_three_qubit.py", model_flag + quick_flag),
        ])

    steps.extend([
        ("Step 5: Evaluate noise robustness",
         "evaluate_noise.py", quick_flag),
        ("Step 6: Evaluate incomplete tomography",
         "evaluate_tomography.py", quick_flag),
    ])

    for i, (desc, script, extra) in enumerate(steps):
        print(f"\n\n{'█' * 70}")
        print(f"  {desc}")
        print(f"{'█' * 70}")
        success = run_script(script, extra)
        if not success:
            print(f"\n  Pipeline stopped at: {desc}")
            sys.exit(1)

    total_time = time.time() - total_start
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print(f"\n\n{'╔' + '═' * 68 + '╗'}")
    print(f"{'║' + '  Pipeline Complete!'.center(68) + '║'}")
    print(f"{'║' + f'  Total time: {hours}h {minutes}m {seconds}s'.center(68) + '║'}")
    print(f"{'╚' + '═' * 68 + '╝'}")


if __name__ == "__main__":
    main()
