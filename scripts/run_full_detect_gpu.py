"""Run full 214-page 5-fold ComicTextDetector evaluation (intended for Colab/Kaggle GPU).

Usage:
    python scripts/run_full_detect_gpu.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 5-fold detection across all 214 pages.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path.")
    args = parser.parse_args()

    for fold in range(5):
        cmd = [
            sys.executable,
            "-m",
            "mantraindic.cli",
            "eval",
            "--stage",
            "detect",
            "--fold",
            str(fold),
            "--config",
            args.config,
        ]
        print(f"Running fold {fold}: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
