"""
Downloads Kaggle Playground S4E5 train.csv into data/raw/train.csv.
Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables or ~/.kaggle/kaggle.json.
"""
import os
import subprocess
import sys
from pathlib import Path


def main():
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "train.csv"
    if target.exists() and target.stat().st_size > 0:
        print(f"[OK] {target} already exists ({target.stat().st_size} bytes).")
        return

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists() and not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        print("Kaggle credentials not found.")
        print("Set KAGGLE_USERNAME and KAGGLE_KEY or place kaggle.json in ~/.kaggle/kaggle.json")
        sys.exit(1)

    cmd = [
        "kaggle", "competitions", "download",
        "-c", "playground-series-s4e5",
        "-f", "train.csv",
        "-p", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    print(f"[OK] Downloaded {target}")


if __name__ == "__main__":
    main()
