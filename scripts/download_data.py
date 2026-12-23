"""Download the Kaggle credit risk data set into data/raw/.

Data set: https://www.kaggle.com/datasets/laotse/credit-risk-dataset

You need a Kaggle API token:
  1. Sign in at kaggle.com, open Settings, and under "API" click "Generate New Token".
  2. Either save the token text to ~/.kaggle/access_token, or set it for this session:
       PowerShell:  $env:KAGGLE_API_TOKEN = "<your token>"
       bash:        export KAGGLE_API_TOKEN="<your token>"
     (The older kaggle.json file with username and key also still works.)
  3. Run:  python scripts/download_data.py

If you already have the CSV somewhere, copy it instead:
  python scripts/download_data.py --from path/to/credit_risk_dataset.csv
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DATASET = "laotse/credit-risk-dataset"
FILENAME = "credit_risk_dataset.csv"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, help="copy an existing CSV instead of downloading")
    ap.add_argument("--force", action="store_true", help="download again even if the file is already there")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / FILENAME

    if args.src:
        shutil.copyfile(args.src, target)
        print(f"Copied {args.src} -> {target}")
        return 0

    if target.exists() and not args.force:
        print(f"{target} already exists. Use --force to download it again.")
        return 0

    # Download into a temporary folder first, then copy the CSV into place.
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET, "-p", tmp, "--unzip"]
        print("Running:", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"Download failed ({exc}). Check your Kaggle token (see the top of this file).", file=sys.stderr)
            return 1
        found = list(Path(tmp).rglob(FILENAME))
        if not found:
            print(f"{FILENAME} was not in the download.", file=sys.stderr)
            return 1
        shutil.copyfile(found[0], target)
    print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
