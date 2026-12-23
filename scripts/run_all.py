"""Run the whole pipeline, then score three example applicants.

    python scripts/run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from credit_risk import score, train  # noqa: E402

if __name__ == "__main__":
    train.main()
    print()
    score.main(["--example"])
