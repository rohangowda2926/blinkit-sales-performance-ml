"""Download the public Kaggle campaign CSV and run the held-out baseline.

The source CSV stays in KaggleHub's cache and is not committed to this repo.
"""

import json
from pathlib import Path

import kagglehub

from src.train import train

HANDLE = "akxiit/blinkit-sales-dataset"
FILENAME = "blinkit_marketing_performance.csv"


def main():
    downloaded = Path(kagglehub.dataset_download(HANDLE, path=FILENAME))
    if not downloaded.is_file() or downloaded.name != FILENAME:
        raise FileNotFoundError(f"Expected {FILENAME} from {HANDLE}; got {downloaded}")
    result = train(downloaded, Path("artifacts"))
    print(json.dumps({"dataset_handle": HANDLE, "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
