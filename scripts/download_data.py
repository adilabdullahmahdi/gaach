"""Download the BanglaKnight train/dev/devtest CSVs into data/."""
from pathlib import Path

import requests

BASE = "https://banglaknight.github.io/data/files/"
FILES = ["train.csv", "dev.csv", "devtest.csv", "sample_submission.zip"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES:
        dest = DATA_DIR / name
        if dest.exists():
            print(f"skip {name} (exists)")
            continue
        r = requests.get(BASE + name, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"saved {dest} ({len(r.content):,} bytes)")


if __name__ == "__main__":
    main()
