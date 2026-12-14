"""
download_cwru.py — fetch the 10 CWRU bearing recordings used in this project.

Source: Case Western Reserve University Bearing Data Center
        https://engineering.case.edu/bearingdatacenter
Subset: 12 kHz drive-end accelerometer, 0 HP motor load (~1797 rpm)
        1 normal baseline + 9 drive-end faults
        (inner race / ball / outer race @ 6:00, each at 0.007", 0.014", 0.021")

The .mat files are NOT redistributed in this repository. Run this script once
from the repository root:

    python data/download_cwru.py

Files land in data/cwru_raw/ with the names expected by
training/02_preprocessing.ipynb. Already-downloaded files are skipped.
If a URL stops working, download the same file numbers manually from the
"Download a Data File" pages of the Bearing Data Center site.
"""

from pathlib import Path
import urllib.request

OUT_DIR = Path(__file__).resolve().parent / "cwru_raw"

BASE = "https://engineering.case.edu/sites/default/files/"

# (local filename, CWRU file number, label, description)
FILES = [
    ("normal_0.mat", "97",  "Normal", "Normal baseline, 0 HP"),
    ("IR007_0.mat",  "105", "IR007",  "Inner race 0.007 in"),
    ("IR014_0.mat",  "169", "IR014",  "Inner race 0.014 in"),
    ("IR021_0.mat",  "209", "IR021",  "Inner race 0.021 in"),
    ("B007_0.mat",   "118", "B007",   "Ball 0.007 in"),
    ("B014_0.mat",   "185", "B014",   "Ball 0.014 in"),
    ("B021_0.mat",   "222", "B021",   "Ball 0.021 in"),
    ("OR007_0.mat",  "130", "OR007",  "Outer race (6:00) 0.007 in"),
    ("OR014_0.mat",  "197", "OR014",  "Outer race (6:00) 0.014 in"),
    ("OR021_0.mat",  "234", "OR021",  "Outer race (6:00) 0.021 in"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, num, label, desc in FILES:
        dest = OUT_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {fname} already present")
            continue
        url = f"{BASE}{num}.mat"
        print(f"[get ] {label:6s} {desc:28s} <- {url}")
        urllib.request.urlretrieve(url, dest)
    print(f"\nDone. {len(FILES)} files in {OUT_DIR}")


if __name__ == "__main__":
    main()
