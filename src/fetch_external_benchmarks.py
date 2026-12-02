"""
Fetch Verified Public External Benchmark Datasets for Cross-Dataset Validation (Route A)
========================================================================================
Downloads directly from official public archives:
1. UCI Wine Quality (Cortez et al., 2009):
   - winequality-red.csv (n=1,599)
   - winequality-white.csv (n=4,898)
2. DREAM Olfaction / Keller et al. (Science 2017 / BMC Neurosci 2016) from pyrfume/pyrfume-data:
   - behavior + stimuli + molecules tables from keller_2016/
   - precomputed physicochemical molecular descriptors (mordred / dragon / features) from pyrfume-data
"""

import os
import json
import urllib.request
import urllib.error

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(PROJECT_DIR, "data", "external")
WINE_DIR = os.path.join(EXT_DIR, "wine_quality")
DREAM_DIR = os.path.join(EXT_DIR, "dream_olfaction")
os.makedirs(WINE_DIR, exist_ok=True)
os.makedirs(DREAM_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Chemometrics-Benchmark-Fetcher)"}


def fetch_url(url, dest_path=None, timeout=60):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if dest_path:
        with open(dest_path, "wb") as f:
            f.write(data)
    return data


def fetch_wine():
    urls = {
        "winequality-red.csv": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
        "winequality-white.csv": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
    }
    print("=== Fetching UCI Wine Quality ===")
    for fn, url in urls.items():
        dst = os.path.join(WINE_DIR, fn)
        fetch_url(url, dst)
        print(f"  OK: {fn} ({os.path.getsize(dst):,} bytes)")


def github_ls(path):
    url = f"https://api.github.com/repos/pyrfume/pyrfume-data/contents/{path}"
    raw = fetch_url(url)
    return json.loads(raw.decode("utf-8"))


def fetch_dream():
    print("\n=== Fetching DREAM Olfaction (pyrfume/pyrfume-data: keller_2016) ===")
    keller_items = github_ls("keller_2016")
    print("  keller_2016 files:", [(x["name"], x["size"]) for x in keller_items])
    for item in keller_items:
        name = item["name"]
        if name.endswith(".csv") and item["size"] < 50_000_000 and item.get("download_url"):
            dst = os.path.join(DREAM_DIR, name)
            fetch_url(item["download_url"], dst)
            print(f"  OK: keller_2016/{name} ({os.path.getsize(dst):,} bytes)")

    # Check shared feature directories (mordred / dragon / morgan / molecules)
    for folder in ["mordred", "dragon", "molecules"]:
        try:
            items = github_ls(folder)
            print(f"  {folder}/ files:", [(x["name"], x["size"]) for x in items])
            for item in items:
                name = item["name"]
                if (name.endswith(".csv") or name.endswith(".csv.gz")) and item["size"] < 80_000_000 and item.get("download_url"):
                    # Download mordred or dragon feature table (skip massive >80MB files)
                    if any(k in name.lower() for k in ["feature", "mordred", "dragon", "molecule"]):
                        dst = os.path.join(DREAM_DIR, f"{folder}_{name}")
                        fetch_url(item["download_url"], dst, timeout=120)
                        print(f"  OK: {folder}/{name} ({os.path.getsize(dst):,} bytes)")
        except Exception as e:
            print(f"  Skip {folder}/: {e}")


if __name__ == "__main__":
    fetch_wine()
    fetch_dream()
    print("\nAll external benchmark downloads complete!")
