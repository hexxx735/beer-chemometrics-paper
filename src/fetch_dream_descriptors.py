"""
Fetch DREAM Olfaction (Keller et al., Science 2017 / BMC Neurosci 2016)
Perceptual Matrix + Dragon Molecular Descriptors from public GitHub mirrors.
"""

import os
import json
import urllib.request

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DREAM_DIR = os.path.join(PROJECT_DIR, "data", "external", "dream_olfaction")
os.makedirs(DREAM_DIR, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Chemometrics-Benchmark-Fetcher)"}


def fetch_url(url, dst=None, timeout=120):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if dst:
        with open(dst, "wb") as f:
            f.write(data)
    return data


def main():
    # 1. Fetch official BMC Neuroscience 2016 full perceptual table from pyrfume/pyrfume-data
    xl_dst = os.path.join(DREAM_DIR, "12868_2016_287_MOESM1_ESM.xlsx")
    if not os.path.exists(xl_dst):
        url_xl = "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/keller_2016/12868_2016_287_MOESM1_ESM.xlsx"
        fetch_url(url_xl, xl_dst)
        print(f"OK: 12868_2016_287_MOESM1_ESM.xlsx ({os.path.getsize(xl_dst):,} bytes)")

    # 2. Fetch molecular_descriptors_data.txt (4,869 Dragon descriptors for all 476 DREAM molecules)
    desc_candidates = [
        "https://raw.githubusercontent.com/Hongyang449/olfaction_prediction_manuscript/master/data/molecular_descriptors_data.txt",
        "https://raw.githubusercontent.com/RayValery/Olfaction-Emotion-Prediction/master/data/molecular_descriptors_data.txt",
        "https://raw.githubusercontent.com/RayValery/Olfaction-Emotion-Prediction/main/data/molecular_descriptors_data.txt",
        "https://raw.githubusercontent.com/monogenea/olfactionPrediction/master/molecular_descriptors_data.txt",
        "https://raw.githubusercontent.com/monogenea/olfactionPrediction/master/data/molecular_descriptors_data.txt",
        "https://raw.githubusercontent.com/dream-olfaction/olfaction-prediction/master/data/molecular_descriptors_data.txt",
    ]
    desc_dst = os.path.join(DREAM_DIR, "molecular_descriptors_data.txt")
    got_desc = False
    for url in desc_candidates:
        try:
            fetch_url(url, desc_dst)
            if os.path.getsize(desc_dst) > 100_000:
                print(f"OK: molecular_descriptors_data.txt from {url} ({os.path.getsize(desc_dst):,} bytes)")
                got_desc = True
                break
        except Exception as e:
            print(f"  Miss {url}: {e}")

    # Also try TrainSet.txt if available as clean backup/cross-check
    train_candidates = [
        "https://raw.githubusercontent.com/Hongyang449/olfaction_prediction_manuscript/master/data/TrainSet.txt",
        "https://raw.githubusercontent.com/RayValery/Olfaction-Emotion-Prediction/master/data/TrainSet.txt",
        "https://raw.githubusercontent.com/monogenea/olfactionPrediction/master/TrainSet.txt",
        "https://raw.githubusercontent.com/monogenea/olfactionPrediction/master/data/TrainSet.txt",
    ]
    train_dst = os.path.join(DREAM_DIR, "TrainSet.txt")
    for url in train_candidates:
        try:
            fetch_url(url, train_dst)
            if os.path.getsize(train_dst) > 50_000:
                print(f"OK: TrainSet.txt from {url} ({os.path.getsize(train_dst):,} bytes)")
                break
        except Exception as e:
            print(f"  Miss {url}: {e}")

    # If descriptors not found directly, list repo contents of Hongyang449 and RayValery via GitHub API
    if not got_desc:
        for repo in ["Hongyang449/olfaction_prediction_manuscript", "RayValery/Olfaction-Emotion-Prediction", "monogenea/olfactionPrediction"]:
            try:
                tree = json.loads(fetch_url(f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1").decode())
                hits = [x["path"] for x in tree.get("tree", []) if "descriptor" in x["path"].lower() or "train" in x["path"].lower() or "mordred" in x["path"].lower()]
                print(f"  Repo {repo} hits:", hits[:15])
            except Exception as e:
                print(f"  Repo {repo} err: {e}")


if __name__ == "__main__":
    main()
