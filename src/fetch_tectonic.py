"""Fetch official standalone macOS arm64 Tectonic binary into local .tools/ directory."""
import os, json, tarfile, io, urllib.request

TOOLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".tools")
os.makedirs(TOOLS_DIR, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Tectonic-Fetcher)"}

req = urllib.request.Request("https://api.github.com/repos/tectonic-typesetting/tectonic/releases/latest", headers=HEADERS)
rel = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
asset = next(a for a in rel["assets"] if "aarch64-apple-darwin" in a["name"] and a["name"].endswith(".tar.gz"))
print(f"Downloading {asset['name']} ({asset['size']:,} bytes)...")
data = urllib.request.urlopen(urllib.request.Request(asset["browser_download_url"], headers=HEADERS), timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    tf.extractall(TOOLS_DIR)
bin_path = os.path.join(TOOLS_DIR, "tectonic")
os.chmod(bin_path, 0o755)
print("Ready:", bin_path, os.path.getsize(bin_path))
