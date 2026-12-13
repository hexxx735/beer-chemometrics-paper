"""Restore the exact evaluation inputs from the prior public snapshot or a local ZIP."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SNAPSHOT = "c057daaf10dd40fedd9ba84bdc483e08ab5ecbd5"
ARCHIVE_URL = f"https://codeload.github.com/hexxx735/beer-chemometrics-paper/zip/{SNAPSHOT}"


def restore(archive):
    expected = {}
    for line in (ROOT / "DATA_SHA256.txt").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", maxsplit=1)
        expected[name] = checksum
    verified = {}
    with ZipFile(archive) as source:
        for member in source.namelist():
            name = member if member.startswith("data/") else member.partition("/")[2]
            if name not in expected:
                continue
            contents = source.read(member)
            if sha256(contents).hexdigest() != expected[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            verified[name] = contents
    if missing := expected.keys() - verified.keys():
        raise ValueError(f"Missing data files in the archive: {', '.join(sorted(missing))}")
    for name, contents in verified.items():
        destination = ROOT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(contents)
    print(f"Restored and verified {len(verified)} benchmark input files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-zip", type=Path, help="Local copy of the original public data archive")
    args = parser.parse_args()
    if args.from_zip:
        restore(args.from_zip)
        return
    with TemporaryDirectory() as temp:
        archive = Path(temp) / "original_snapshot.zip"
        urlretrieve(ARCHIVE_URL, archive)
        restore(archive)


if __name__ == "__main__":
    main()
