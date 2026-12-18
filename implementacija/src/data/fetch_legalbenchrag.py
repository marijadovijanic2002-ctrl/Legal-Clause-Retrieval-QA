"""Download the LegalBench-RAG data package and extract it for the loader.

The package is the Dropbox folder linked from the README of
https://github.com/zeroentropy-ai/legalbenchrag; Dropbox serves the whole
folder as one zip when the link ends in ``dl=1``. Entries are extracted to
``data/raw/legalbenchrag/{corpus,benchmarks}``. File names with characters
Windows forbids are stored with ``to_disk_name`` (see the loader), so the
same folder reads identically from Windows and from WSL.

    python -m src.data.fetch_legalbenchrag            # download and extract
    python -m src.data.fetch_legalbenchrag --zip path  # extract a zip already downloaded
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.data.legalbenchrag_loader import RAW_DIR, to_disk_name

URL = (
    "https://www.dropbox.com/scl/fo/r7xfa5i3hdsbxex1w6amw/AID389Olvtm-ZLTKAPrw6k4"
    "?rlkey=5n8zrbk4c08lbit3iiexofmwg&st=0hu354cq&dl=1"
)
ZIP_PATH = RAW_DIR / "legalbenchrag_data.zip"
TOP_LEVEL = {"corpus", "benchmarks"}


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    partial.replace(target)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member_path(name: str) -> PurePosixPath | None:
    """The relative path an entry extracts to, or None for directory entries.
    Refuses absolute paths, ``..`` and anything outside corpus/ and benchmarks/."""
    parts = [p for p in name.split("/") if p]
    if not parts or name.endswith("/"):
        return None
    if ".." in parts or parts[0] not in TOP_LEVEL:
        raise ValueError(f"Unexpected entry in the data package: {name!r}")
    return PurePosixPath(*[to_disk_name(p) for p in parts])


def extract(zip_path: Path, out_dir: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            relative = safe_member_path(info.filename)
            if relative is None:
                continue
            target = out_dir.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, help="extract this zip instead of downloading")
    args = parser.parse_args()

    zip_path = args.zip
    if zip_path is None:
        zip_path = ZIP_PATH
        print(f"Downloading LegalBench-RAG to {zip_path} ...")
        download(URL, zip_path)
    if not zipfile.is_zipfile(zip_path):
        sys.exit(f"{zip_path} is not a zip; Dropbox may have served a page instead of the folder.")
    print(f"sha256 {sha256_file(zip_path)}  {zip_path}")
    n = extract(zip_path, RAW_DIR)
    print(f"Extracted {n} files to {RAW_DIR}/{{corpus,benchmarks}}")


if __name__ == "__main__":
    main()
