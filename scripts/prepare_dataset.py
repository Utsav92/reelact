"""Prepare evaluation data. Licences apply; nothing is redistributed by this repo.

  python scripts/prepare_dataset.py synthetic
  python scripts/prepare_dataset.py davis --accept-license
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAVIS = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
MANUAL = {"sa-v": "https://ai.meta.com/datasets/segment-anything-video/", "youtube-vos": "https://youtube-vos.org/",
          "ego4d": "https://ego4d-data.org/", "viton-hd": "https://github.com/shadow2496/VITON-HD",
          "dresscode": "https://github.com/aimagelab/dress-code", "coco": "https://cocodataset.org/"}

parser = argparse.ArgumentParser()
parser.add_argument("name", choices=["synthetic", "davis", *MANUAL])
parser.add_argument("--accept-license", action="store_true")
args = parser.parse_args()
if args.name == "synthetic":
    import runpy
    runpy.run_path(str(ROOT / "scripts/synthetic.py"), run_name="__main__")
elif args.name == "davis":
    if not args.accept_license:
        sys.exit("Read https://davischallenge.org/ terms, then rerun with --accept-license.")
    target = ROOT / "data/datasets"
    target.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target).free < 3e9:
        sys.exit("Need about 3 GB free.")
    archive = target / "davis.zip"
    urllib.request.urlretrieve(DAVIS, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    archive.unlink()
    print("Extracted to", target / "DAVIS")
else:
    print(f"{args.name} needs registration or manual terms: {MANUAL[args.name]}")
