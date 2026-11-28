"""Download the single MM-Fit archive and safely extract only pose/label files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

URL="https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip"
LIMIT=15_000_000_000
ROOT=Path("/workspace/training")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--destination",type=Path,default=ROOT/"data/mmfit")
    args=parser.parse_args()
    dest=args.destination.resolve()
    if not dest.is_relative_to(ROOT):raise ValueError("destination must stay under /workspace/training")
    dest.mkdir(parents=True,exist_ok=True)
    used=int(subprocess.check_output(["du","-sk",str(ROOT)],text=True).split()[0])*1024
    archive=dest/"mm-fit.zip"
    if shutil.disk_usage(dest).free<10_000_000_000:raise RuntimeError("10 GB free space required")
    if used+2_900_000_000>LIMIT:raise RuntimeError("download/extraction would exceed 15 GB cap")
    start=time.monotonic()
    subprocess.run(["curl","-fL","--retry","3","--max-time","3600","-C","-","-o",str(archive),URL],check=True)
    manifest=[]
    with zipfile.ZipFile(archive) as z:
        files=[i for i in z.infolist() if i.filename.endswith(("_pose_2d.npy","_pose_3d.npy","_labels.csv"))]
        if used+archive.stat().st_size+sum(i.file_size for i in files)>LIMIT:
            raise RuntimeError("extraction would exceed disk cap")
        for item in files:
            target=(dest/item.filename).resolve()
            if not target.is_relative_to(dest):raise ValueError("unsafe archive member")
            z.extract(item,dest)
            manifest.append({"name":item.filename,"bytes":item.file_size,"crc32":item.CRC})
    digest=hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):digest.update(chunk)
    (dest/"download-manifest.json").write_text(json.dumps(
        {"source":URL,"sha256":digest.hexdigest(),"files":manifest,
         "seconds":time.monotonic()-start},indent=2)+"\n")
    print(f"Extracted {len(files)} pose/label files. SHA256: {digest.hexdigest()}")

if __name__=="__main__":main()
