"""Download only requested archives; safe selective extraction under training."""
import csv,hashlib,json,shutil,subprocess,urllib.request,zipfile
from pathlib import Path
from sigmate_ai.coach.reference import save_json
ROOT=Path('/workspace/training');DATA=ROOT/'data/rehab'
def guard(extra=0):
 used=int(subprocess.check_output(['du','-sk',str(ROOT)],text=True).split()[0])*1024
 if used+extra>=15_000_000_000:raise RuntimeError('15 GB disk cap: cleanup cached/raw artifacts before retrying')
 return used
def fetch(url,path,checksum=None):
 if path.exists() and checksum and hashlib.file_digest(path.open('rb'),'md5').hexdigest()==checksum:return
 with urllib.request.urlopen(url,timeout=180) as src,path.open('wb') as dst:
  digest=hashlib.md5();total=0
  while True:
   block=src.read(1024*1024)
   if not block:break
   dst.write(block);digest.update(block);total+=len(block)
   if total%(64*1024*1024)==0:guard()
 if checksum and digest.hexdigest()!=checksum:raise ValueError('Checksum mismatch: '+path.name)
def main():
 DATA.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen('https://zenodo.org/api/records/13305826',timeout=60) as f:record=json.load(f)
 save_json(DATA/'record.json',record)
 files={f['key']:f for f in record['files']}
 for name in ['Segmentation.csv','Segmentation.txt','joints_names.txt']:
  f=files[name];fetch(f['links']['self'],DATA/name,f['checksum'].split(':')[-1])
 ids={r['video_id'] for r in csv.DictReader((DATA/'Segmentation.csv').open(),delimiter=';') if r['exercise_id'] in ['3','6']}
 for name in ['2d_joints.zip','3d_joints.zip','videos.zip']:
  if (DATA/(name+'.manifest.json')).exists() and (name!='videos.zip' or (DATA/'extraction-complete.json').exists()):continue
  f=files[name];guard(f['size']);path=DATA/name
  fetch(f['links']['self'],path,f['checksum'].split(':')[-1])
  manifest=[]
  with zipfile.ZipFile(path) as z:
   for member in z.infolist():
    if not any(i in member.filename for i in ids):continue
    if not member.filename.endswith(('.mp4','.npy')):continue
    if '120fps' in member.filename:continue
    manifest.append({'name':member.filename,'bytes':member.file_size})
    if name!='videos.zip':
     dest=DATA/name.removesuffix('.zip')/member.filename
     if not dest.resolve().is_relative_to(DATA.resolve()):raise ValueError('Unsafe zip member')
     guard(member.file_size);dest.parent.mkdir(parents=True,exist_ok=True)
     with z.open(member) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
  save_json(DATA/(name+'.manifest.json'),manifest)
  if name!='videos.zip':path.unlink()
 print('Next: python -m sigmate_ai.deviation.rehab (one video at a time)',flush=True)

def ec3d():
 path=ROOT/'data/ec3d/data_3D.pickle';path.parent.mkdir(parents=True,exist_ok=True)
 url='https://drive.usercontent.google.com/download?id=1iR2NaNuBrw0knobRfF5EbLysfhlwGlo2&export=download&confirm=t'
 if not path.exists():
  guard(21_448_352);fetch(url,path)
 digest=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
 if digest!='a05c8b4f55f2f43637d2d6cbf40722807ea780f47e84090470bd100c927ebbdf':raise ValueError('EC3D download hash mismatch or Google Drive confirmation page; do not unpickle')
 save_json(path.with_suffix('.source.json'),{'url':url,'sha256':digest,'bytes':path.stat().st_size,'purpose':'external evaluation only'})
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--ec3d-only',action='store_true');args=parser.parse_args()
 if args.ec3d_only:ec3d()
 else:main()
