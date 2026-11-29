"""Download ONE official v3 organization, safely extract only pushup/squat."""
import argparse,hashlib,json,re,subprocess,zipfile
from pathlib import Path
ROOT=Path('/workspace/training').resolve()
URL='https://data.mendeley.com/public-files/datasets/kgbb3yn47p/files/a31fa913-6f29-4c31-b1a6-414a718eebf4/file_downloaded'
LIMIT=15_000_000_000
def disk_bytes():
    return int(subprocess.check_output(['du','-sk',str(ROOT)],text=True).split()[0])*1024
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',type=Path,default=ROOT/'data/mendeley')
    args=parser.parse_args();dest=args.destination.resolve()
    if not dest.is_relative_to(ROOT):raise ValueError('destination outside training')
    dest.mkdir(parents=True,exist_ok=True);archive=dest/'exercise-wise-v3.zip'
    manifest_file=dest/'download-manifest.json'
    if manifest_file.is_file():
        previous=json.loads(manifest_file.read_text())
        valid=bool(previous.get('files'))
        for item in previous.get('files',[]):
            if Path(item['file']).name!=item['file']:raise ValueError('unsafe manifest member')
            file=dest/'videos'/item['file']
            valid=valid and file.is_file() and file.stat().st_size==item['bytes']
        if valid:
            print('Reusing verified extracted selection:',len(previous['files']),'clips; no duplicate ZIP download')
            return
    current=disk_bytes();existing=archive.stat().st_size if archive.exists() else 0
    if current+2*3_113_452_092-existing>LIMIT:raise RuntimeError('15GB cap would be exceeded')
    subprocess.run(['curl','-fL','--retry','3','--max-time','1800','-C','-','-o',str(archive),URL],check=True)
    with zipfile.ZipFile(archive) as z:
        chosen=[i for i in z.infolist() if i.filename.lower().endswith('.mp4') and
                re.search(r'(push.?up|squat)',i.filename,re.I)]
        if not chosen:raise ValueError('no requested exercise videos found')
        selected_bytes=sum(i.file_size for i in chosen)
        if disk_bytes()+selected_bytes>LIMIT:raise RuntimeError('extract exceeds 15GB cap')
        manifest=[]
        for item in chosen:
            target=(dest/'videos'/Path(item.filename).name).resolve()
            if not target.is_relative_to(dest):raise ValueError('unsafe zip path')
            if target.exists():raise ValueError('refuse collision/overwrite')
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as source,target.open('wb') as output:
                import shutil;shutil.copyfileobj(source,output)
            manifest.append({'archive_member':item.filename,'file':target.name,'bytes':item.file_size,'crc32':item.CRC})
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
    record={'dataset':'kgbb3yn47p','version':3,'license':'CC BY 4.0','url':URL,
            'sha256':h.hexdigest(),'archive_bytes':archive.stat().st_size,
            'selected_bytes':selected_bytes,'files':manifest}
    (dest/'download-manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Selected videos:',len(manifest),'bytes:',selected_bytes,'disk bytes:',disk_bytes(),flush=True)
    print('First names:',[r['file'] for r in manifest[:12]],flush=True)
if __name__=='__main__':main()
