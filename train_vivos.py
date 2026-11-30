"""Download verified academic VIVOS corpus and train a new model from scratch."""
import argparse, hashlib, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
URL='https://zenodo.org/records/7068130/files/vivos.tar.gz?download=1'
SHA256='147477f7a7702cbafc2ee3808d1c142989d0dbc8d9fce8e07d5f329d5119e4ca'
def run(*args): subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=500); p.add_argument('--epochs',type=int,default=30); p.add_argument('--threads',type=int,default=2); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--root',type=Path,default=ROOT/'data/raw/vivos'); p.add_argument('--accept-academic-license',action='store_true'); a=p.parse_args()
    if not a.accept_academic_license: p.error('VIVOS academic/non-commercial CC BY-NC-SA 4.0: https://zenodo.org/records/7068130 ; pass --accept-academic-license after reading terms')
    raw=a.root.resolve().parent; raw.mkdir(parents=True,exist_ok=True)
    if not all((a.root/s/'prompts.txt').exists() for s in ['train','test']):
        if shutil.disk_usage(raw).free<5*1024**3: raise SystemExit('Need at least 5 GB free disk space for corpus and extracted features.')
        archive=raw/'vivos.tar.gz'; temp=raw/'vivos.tar.gz.part'
        if not archive.exists():
            print('Downloading VIVOS (~1.5 GB)...',flush=True)
            with urllib.request.urlopen(URL,timeout=60) as r, temp.open('wb') as f:
                n=0; next_report=50*1024**2
                while True:
                    b=r.read(1024*1024)
                    if not b: break
                    f.write(b); n+=len(b)
                    if n>=next_report: print(f'{n/1024**2:.0f} MiB',flush=True); next_report+=50*1024**2
            if digest(temp)!=SHA256: raise RuntimeError('Downloaded archive checksum mismatch')
            temp.replace(archive)
        if digest(archive)!=SHA256: raise RuntimeError('Archive checksum mismatch; remove corrupted archive and retry')
        print('Extracting verified archive...',flush=True)
        with tarfile.open(archive,'r:gz') as t:
            for member in t:
                dest=(raw/member.name).resolve()
                if not dest.is_relative_to(raw.resolve()) or not (member.isfile() or member.isdir()): raise RuntimeError('Unsafe archive member')
                t.extract(member,raw)
        if not all((a.root/s/'prompts.txt').exists() for s in ['train','test']): raise RuntimeError('Dataset structure missing; specify --root to extracted VIVOS directory')
    run('prepare_data.py','--root',a.root.resolve(),'--limit',a.limit)
    run('train.py','--epochs',a.epochs,'--batch-size',a.batch_size,'--threads',a.threads)
    run('evaluate.py')
    print('Complete. Run python serve.py and select VIVOS.',flush=True)
if __name__=='__main__': main()
