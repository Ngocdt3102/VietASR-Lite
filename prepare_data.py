import argparse,csv,random
from pathlib import Path
import numpy as np
import torch
from src.core import features,normalize,encode

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('data/processed')); p.add_argument('--limit',type=int,default=500,help='0 = all training samples'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    torch.set_num_threads(2); rng=random.Random(a.seed); a.out.mkdir(parents=True,exist_ok=True)
    def read(split):
        folder=a.root/split
        wavs={x.stem:x for x in folder.rglob('*.wav')}
        rows=[]
        for line in (folder/'prompts.txt').read_text(encoding='utf-8-sig').splitlines():
            parts=line.split(maxsplit=1)
            if len(parts)==2 and parts[0] in wavs:
                key,text=parts; rows.append((key,wavs[key],text,key.rsplit('_',1)[0]))
        if not rows: raise RuntimeError(f'No matching WAV/prompts in {folder}')
        return rows
    train=read('train'); test=read('test'); speakers=sorted({r[3] for r in train}); rng.shuffle(speakers)
    if len(speakers)<2: raise RuntimeError('Need at least two training speakers')
    val_spk=set(speakers[:max(1,round(len(speakers)*.1))]); val=[r for r in train if r[3] in val_spk]; train=[r for r in train if r[3] not in val_spk]
    if {r[3] for r in train+val}&{r[3] for r in test}: raise RuntimeError('Speaker overlap with test')
    rng.shuffle(train)
    for name,rows,limit in [('train',train,a.limit),('validation',val,0),('test',test,0)]:
        records=[]; skipped=0; folder=a.out/name; folder.mkdir(exist_ok=True)
        for key,path,text,spk in rows:
            if limit and len(records)>=limit: break
            try:
                text=normalize(text); x=features(path); y=encode(text)
                required=len(y)+int((y[1:]==y[:-1]).sum())
                if (x.shape[-1]+1)//2<required: raise ValueError('Not enough CTC frames')
                dest=folder/(key+'.npy'); np.save(dest,x.numpy()); records.append([str(dest.resolve()),text,spk])
            except (ValueError,OSError,RuntimeError) as e:
                skipped+=1
                if skipped<=5: print('Skip',key,e)
        if not records: raise RuntimeError('Empty split '+name)
        with (a.out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['feature','text','speaker']); w.writerows(records)
        print(name,len(records),'skipped',skipped)
if __name__=='__main__': main()
