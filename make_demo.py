"""Generate a small synthetic speech corpus using eSpeak (not human recordings)."""
import csv, subprocess, shutil
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from src.core import features
PHRASES=['xin chào','cảm ơn','tạm biệt','tôi đi học','chúc ngủ ngon','hẹn gặp lại']
ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    exe=shutil.which('espeak-ng') or shutil.which('espeak')
    if not exe: raise SystemExit('Install eSpeak to regenerate synthetic corpus')
    for split,variants in [('train',[(150,42),(175,50),(195,58)]),('validation',[(162,47)]),('test',[(185,54)])]:
        folder=ROOT/'demo'/split; folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        for i,text in enumerate(PHRASES):
            for j,(speed,pitch) in enumerate(variants):
                wav=folder/f'{i+1:02d}_{j+1}.wav'
                subprocess.run([exe,'-v','vi','-s',str(speed),'-p',str(pitch),'-w',str(wav),text],check=True)
                x,sr=sf.read(wav,dtype='float32')
                x=np.pad(x,(int(sr*.08),max(int(sr*.15),int(sr*1.05)-len(x))))
                sf.write(wav,x,sr)
                dest=wav.with_suffix('.npy'); np.save(dest,features(wav).numpy())
                rows.append([str(dest.relative_to(ROOT)),text,'espeak_vi'])
        with (ROOT/'demo'/f'{split}.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['feature','text','speaker']); w.writerows(rows)
if __name__=='__main__': main()
