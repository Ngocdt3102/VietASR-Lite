import tempfile, subprocess, sys, os
from pathlib import Path
import numpy as np
import soundfile as sf
from src.core import decode, IDS
assert decode([IDS['a'],IDS['a'],0,IDS['a']])=='aa'
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/'vivos'; out=Path(tmp)/'processed'; ck=Path(tmp)/'ck'
    for split,speakers in [('train',['S1','S2','S3']),('test',['S4'])]:
        d=root/split; (d/'waves').mkdir(parents=True); lines=[]
        for i,spk in enumerate(speakers):
            for j in range(2):
                key=f'{spk}_R{j}'; t=np.arange(24000)/16000
                sf.write(d/'waves'/f'{key}.wav',.2*np.sin(2*np.pi*(200+50*i+30*j)*t),16000)
                lines.append(f'{key} xin chào')
        (d/'prompts.txt').write_text('\n'.join(lines),encoding='utf-8')
    def run(*args): subprocess.run([sys.executable,*map(str,args)],check=True,env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
    run('prepare_data.py','--root',root,'--out',out,'--limit',0)
    run('train.py','--data',out,'--out',ck,'--epochs',1)
    run('evaluate.py','--model',ck/'best_model.pth','--manifest',out/'test.csv')
    run('predict.py',next((root/'test'/'waves').glob('*.wav')),'--model',ck/'best_model.pth')
    run('train.py','--data',out,'--out',ck,'--epochs',2,'--resume',ck/'last_model.pth')
print('SMOKE TEST PASSED (synthetic audio only)')
