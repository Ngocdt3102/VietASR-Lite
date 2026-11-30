"""Run a real localhost HTTP test with the bundled trained checkpoint."""
import io, json, subprocess, sys, time, urllib.request, urllib.error, socket
from pathlib import Path
import numpy as np
import soundfile as sf
from src.demo_decoder import PHRASES
ROOT=Path(__file__).resolve().parents[1]
def main():
    with socket.socket() as s: s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    p=subprocess.Popen([sys.executable,'serve.py','--port',str(port),'--no-browser'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def get(path):
        with urllib.request.urlopen(base+path,timeout=15) as r: return r.read()
    def post(data,mode='demo'):
        req=urllib.request.Request(base+'/api/recognize/'+mode,data=data,method='POST')
        with urllib.request.urlopen(req,timeout=15) as r:return json.loads(r.read())
    try:
        for _ in range(50):
            try: info=json.loads(get('/api/info'));break
            except OSError: time.sleep(.2)
        else: raise RuntimeError('Server did not start')
        assert info['models']['demo'] and len(info['samples'])==6
        assert 'VietASR-Lite' in get('/').decode()
        result=[]
        for i,ref in enumerate(PHRASES):
            d=post(get('/sample/'+str(i))); assert isinstance(d['text'],str) and d['candidate']==ref,(ref,d)
            result.append({'reference':ref,**d});print(ref,'=>',d['text'],'| closed set:',d['candidate'])
        silence=io.BytesIO(); sf.write(silence,np.zeros(32000,dtype='float32'),16000,format='WAV')
        for payload in [b'invalid audio',silence.getvalue()]:
            try: post(payload);raise AssertionError('Invalid audio accepted')
            except urllib.error.HTTPError as e: assert e.code==400
        print('WEB TEST PASSED: 6 sample requests, invalid audio, silence, UI route')
        return result
    finally:
        p.terminate();p.wait(timeout=10)
if __name__=='__main__': main()
