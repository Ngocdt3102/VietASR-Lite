"""Local, offline ASR web server. No browser speech recognition or remote API."""
import argparse, io, json, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import torch
import soundfile as sf
from train import load_model
from predict import recognize
from src.demo_decoder import demo_recognize, PHRASES
ROOT=Path(__file__).resolve().parent
MAX_BYTES=12*1024*1024

def main():
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8765); p.add_argument('--threads',type=int,default=2); p.add_argument('--no-browser',action='store_true'); a=p.parse_args()
    torch.set_num_threads(a.threads)
    lock=threading.Lock(); cache={}
    choices={'demo':ROOT/'checkpoints/demo/best_model.pth','vivos':ROOT/'checkpoints/best_model.pth'}
    samples=sorted((ROOT/'demo/test').glob('*.wav'))
    labels=PHRASES
    def infer(mode, audio):
        if mode not in choices or not choices[mode].is_file(): raise ValueError('Checkpoint chưa sẵn sàng. Hãy chọn demo hoặc huấn luyện VIVOS.')
        path=choices[mode]
        with lock:
            mtime=path.stat().st_mtime_ns
            if mode not in cache or cache[mode][0]!=mtime:
                cache[mode]=(mtime,load_model(path,'cpu')[0])
            t=time.perf_counter()
            if mode=='demo': text,candidate=demo_recognize(cache[mode][1],io.BytesIO(audio))
            else: text=recognize(cache[mode][1],io.BytesIO(audio)); candidate=None
            ms=round((time.perf_counter()-t)*1000,1)
        return {'text':text,'candidate':candidate,'elapsed_ms':ms,'mode':mode}
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,ctype,status=200):
            self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
        def json(self,value,status=200): self.send(json.dumps(value,ensure_ascii=False).encode(),'application/json; charset=utf-8',status)
        def do_GET(self):
            if self.path=='/': return self.send((ROOT/'web/index.html').read_bytes(),'text/html; charset=utf-8')
            if self.path=='/api/info': return self.json({'models':{k:v.is_file() for k,v in choices.items()},'samples':[{'id':i,'label':labels[i]} for i in range(len(samples))]})
            if self.path.startswith('/sample/'):
                try:
                    i=int(self.path.split('/')[-1]); assert 0<=i<len(samples)
                    return self.send(samples[i].read_bytes(),'audio/wav')
                except (ValueError,AssertionError): pass
            self.json({'error':'Không tìm thấy'},404)
        def do_POST(self):
            if self.path not in ('/api/recognize/demo','/api/recognize/vivos'): return self.json({'error':'Không tìm thấy'},404)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=MAX_BYTES: return self.json({'error':'File trống hoặc vượt quá 12 MB'},413)
                audio=self.rfile.read(n)
                if len(audio)!=n: raise ValueError('File không đầy đủ')
                info=sf.info(io.BytesIO(audio))
                if not 1<=info.duration<=15: raise ValueError('Âm thanh phải dài 1–15 giây')
                if info.channels>8 or not 8000<=info.samplerate<=96000: raise ValueError('Định dạng âm thanh không hỗ trợ')
                result=infer(self.path.rsplit('/',1)[1],audio); result['duration']=round(info.duration,3); self.json(result)
            except (ValueError,RuntimeError,OSError) as e: self.json({'error':str(e)},400)
            except Exception as e: self.json({'error':'Không thể xử lý âm thanh: '+str(e)},500)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    url=f'http://127.0.0.1:{a.port}'; print('VietASR-Lite:',url,flush=True)
    if not a.no_browser: threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=='__main__': main()
