"""Optional Playwright UI test (requires playwright + Chromium)."""
import subprocess,sys,time,urllib.request,socket
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}';p=subprocess.Popen([sys.executable,'serve.py','--port',str(port),'--no-browser'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:urllib.request.urlopen(url+'/api/info',timeout=1).close();break
            except OSError:time.sleep(.2)
        with sync_playwright() as pw:
            import shutil
            browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox']);page=browser.new_page(viewport={'width':1280,'height':900},accept_downloads=True)
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(url);page.locator('#run').click();page.wait_for_function("document.querySelector('#text').value === 'xin chào'")
            assert 'xin chào' in page.locator('#candidate').inner_text()
            with page.expect_download() as d:page.locator('#download').click()
            assert Path(d.value.path()).read_text(encoding='utf-8')=='xin chào'
            page.screenshot(path=str(ROOT/'results/ui_demo.png'),full_page=True)
            page.locator('#file').set_input_files(str(ROOT/'demo/test/02_1.wav'));page.locator('#run').click();page.wait_for_function("document.querySelector('#text').value === 'cảm ơn'")
            page.locator('#clear').click();assert page.locator('#run').is_disabled();assert not errors,errors
            browser.close();print('BROWSER TEST PASSED: load sample, inference, export TXT, upload WAV, clear; microphone not tested')
    finally:p.terminate();p.wait(timeout=10)
if __name__=='__main__':main()
