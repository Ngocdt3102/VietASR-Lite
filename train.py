import argparse,csv,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.core import ASR,VOCAB,decode,distance
from src.data import SpeechDataset,collate

def run_epoch(model,loader,device,opt=None):
    model.train(opt is not None); loss_fn=torch.nn.CTCLoss(blank=0,zero_infinity=False); total=we=ce=words=chars=count=0
    with torch.set_grad_enabled(opt is not None):
        for x,y,l,yl,texts in loader:
            pred,ol=model(x.to(device),l); loss=loss_fn(pred,y.to(device),ol,yl)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite CTC loss; check lengths and input')
            if opt is not None:
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); opt.step()
            total+=loss.item()*len(texts); count+=len(texts)
            if opt is None:
                ids=pred.detach().argmax(-1).cpu().T
                for seq,n,ref in zip(ids,ol,texts):
                    hyp=decode(seq[:int(n)]); we+=distance(ref.split(),hyp.split()); ce+=distance(list(ref),list(hyp)); words+=len(ref.split()); chars+=len(ref)
    return total/count, we/max(1,words),ce/max(1,chars)

def load_model(path,device):
    ck=torch.load(path,map_location=device,weights_only=True)
    if ck['vocab']!=VOCAB: raise ValueError('Vocabulary mismatch')
    m=ASR().to(device); m.load_state_dict(ck['model']); return m,ck

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/processed')); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--lr',type=float,default=.001); p.add_argument('--device',default='cpu',choices=['cpu','cuda']); p.add_argument('--threads',type=int,default=2); p.add_argument('--out',type=Path,default=Path('checkpoints')); p.add_argument('--resume',type=Path); p.add_argument('--overfit',action='store_true'); p.add_argument('--patience',type=int,default=7); p.add_argument('--scheduler-patience',type=int,default=2); a=p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(42); random.seed(42); np.random.seed(42); a.out.mkdir(parents=True,exist_ok=True)
    tr=SpeechDataset(a.data/'train.csv'); va=tr if a.overfit else SpeechDataset(a.data/'validation.csv')
    train=DataLoader(tr,batch_size=a.batch_size,shuffle=True,collate_fn=collate); val=DataLoader(va,batch_size=a.batch_size,collate_fn=collate)
    model=ASR().to(a.device); model.fc.bias.data[0]=-2.0; opt=torch.optim.AdamW(model.parameters(),lr=a.lr); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=a.scheduler_patience,factor=.5); start=1; best=float('inf'); stale=0
    if a.resume:
        model,ck=load_model(a.resume,a.device); opt=torch.optim.AdamW(model.parameters()); opt.load_state_dict(ck['optimizer']); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=a.scheduler_patience,factor=.5); sched.load_state_dict(ck['scheduler']); start=ck['epoch']+1; best=ck['best']; stale=ck['stale']
    print('Parameters:',sum(x.numel() for x in model.parameters()),flush=True)
    log=a.out/'history.csv'
    if not a.resume or not log.exists(): log.write_text('epoch,train_loss,val_loss,wer,cer\n')
    for epoch in range(start,a.epochs+1):
        tl,_,_=run_epoch(model,train,a.device,opt); vl,wer,cer=run_epoch(model,val,a.device); sched.step(vl)
        improved=cer<best; best=min(best,cer); stale=0 if improved else stale+1
        ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,best=best,stale=stale,vocab=VOCAB)
        torch.save(ck,a.out/'last_model.pth')
        if improved: torch.save(ck,a.out/'best_model.pth')
        with log.open('a') as f: f.write(f'{epoch},{tl},{vl},{wer},{cer}\n')
        print(f'Epoch {epoch}: train={tl:.4f} val={vl:.4f} WER={wer:.1%} CER={cer:.1%}',flush=True)
        if a.patience>0 and stale>=a.patience and not a.overfit: break
if __name__=='__main__': main()
