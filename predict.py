import argparse
import torch
from src.core import features,decode
from train import load_model

def recognize(model,path,device='cpu'):
    x=features(path); model.eval()
    with torch.inference_mode():
        pred,l=model(x[None,None].to(device),torch.tensor([x.size(-1)]))
    return decode(pred[:int(l[0]),0].argmax(-1).cpu())
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('audio'); p.add_argument('--model',default='checkpoints/best_model.pth'); a=p.parse_args(); torch.set_num_threads(2); m,_=load_model(a.model,'cpu'); print(recognize(m,a.audio))
