import argparse
import torch
from torch.utils.data import DataLoader
from train import load_model,run_epoch
from src.data import SpeechDataset,collate
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default='checkpoints/best_model.pth'); p.add_argument('--manifest',default='data/processed/test.csv'); a=p.parse_args(); torch.set_num_threads(2); m,_=load_model(a.model,'cpu'); loss,wer,cer=run_epoch(m,DataLoader(SpeechDataset(a.manifest),batch_size=4,collate_fn=collate),'cpu'); print(f'Loss={loss:.4f} WER={wer:.2%} CER={cer:.2%}')
