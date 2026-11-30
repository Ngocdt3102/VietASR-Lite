import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from .core import encode
class SpeechDataset(Dataset):
    def __init__(self,path):
        with open(path,encoding='utf-8') as f: self.rows=list(csv.DictReader(f))
        if not self.rows: raise ValueError('Empty manifest')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return torch.from_numpy(np.load(r['feature'],allow_pickle=False)),encode(r['text']),r['text']
def collate(batch):
    xs,ys,texts=zip(*batch); lengths=torch.tensor([x.size(-1) for x in xs]); targets=torch.tensor([len(y) for y in ys]); padded=torch.zeros(len(xs),1,40,int(lengths.max()))
    for i,x in enumerate(xs): padded[i,0,:,:x.size(-1)]=x
    return padded,torch.cat(ys),lengths,targets,texts
