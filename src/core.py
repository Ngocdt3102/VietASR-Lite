import math
import unicodedata
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# Fixed Vietnamese character vocabulary, independent of test data.
VOCAB = ['<blank>', ' '] + sorted(set('abcdefghijklmnopqrstuvwxyzđàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ'))
IDS = {c:i for i,c in enumerate(VOCAB)}

def normalize(text):
    text = unicodedata.normalize('NFC', text.lower())
    if any(c.isdigit() for c in text):
        raise ValueError('Transcript contains digits; verbalize them first')
    text = ''.join(c if c in IDS else ' ' if c.isspace() or unicodedata.category(c).startswith('P') else c for c in text)
    text = ' '.join(text.split())
    if not text or any(c not in IDS for c in text):
        raise ValueError('Empty or unsupported transcript: '+text)
    return text

def encode(text):
    return torch.tensor([IDS[c] for c in normalize(text)], dtype=torch.long)

def decode(ids):
    result=[]; prev=-1
    for i in ids:
        i=int(i)
        if i != prev and i != 0: result.append(VOCAB[i])
        prev=i
    return ''.join(result).strip()

# Triangular Mel filter bank; no pretrained components.
def mel_bank():
    hz = 700*(10**(np.linspace(0,2595*np.log10(1+8000/700),42)/2595)-1)
    f=np.linspace(0,8000,257)
    return torch.tensor(np.stack([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(hz,hz[1:],hz[2:])]),dtype=torch.float32)
BANK=mel_bank()
WINDOW=torch.hann_window(400)

def features(path):
    audio,sr=sf.read(path,dtype='float32',always_2d=True)
    audio=audio.mean(axis=1)
    duration=len(audio)/sr
    if not 1<=duration<=15: raise ValueError(f'Duration {duration:.2f}s outside 1–15s')
    if not np.isfinite(audio).all() or np.max(np.abs(audio))<1e-5: raise ValueError('Silent or invalid audio')
    g=math.gcd(sr,16000)
    if sr!=16000: audio=resample_poly(audio,16000//g,sr//g)
    x=torch.from_numpy(np.asarray(audio,dtype=np.float32))
    power=torch.stft(x,512,hop_length=160,win_length=400,window=WINDOW,return_complex=True).abs().square()
    mel=(BANK@power).clamp_min(1e-8).log()
    return (mel-mel.mean())/mel.std().clamp_min(1e-5)

class ASR(nn.Module):
    def __init__(self):
        super().__init__()
        # Reduce frequency by 4, time by 2 (preserve enough CTC frames).
        self.cnn=nn.Sequential(nn.Conv2d(1,16,3,stride=(2,2),padding=1),nn.ReLU(),nn.Conv2d(16,32,3,stride=(2,1),padding=1),nn.ReLU())
        self.rnn=nn.LSTM(320,96,2,batch_first=True,bidirectional=True,dropout=.2)
        self.fc=nn.Linear(192,len(VOCAB))
    def forward(self,x,lengths):
        x=self.cnn[0](x).relu()
        out_lengths=(lengths+1)//2
        mask=torch.arange(x.size(-1),device=x.device)[None,:]<out_lengths.to(x.device)[:,None]
        x=x*mask[:,None,None,:]
        x=self.cnn[2](x).relu()
        b,c,f,t=x.shape
        x=x.permute(0,3,1,2).reshape(b,t,c*f)
        x=pack_padded_sequence(x,out_lengths.cpu(),batch_first=True,enforce_sorted=False)
        x,_=self.rnn(x)
        x,_=pad_packed_sequence(x,batch_first=True)
        return self.fc(x).log_softmax(-1).transpose(0,1),out_lengths

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1): new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
