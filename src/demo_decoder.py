"""Closed-set CTC decoding for the six synthetic demo sentences only."""
import torch
from .core import features, encode, decode
PHRASES=['xin chào','cảm ơn','tạm biệt','tôi đi học','chúc ngủ ngon','hẹn gặp lại']

def demo_recognize(model,path):
    x=features(path); model.eval()
    with torch.inference_mode():
        pred,lengths=model(x[None,None],torch.tensor([x.size(-1)]))
        raw=decode(pred[:int(lengths[0]),0].argmax(-1).cpu())
        targets=[encode(p) for p in PHRASES]
        # Compute the summed probability of all CTC alignments for each candidate.
        scores=-torch.nn.functional.ctc_loss(pred.expand(-1,len(targets),-1).contiguous(),torch.cat(targets),lengths.repeat(len(targets)),torch.tensor([len(y) for y in targets]),blank=0,reduction='none')
        if not torch.isfinite(scores).any(): return raw,''
        return raw, PHRASES[int(scores.argmax())]
