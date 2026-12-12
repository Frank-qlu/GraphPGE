#!/usr/bin/env python
"""Matched-data cCRE-graph GAT adaptation inspired by GraphReg.

This is explicitly a gene-centered cCRE adaptation, not the original GraphReg
genome-bin/CAGE pipeline. It uses the same cCRE-20 tensors, labels, chromosome
split, and feature stem as GraphPGE, while replacing global graph-transformer
attention with sparse graph-attention message passing over local/HiChIP edges.
"""
from __future__ import annotations
import argparse, glob, json, random
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from model_graph import FeatureStem  # noqa: E402

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class GraphRegAttention(nn.Module):
    def __init__(self, dim=256, heads=4, dropout=.1):
        super().__init__(); self.h=heads; self.dk=dim//heads
        self.q=nn.Linear(dim,dim,bias=False); self.k=nn.Linear(dim,dim,bias=False)
        self.v=nn.Linear(dim,dim,bias=False); self.o=nn.Linear(dim,dim,bias=False)
        self.edge=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,heads))
        self.n1=nn.LayerNorm(dim); self.n2=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*4,dim))
        self.drop=nn.Dropout(dropout)
    def forward(self,x,pos,loop):
        b,m,d=x.shape; h=self.n1(x)
        q=self.q(h).view(b,m,self.h,self.dk).transpose(1,2)
        k=self.k(h).view(b,m,self.h,self.dk).transpose(1,2)
        v=self.v(h).view(b,m,self.h,self.dk).transpose(1,2)
        delta=(pos[:,:,None]-pos[:,None,:]).abs()
        # Local 1D edges and observed 3D loop edges, always retaining self-edges.
        adj=(delta<=100_000) | (loop>0)
        eye=torch.eye(m,dtype=torch.bool,device=x.device).unsqueeze(0)
        adj=adj|eye
        edge_feat=torch.stack([torch.log1p(delta.float())/15.0, torch.log1p(torch.clamp(loop,min=0))],dim=-1)
        eb=self.edge(edge_feat).permute(0,3,1,2)
        logits=(q@k.transpose(-1,-2))/np.sqrt(self.dk)+eb
        logits=logits.masked_fill(~adj[:,None,:,:],torch.finfo(logits.dtype).min)
        attn=torch.softmax(logits,dim=-1)
        y=(self.drop(attn)@v).transpose(1,2).reshape(b,m,d)
        x=x+self.drop(self.o(y)); x=x+self.drop(self.ff(self.n2(x)))
        return x

class GraphRegStyle(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=FeatureStem()
        self.gat=nn.ModuleList([GraphRegAttention(),GraphRegAttention()])
        self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
    def forward(self,seq,motif,fea,pos,loop):
        x=self.stem(seq,motif,fea)
        for layer in self.gat: x=layer(x,pos,loop)
        return self.out(x[:,0]).squeeze(-1)

def load_batch(path,ids):
    order=np.argsort(ids); restore=np.argsort(order); sid=ids[order]
    with h5py.File(path,'r') as f:
        seq=np.asarray(f['seq'][sid],np.float32)[restore]
        motif=np.asarray(f['motif'][sid],np.float32)[restore]
        fea=np.asarray(f['fea'][sid],np.float32)[restore]
        pos=np.asarray(f['dis'][sid],np.float32)[restore]
        y=np.asarray(f['exp'][sid],np.float32).reshape(-1)
        loop=np.asarray(f['loop'][sid],np.float32)[restore] if 'loop' in f else np.zeros((len(ids),21,21),np.float32)
    return seq,motif,fea,pos,loop,y

def stream(paths,bs,shuffle,seed):
    rng=np.random.default_rng(seed)
    for p in paths:
        with h5py.File(p,'r') as f: n=f['seq'].shape[0]
        x=load_batch(p,np.arange(n)); order=np.arange(n)
        if shuffle: rng.shuffle(order)
        for st in range(0,n,bs):
            ix=order[st:st+bs]
            yield tuple(a[ix] for a in x)
        del x

@torch.no_grad()
def evaluate(model,paths,device,bs):
    model.eval(); pp=[]; yy=[]
    for s,m,f,p,l,y in stream(paths,bs,False,0):
        t=lambda a:torch.from_numpy(a).to(device)
        pred=model(t(s),t(m),t(f),t(p),t(l)); pp.append(pred.float().cpu().numpy()); yy.append(y)
    p=np.concatenate(pp); y=np.concatenate(yy)
    return {'n':len(y),'pcc':float(pearsonr(y,p).statistic),'mae':float(np.mean(np.abs(y-p))),'mse':float(np.mean((y-p)**2))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cell',choices=['K562','GM12878'],required=True)
    ap.add_argument('--seed',type=int,required=True); ap.add_argument('--steps',type=int,default=3000)
    ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--pre-step',type=int,default=1500)
    ap.add_argument('--lr-up',type=float,default=1e-3); ap.add_argument('--lr-low',type=float,default=1e-6)
    ap.add_argument('--data-root',type=Path,default=ROOT/'data'/'Human-DATA10-LP')
    ap.add_argument('--gm-data-root',type=Path,default=ROOT/'data'/'Human-DATA10-GM-LP')
    ap.add_argument('--out-root',type=Path,default=ROOT/'results'/'external'); args=ap.parse_args()
    seed_all(args.seed); data_root=args.data_root
    if args.cell=='GM12878' and data_root.name=='Human-DATA10-LP':
        gm_root=args.gm_data_root
        if gm_root.exists(): data_root=gm_root
    base=data_root/args.cell
    tr=sorted(glob.glob(str(base/'tr_*.hdf5'))); va=sorted(glob.glob(str(base/'va_*.hdf5'))); te=sorted(glob.glob(str(base/'te_*.hdf5')))
    if not tr or not va or not te: raise FileNotFoundError(f'incomplete shards under {base}')
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=GraphRegStyle().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr_low,weight_decay=.01)
    out=args.out_root/'GraphReg-style-GAT'/args.cell/f'seed{args.seed}_b{args.batch_size}'; out.mkdir(parents=True,exist_ok=True)
    best=float('inf'); best_step=0; step=0; patience=0; log=(out/'train.jsonl').open('w',encoding='utf-8')
    while step<args.steps and patience<5:
        model.train()
        for s,m,f,p,l,y in stream(tr,args.batch_size,True,args.seed+step+1):
            t=lambda a:torch.from_numpy(a).to(dev)
            st,mt,ft,pt,lt,yt=map(t,(s,m,f,p,l,y))
            frac=min(1.0,step/max(1,args.pre_step)) if step<=args.pre_step else max(0.0,1.0-(step-args.pre_step)/max(1,args.steps-args.pre_step))
            lr=args.lr_low+(args.lr_up-args.lr_low)*frac
            for group in opt.param_groups: group['lr']=max(args.lr_low,lr)
            opt.zero_grad(set_to_none=True); pred=model(st,mt,ft,pt,lt); loss=F.mse_loss(pred,yt)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.2); opt.step(); step+=1
            if step%250==0 or step>=args.steps:
                val=evaluate(model,va,dev,args.batch_size); val.update(step=step,train_mse=float(loss.item()),lr=lr)
                print(json.dumps(val),flush=True); log.write(json.dumps(val)+'\n'); log.flush()
                if val['mse']<best:
                    best=val['mse']; best_step=step; patience=0
                    torch.save({'state_dict':model.state_dict(),'seed':args.seed,'cell':args.cell,'step':step},out/'best.pt')
                else: patience+=1
                if step>=args.steps or patience>=5: break
            if step>=args.steps: break
    log.close(); state=torch.load(out/'best.pt',map_location=dev,weights_only=False); model.load_state_dict(state['state_dict'])
    result={'method':'GraphReg-style sparse cCRE GAT adaptation','cell':args.cell,'seed':args.seed,'batch_size':args.batch_size,'steps_budget':args.steps,'best_step':best_step,'val_mse':best,'test':evaluate(model,te,dev,args.batch_size),'n_train_shards':len(tr),'n_valid_shards':len(va),'n_test_shards':len(te),'adaptation':'cCRE-20 nodes; shared ScPGE feature stem; local <=100 kb and measured HiChIP edges; same log10(1+TPM) labels and chromosome split; not the original genome-bin/CAGE GraphReg pipeline'}
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
