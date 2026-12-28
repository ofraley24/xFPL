"""Squad network: who starts / comes on, learned from line-ups of all leagues before the test season, then tuned on the EPL. Walk-forward.
96_squad_net.py <test season start year> [epochs] [threads] -> data/research/sqn_<year>.parquet (EPL rows of that season)"""
import torch, torch.nn as nn, torch.nn.functional as F
import sys,time; from pathlib import Path; import numpy as np, pandas as pd
R=Path(__file__).resolve().parents[2]/"data/research"; TS=int(sys.argv[1]); EP=int(sys.argv[2]) if len(sys.argv)>2 else 4; torch.set_num_threads(int(sys.argv[3]) if len(sys.argv)>3 else 5); torch.manual_seed(TS); rng=np.random.default_rng(TS)
M=pd.read_parquet(R/"squad_net_meta.parquet"); z=np.load(R/"squad_net.npz"); day=lambda s:(np.datetime64(s,"D")).astype(int)
epl=(M.comp=="GB1").to_numpy(); te=np.flatnonzero(epl&(M.season==TS)); tr=np.flatnonzero((M.day<day(f"{TS}-07-01")).to_numpy()&(M.day>=day(f"{TS-7}-07-01")).to_numpy())
X,T,S,G,Y,P=[z[k] for k in "XTSGYP"]
big=set(["GB1","ES1","IT1","L1","FR1","PO1","NL1","BE1","TR1","SC1"]); lw=np.where(epl,3.,np.where(M.comp.isin(big),1.,.5)).astype("float32")
class Net(nn.Module):
    def __init__(s,d=64):
        super().__init__(); s.pos=nn.Embedding(11,12); s.ct=nn.Embedding(4,4)
        s.step=nn.Linear(2+1+4+1,24); s.h=nn.Sequential(nn.Linear(24*16+4+12,128),nn.GELU(),nn.Linear(128,d)); s.g=nn.Sequential(nn.Linear(6+12,48),nn.GELU(),nn.Linear(48,d))
        s.at=nn.ModuleList([nn.TransformerEncoderLayer(d,4,128,.1,F.gelu,batch_first=True,norm_first=True) for _ in range(2)]); s.o=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,48),nn.GELU(),nn.Linear(48,3))
    def forward(s,x,t,st,g):
        B,C,K,_=x.shape; x=x.float(); tm=torch.cat([t[...,:1]/4,s.ct(t[...,1].long()),t[...,2:3]],-1)[:,None].expand(B,C,K,6)
        h=torch.cat([x[...,:1],x[...,1:]/90,tm],-1); h=F.gelu(s.step(h)).flatten(2); p=s.pos(st[...,4].long()); h=s.h(torch.cat([h,st[...,:4],p],-1))
        c=torch.cat([g[:,[1]],g[:,[2]]/10,g[:,[4]]/10,g[:,[6]]/5,g[:,[7]]/4,g[:,[8]],s.ct(g[:,0].long()),s.ct(g[:,3].long()),s.ct(g[:,5].long())],-1); h=h+s.g(c)[:,None]
        mk=x[...,1].sum(-1)+x[...,0].sum(-1)==0
        for a in s.at: h=a(h,src_key_padding_mask=mk)
        return s.o(h)
net=Net(); BS=128
def batch(i): return [torch.from_numpy(np.ascontiguousarray(A[i])) for A in (X,T,S,G,Y)]
def loss(i):
    x,t,s,g,y=batch(i); o=net(x,t,s,g); l=F.cross_entropy(o.reshape(-1,3),y.reshape(-1).long(),ignore_index=-1,reduction="none").view(y.shape); w=torch.from_numpy(lw[i]); return (l.sum(1)*w).sum()/((y>=0).sum(1)*w).sum()
def predict(i):
    net.eval(); O=[]
    with torch.no_grad():
        for b in np.array_split(i,max(1,len(i)//512)): O.append(torch.softmax(net(*batch(b)[:4]),-1).numpy())
    net.train(); return np.concatenate(O)
def ll(i,p): y=Y[i]; m=y>=0; return -np.log(np.clip(p[m][np.arange(m.sum()),y[m]],1e-6,1)).mean()
def run(idx,ep,lr,tag):
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01); n=ep*(len(idx)//BS); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=n+1,pct_start=.1); t0=time.time()
    for e in range(ep):
        o=rng.permutation(idx)
        for k in range(len(idx)//BS):
            l=loss(np.sort(o[k*BS:(k+1)*BS])); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        print(TS,tag,e,"EPL test log loss",round(ll(te,predict(te)),4) if TS<2025 else "hidden",round(time.time()-t0),"s",flush=True)   # printed only, never used to stop
run(tr,EP,2e-3,"all leagues"); et=tr[epl[tr]]; run(et,3,4e-4,"EPL")
p=predict(te); y=Y[te]; m=y>=0; r,c=np.nonzero(m); pd.DataFrame({"game_id":M.game_id.to_numpy()[te][r],"club":M.club.to_numpy()[te][r],"player_id":P[te][r,c],"y":y[m],"q_n":p[m][:,0],"q_s":p[m][:,1],"q_u":p[m][:,2]}).to_parquet(R/f"sqn_{TS}.parquet"); torch.save(net.state_dict(),R/f"sqn_{TS}.pt")
