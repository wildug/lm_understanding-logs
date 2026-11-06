```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def outsub(l,j,k):
    Wq,Wk,Wv,Wo=hd(l,j); u,s,vt=np.linalg.svd(Wo@Wv); return u[:,:k]
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
subs={'T':T,'P':P,'O4':outsub(0,4,2),'O1':outsub(0,1,20),'O5':outsub(0,5,20),'O2':outsub(0,2,8),'O3':outsub(0,3,2)}
u,s,vt=np.linalg.svd(W['W_proj.0']); subs['M0']=u[:,:24]
for l in [1,2]:
    for j in range(6):
        subs[f'A{l}{j}']=outsub(l,j,12)
u,s,vt=np.linalg.svd(W['W_proj.1']); subs['M1']=u[:,:24]
names=['T','P','O4','O1','O5','O2','O3','M0','M1']
print('fc0 read ratios:',' '.join(f'{n}:{(fn((W["W_fc.0"]*W["ln2_w.0"])@subs[n])**2)/(fn(W["W_fc.0"]*W["ln2_w.0"])**2)/(subs[n].shape[1]/384):.1f}' for n in ['T','P','O4','O1','O5','O2','O3']))
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,Wv,Wo=hd(l,j); QK=Wq.T@Wk; tot=fn(QK)**2
        avail=names+[f'A{ll}{jj}' for ll in range(1,l) for jj in range(6)]
        res=[]
        for a in ['T','O1','O5','O4','P','M0']+([f'A1{jj}' for jj in range(6)] if l>1 else []):
            for b in avail:
                A=subs[a];B=subs[b]
                r=(fn(A.T@QK@B)**2/tot)/((A.shape[1]/384)*(B.shape[1]/384))
                res.append((r,a,b))
        res.sort(reverse=True)
        print(f'L{l}H{j} top q×k blocks (ratio vs random):',' '.join(f'{a}x{b}:{r:.0f}' for r,a,b in res[:10]))
```