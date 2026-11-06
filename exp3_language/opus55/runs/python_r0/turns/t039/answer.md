```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
lw0=W['ln1_w.0']
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
Er=np.linalg.qr(T/lw0[:,None])[0]; Prr=np.linalg.qr(P/lw0[:,None])[0]
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=np.linalg.qr(OVh(5)@T)[0]; X1=np.linalg.qr(OVh(1)@T)[0]
U4=svd(OVh(4))[0][:,:3]; U0=svd(OVh(0))[0][:,:3]
subs={'E':Er,'Pos':Prr,'X5':X5,'X1':X1,'U04':np.linalg.qr(np.hstack([U4,U0]))[0]}
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
names=list(subs)
print('fraction of ||QK||^2 in block (query-sub x key-sub); rows=query, cols=key; dims',{k:v.shape[1] for k,v in subs.items()})
for l in range(1,4):
    for j in range(6):
        M=QKB(l,j); n2=np.linalg.norm(M)**2
        blk={ (a,b): np.linalg.norm(subs[a].T@M@subs[b])**2/n2 for a in names for b in names}
        top=sorted(blk.items(),key=lambda x:-x[1])[:6]
        print(f'L{l}H{j}',' '.join(f'{a}x{b}:{v:.2f}' for (a,b),v in top))
```