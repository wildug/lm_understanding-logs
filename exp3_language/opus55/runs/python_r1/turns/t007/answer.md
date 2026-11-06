```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
readers={}
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        readers[f'q{l}{j}']=W[f'W_q.{l}'][s]*w; readers[f'k{l}{j}']=W[f'W_k.{l}'][s]*w; readers[f'v{l}{j}']=W[f'W_v.{l}'][s]*w
    readers[f'fc{l}']=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
def report(name,O,minl=1):
    k=O.shape[1]
    rr={n:(fn(R@O)**2)/(fn(R)**2)/(k/384) for n,R in readers.items() if int(n[-2] if n[0]!='f' else n[-1])>=minl}
    top=sorted(rr.items(),key=lambda t:-t[1])[:14]
    print(name,f'(k={k})',' '.join(f'{n}:{v:.1f}' for n,v in top), '| fc:',' '.join(f'{n}:{v:.1f}' for n,v in rr.items() if n.startswith('fc')))
for l in [1,2]:
    for j in range(6):
        Wq,Wk,Wv,Wo=hd(l,j); u,s,vt=np.linalg.svd(Wo@Wv)
        report(f'L{l}H{j} out',u[:,:16],minl=l+1)
for l in [0,1,2]:
    u,s,vt=np.linalg.svd(W[f'W_proj.{l}'])
    report(f'MLP{l} out top8',u[:,:8],minl=l+1)
    report(f'MLP{l} out 8-40',u[:,8:40],minl=l+1)
# token subspace T read by later layers (residual still contains raw token embedding)
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
report('T (token subspace from L0H1 V)',T,minl=1)
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
report('P (positional plane)',P,minl=1)
```