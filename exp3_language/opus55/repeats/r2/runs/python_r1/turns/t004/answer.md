```python
import numpy as np, scipy.linalg as sl
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def planes(l,j,k=6):
    Q=rd('W_q',l,j); K=rd('W_k',l,j)
    # eigen of Q^T K restricted: use eig of KQ^T (64x64): QK=Q^T K; nonzero eig vecs: v = Q^T w where (K Q^T) w = lam w? check: Q^T K Q^T w = lam Q^T w
    lam,Wv=np.linalg.eig(K@Q.T)
    idx=np.argsort(-np.abs(lam)); out=[]; used=set()
    for i in idx:
        if len(out)>=k: break
        if lam[i].imag<-1e-9: continue
        v=Q.T@Wv[:,i]
        B=np.stack([v.real,v.imag],1) if abs(lam[i].imag)>1e-9 else v.real[:,None]
        B=np.linalg.qr(B)[0]
        out.append((lam[i],B))
    return out
heads=[(0,1),(0,5),(0,3),(0,0),(1,1),(1,3),(1,5),(2,4)]
PL={h:planes(*h) for h in heads}
ref=PL[(0,1)]
print('L0H1 planes:',' '.join(f'{abs(l):.2f}@{np.degrees(np.angle(l)):.0f}' for l,B in ref))
for h in heads[1:]:
    r=[]
    for l,B in PL[h]:
        ov=[np.linalg.norm(Br.T@B)**2/B.shape[1] for _,Br in ref]
        b=int(np.argmax(ov))
        r.append(f'{abs(l):.2f}@{np.degrees(np.angle(l)):.0f}~p{b}({ov[b]:.2f})')
    print(f'L{h[0]}H{h[1]}',' '.join(r))
```