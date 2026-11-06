```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def planes(l,j,k=8):
    Q=rd('W_q',l,j); K=rd('W_k',l,j)
    lam,Wv=np.linalg.eig(K@Q.T); idx=np.argsort(-np.abs(lam)); out=[]
    for i in idx:
        if len(out)>=k: break
        if lam[i].imag<-1e-9: continue
        v=Q.T@Wv[:,i]; u=K.T@Wv[:,i]
        B=np.stack([v.real,v.imag,u.real,u.imag],1) if abs(lam[i].imag)>1e-9 else np.stack([v.real,u.real],1)
        out.append((lam[i],np.linalg.svd(B,full_matrices=False)[0][:,:2 if abs(lam[i].imag)>1e-9 else 2]))
    return out
V4=insp(rd('W_v',0,4),2)
for h in [(0,1),(0,5)]:
    print(f'L0H{h[1]}',' '.join(f'{abs(l):.2f}@{np.degrees(np.angle(l)):.0f}:ov{np.linalg.norm(B.T@V4)**2/2:.2f}' for l,B in planes(*h)))
# also: is V4 subspace read by L0H1's Q or K more
for nm in ['W_q','W_k']:
    for j in [1,5,2,3]:
        M=rd(nm,0,j); print(nm,j,'energy on V4 dirs',' '.join(f'{np.linalg.norm(M@V4[:,i]):.2f}' for i in range(2)),'vs fro/sqrt(d)',f'{np.linalg.norm(M)/np.sqrt(384):.2f}')
```