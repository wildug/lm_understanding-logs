```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
Wq,Wk,Wv,Wo=fold(0)
S=lambda j: slice(64*j,64*j+64)
OVs={j:Wo[:,S(j)]@Wv[S(j)] for j in range(6)}
QKs={j:Wq[S(j)].T@Wk[S(j)] for j in range(6)}
def topsv(M,k):
    U,s,Vt=np.linalg.svd(M); return U[:,:k],s[:k],Vt[:k].T
def overlap(A,B):  # principal cosines between column spaces
    qa,_=np.linalg.qr(A); qb,_=np.linalg.qr(B)
    return np.linalg.svd(qa.T@qb,compute_uv=False)
U4,s4,V4=topsv(OVs[4],3); U0,s0,V0=topsv(OVs[0],3)
print('L0H4 OV read vs write overlap', overlap(V4[:,:2],U4[:,:2]))
print('L0H0 OV read vs write overlap', overlap(V0[:,:2],U0[:,:2]))
print('H4 read vs H0 read', overlap(V4[:,:2],V0[:,:2]), ' H4 write vs H0 write',overlap(U4[:,:2],U0[:,:2]))
for j in [1,5,2,3]:
    Uq,sq,Vk=topsv(QKs[j],8)
    print(f'H{j} QK q-side vs k-side overlap', overlap(Uq,Vk))
    print(f'   H{j} q-side vs H4 read', overlap(Uq,V4[:,:2]),' k-side vs H4 read', overlap(Vk,V4[:,:2]))
    print(f'   H{j} q-side vs H5 q-side', overlap(Uq,topsv(QKs[5],8)[0]))
# coordinate concentration of read/write directions
for name,vec in [('H4read0',V4[:,0]),('H4read1',V4[:,1]),('H4write0',U4[:,0]),('H4write1',U4[:,1]),('H0read0',V0[:,0])]:
    a=np.abs(vec); idx=np.argsort(a)[::-1][:8]
    print(name,'top coords',idx, a[idx], 'participation', (a**2).sum()**2/(a**4).sum())
print('ln1_b.0 norm', np.linalg.norm(W['ln1_b.0']))
```