```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topsub(M,k):  # top-k right singular vectors (input space) and singular values
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:k].T, s
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j)
    print(f'L0H{j} sv Wq',np.round(np.linalg.svd(Wq,compute_uv=False)[:8],2),'Wk',np.round(np.linalg.svd(Wk,compute_uv=False)[:8],2),'Wv',np.round(np.linalg.svd(Wv,compute_uv=False)[:8],2),'OV',np.round(np.linalg.svd(Wo@Wv,compute_uv=False)[:6],2))
k=6
subs={}
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j)
    subs[f'Q{j}']=topsub(Wq,k)[0]; subs[f'K{j}']=topsub(Wk,k)[0]; subs[f'V{j}']=topsub(Wv,k)[0]
    u,s,vt=np.linalg.svd(Wo,full_matrices=False); subs[f'O{j}']=u[:,:k]
w2=W['ln2_w.0']; subs['FC0']=topsub(W['W_fc.0']*w2,k)[0]
names=list(subs)
def ov(A,B): return (fn(A.T@B)**2)/min(A.shape[1],B.shape[1])
print('random overlap ~',k/384)
print('      '+' '.join(f'{n:>5}' for n in names))
for a in names:
    print(f'{a:>5} '+' '.join(f'{ov(subs[a],subs[b]):5.2f}' for b in names))
# L0H4 OV eigen
Wq,Wk,Wv,Wo=hd(0,4); M=Wv@Wo; ev=np.linalg.eigvals(M); ev=ev[np.argsort(-abs(ev))]; print('L0H4 OV eig top',np.round(ev[:8],2))
# similarity of heads within layers: cosine between flattened QK and between OV
for l in range(4):
    QKs=[];OVs=[]
    for j in range(6):
        Wq,Wk,Wv,Wo=hd(l,j); QKs.append((Wq.T@Wk).ravel()); OVs.append((Wo@Wv).ravel())
    QKs=np.array(QKs);OVs=np.array(OVs)
    cq=QKs@QKs.T/np.outer(fn(QKs,axis=1),fn(QKs,axis=1)); co=OVs@OVs.T/np.outer(fn(OVs,axis=1),fn(OVs,axis=1))
    print(f'layer {l} QK cos\n',np.round(cq,2),'\nOV cos\n',np.round(co,2))
```