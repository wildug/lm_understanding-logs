```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Tok=orth(np.hstack([v3[:28].T,v0[:16].T]),32)
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
# make Tok orthogonal to Pos
Tp=Tok-Pos@(Pos.T@Tok); Tp=orth(Tp,24)
ks={}
for j in [1,2,4,5]:
    QK=QKl(0,j)
    # key-side map for typical query: use top singular
    u,s,vt=np.linalg.svd(QK)
    k=vt[0]*np.sign(u[:,0].sum())
    ks[j]=Tp.T@k
    print(j, 'norm of k in Tok-perp-Pos: %.2f'%np.linalg.norm(ks[j]))
for a in ks:
    print(a,[round(float(ks[a]@ks[b]/np.linalg.norm(ks[a])/np.linalg.norm(ks[b])),2) for b in ks])
# How does the token part of k relate to the top token directions read by L0H3 value (a proxy of frequency/importance)?
_,s3,v3b=np.linalg.svd(OVl(0,3)@Tp)
for a in ks:
    c=v3b@ks[a]/np.linalg.norm(ks[a])
    print(a,'k_tok on L0H3-value sing dirs:',c[:12])
```