<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
# token subspace T from H3 QK
Wq,Wk,Wv,Wo=hm(0,3)
M3=Wq.T@Wk/8
u,s,vt=np.linalg.svd(M3)
B=np.hstack([u[:,:26],vt[:26].T]); Uu,_,_=np.linalg.svd(B,full_matrices=False)
T=Uu[:,:28]; PN=np.eye(d)-T@T.T
# positional-ish subspace: right singular vectors of OV of H0,H3 (value-in) projected to N
src={}
for j in [0,3]:
    a,b,c,e=hm(0,j); OV=e@c
    uu,ss,vv=np.linalg.svd(OV@PN)
    src[j]=(uu,ss,vv)
    print(j, ss[:30])
# Combined positional subspace from both
Vc=np.hstack([src[0][2][:20].T, src[3][2][:20].T])
Up,Sp,_=np.linalg.svd(Vc,full_matrices=False)
print("union sv",Sp[:40])
K=24
Pi=Up[:,:K]
def evinfo(D):
    ev=np.linalg.eigvals(D); 
    nuc=np.linalg.svd(D,compute_uv=False).sum()
    return ev.real.sum()/nuc, np.abs(ev.imag).sum()/np.abs(ev).sum()
for srcj in [0,3]:
    uu,ss,vv=src[srcj]
    a,b,c,e=hm(0,srcj); OV=e@c
    print("source L0H%d"%srcj)
    for l in [1,2,3]:
        row=[]
        for jj in range(H):
            q,k,v,o=hm(l,jj)
            # query side map from source head's value-input coords x_j (raw, scaled by g0 inside c) -> q: Wq OV  (64 x 384)
            Qmap=q@OV  # acts on raw x_j (with g0 included in c)
            Kmap=k      # acts on raw x_k
            D=(Qmap@Pi).T@(Kmap@Pi)/8
            row.append(evinfo(D))
        print(" L",l,["tr/nuc %.2f imag %.2f"%r for r in row])
# control: random pos subspace
rng=np.random.default_rng(0)
Pr=np.linalg.qr(rng.standard_normal((d,K)))[0]
a,b,c,e=hm(0,3); OV=e@c
res=[]
for jj in range(H):
    q,k,v,o=hm(1,jj)
    D=(q@OV@Pr).T@(k@Pr)/8
    res.append(evinfo(D))
print("control random subspace L1",["tr/nuc %.2f imag %.2f"%r for r in res])
```