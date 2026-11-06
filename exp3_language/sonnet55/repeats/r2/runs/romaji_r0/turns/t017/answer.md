<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
q,k,v,o=hm(0,3); M3=q.T@k/8
u,s,vt=np.linalg.svd(M3)
B=np.hstack([u[:,:26],vt[:26].T]); Uu,_,_=np.linalg.svd(B,full_matrices=False)
T=Uu[:,:28]
S=T.T@((M3+M3.T)/2)@T   # 28x28
ev,evec=np.linalg.eigh(S)
idx=np.argsort(-ev); ev=ev[idx]; evec=evec[:,idx]
print("sym eigenvalues in T:",ev)
A=T.T@M3@T; print("asym part norm / sym part norm in T:", np.linalg.norm((A-A.T)/2), np.linalg.norm((A+A.T)/2))
E=T@evec   # 384x28 candidate token directions
def expand(vec): 
    c=E.T@vec; return c/np.linalg.norm(vec)
print("eigen-index: 0..27")
for j in range(H):
    q,k,v,o=hm(0,j); M=q.T@k/8
    uu,ss,vv=np.linalg.svd(M)
    a,b,c,e=hm(0,j); OV=e@c
    uo,so,vo=np.linalg.svd(OV)
    print(f"H{j} qdir:",expand(uu[:,0]))
    print(f"H{j} kdir:",expand(vv[0]))
    print(f"H{j} OVin1:",expand(vo[0]))
    if j in (1,2,4,5): print(f"H{j} OVin2:",expand(vo[1]))
```