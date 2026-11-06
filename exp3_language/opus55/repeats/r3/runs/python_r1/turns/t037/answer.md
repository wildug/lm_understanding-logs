```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
hm={j:headmats(0,j) for j in range(6)}
fc=W['W_fc.0']*W['ln2_w.0']; pj=W['W_proj.0']
cn=np.linalg.norm(pj,axis=0); alive=np.where(cn>0.5)[0]
F=fc[alive]
print('alive fc0 sv', np.linalg.svd(F,compute_uv=False)[:60].round(1))
# attention output subspace
outs=[]
for j in range(6):
    OV=hm[j][3]@hm[j][2]; U,S,Vt=np.linalg.svd(OV); k=int((S>0.1*S[0]).sum()); outs.append(U[:,:k]*S[:k])
A=np.hstack(outs); UA,SA,_=np.linalg.svd(A,full_matrices=False); kA=int((SA>0.05*SA[0]).sum()); Aq=UA[:,:kA]
print('attn out dims',kA)
Fp=F-(F@Aq)@Aq.T
s=np.linalg.svd(Fp,compute_uv=False); print('fc0 alive projected off attn-out sv', s[:60].round(1))
```