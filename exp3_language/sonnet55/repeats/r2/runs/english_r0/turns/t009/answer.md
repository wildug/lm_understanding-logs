W_proj.3 has exactly 28 large singular values, which is presumably the logit/vocab subspace. Now I'll test whether L0H2's QK is a clean rotation (translation-equivariant positional structure) via the eigenvalues of M restricted to the shared Q/K subspace.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
q,k,v,o=hd(0,2); M=q.T@k/8
U,S,Vt=np.linalg.svd(M)
print("sv:",S[:24])
for r in [10,14,20]:
    Z=np.hstack([U[:,:r],Vt[:r].T])
    Qm,Rm,_=np.linalg.svd(Z,full_matrices=False)  # shared space: top singular dirs of stacked
    B=Qm[:,:r]
    A=B.T@M@B
    ev=np.linalg.eigvals(A)
    print("r=%d: |eig| and angle(deg) of M restricted to joint top-r subspace:"%r)
    order=np.argsort(-np.abs(ev))
    print(np.round(np.abs(ev[order]),2))
    print(np.round(np.degrees(np.angle(ev[order])),0))
    sv=np.linalg.svd(A,compute_uv=False); print("restricted sv:",np.round(sv,2))
# O subspace from W_proj.3: where do L3 heads write?
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False); O=Uo[:,:28]
print("fraction of write energy in logit subspace O (dim frac 0.073):")
for l in range(4):
    for j in range(6):
        oo=W[f'W_o.{l}'][:,j*HD:(j+1)*HD]
        print("L%dH%d %.2f"%(l,j,np.linalg.norm(O.T@oo)**2/np.linalg.norm(oo)**2), end=" | ")
    print()
for l in range(4):
    print("W_proj.%d -> O frac %.2f"%(l,np.linalg.norm(O.T@W[f'W_proj.{l}'])**2/np.linalg.norm(W[f'W_proj.{l}'])**2))
```