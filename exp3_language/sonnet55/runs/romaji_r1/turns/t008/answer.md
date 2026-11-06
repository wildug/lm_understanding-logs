<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
q3,k3,v3,o3=parts(0,3)
OV3=o3@v3
u,s,vt=np.linalg.svd(OV3)
T=vt[:28].T          # token-ish input subspace (right sing vecs of H3 OV)
O3=OV3@T             # outputs of H3 for inputs in T (384 x 28)
print("H3 OV on T: sv",np.linalg.svd(O3,compute_uv=False)[:5])
# also T0 for current token: use same T
print("score tr(A)/|A|_F for A = T^T QK OV3 T (Q reads current token, K reads H3-output of key token) and A' = (OV3T)^T QK T (Q reads H3 output, K reads current token)")
for l in (1,2,3):
    for j in range(6):
        q,k,v,o=parts(l,j); QK=q.T@k
        A=T.T@QK@O3; A2=O3.T@QK@T
        # also same-token matching: T^T QK T
        A3=T.T@QK@T
        f=lambda A:np.trace(A)/np.linalg.norm(A)
        sym=lambda A:np.linalg.eigvalsh((A+A.T)/2)
        print(l,j,"ind %.2f (|A|=%.2f)  rev %.2f (|A|=%.2f)  same-token QK %.2f (|A|=%.2f)  sym eig pos frac same-token %.2f"%(f(A),np.linalg.norm(A),f(A2),np.linalg.norm(A2),f(A3),np.linalg.norm(A3),(lambda e:e[e>0].sum()/np.abs(e).sum())(sym(A3))))
# L0 heads: same-token QK in T for L0 heads (q,k both read embeddings)
for j in range(6):
    q,k,v,o=parts(0,j); QK=q.T@k; A3=T.T@QK@T
    print("L0H%d same-token tr/|A| %.2f |A|=%.2f total|QK|=%.2f"%(j,np.trace(A3)/np.linalg.norm(A3),np.linalg.norm(A3),np.linalg.norm(QK)))
```