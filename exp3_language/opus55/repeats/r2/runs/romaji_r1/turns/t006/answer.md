```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# B = output subspace of L0 low-rank heads
M=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); M.append((u[:,:2]*s[:2]).T)
M=np.vstack(M); u,s,vt=np.linalg.svd(M); print("B sv",s[:5]); B=vt[:3]   # rows: residual directions
for l in range(1,4):
    b=W[f'ln1_b.{l}']; w=W[f'ln1_w.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd)
        q,k,v,o=H(l,j)
        qb=W[f'W_q.{l}'][s_]@b; kb=W[f'W_k.{l}'][s_]@b
        r=k.T@qb      # key-side readout of constant query
        QK=q.T@k
        # fraction of QK (Frobenius) whose key-side lies in B / query-side in B
        kB=np.linalg.norm(QK@B.T)/np.linalg.norm(QK); qB=np.linalg.norm(B@QK)/np.linalg.norm(QK)
        # top singular vecs
        uu,ss,vv=np.linalg.svd(QK)
        print(f"L{l}H{j} |qb|={np.linalg.norm(qb):.2f} |kb|={np.linalg.norm(kb):.2f} |r|={np.linalg.norm(r):.2f} r-in-B={np.linalg.norm(B@r)/np.linalg.norm(r):.2f} B@r={B@r} | QK keyside-in-B {kB:.2f} queryside-in-B {qB:.2f} | top sv {ss[0]:.1f}: key dir in B {np.linalg.norm(B@vv[0]):.2f} query dir vs b-dir cos {abs(uu[:,0]@ (b/np.linalg.norm(b))):.2f}")
```