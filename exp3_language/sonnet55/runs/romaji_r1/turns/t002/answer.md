
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
H=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s], W[f'W_k.{l}'][s], W[f'W_v.{l}'][s], W[f'W_o.{l}'][:,s]
print("per head: |Wq| |Wk| |Wv| |Wo| , QK sing vals top5, OV sing vals top5")
for l in range(4):
    g1=W[f'ln1_w.{l}']
    for j in range(H):
        q,k,v,o=head(l,j)
        qg=q*g1; kg=k*g1; vg=v*g1
        QK=qg.T@kg/np.sqrt(hd)
        OV=o@vg
        sq=np.linalg.svd(QK,compute_uv=False)[:6]
        so=np.linalg.svd(OV,compute_uv=False)[:6]
        print(l,j,"%.2f %.2f %.2f %.2f"%tuple(np.linalg.norm(a) for a in (qg,kg,vg,o)),"QK",sq,"OV",so)
```