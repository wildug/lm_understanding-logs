<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64
g=W['ln1_w.0']
for j in [0,3]:
    s=slice(j*hd,(j+1)*hd)
    Wq=W['W_q.0'][s]*g; Wk=W['W_k.0'][s]*g; Wv=W['W_v.0'][s]*g; Wo=W['W_o.0'][:,s]
    QK=Wq.T@Wk/8; OV=Wo@Wv
    print('H',j,'QK sv',np.round(np.linalg.svd(QK,compute_uv=False)[:64],3))
    print('H',j,'OV sv',np.round(np.linalg.svd(OV,compute_uv=False)[:64],2))
# compare: spectrum of the whole-layer reading subspaces: stack q,k,v,fc rows with g and see rank profile
R=np.vstack([W['W_q.0']*g,W['W_k.0']*g,W['W_v.0']*g,W['W_fc.0']*g])
print('reading sv', np.round(np.linalg.svd(R,compute_uv=False)[:80:2],1))
# writing space of layer 0: W_proj cols + W_o
Wr=np.hstack([W['W_proj.0'],W['W_o.0']])
sw=np.linalg.svd(Wr,compute_uv=False);print('writing sv',np.round(sw[:80:2],1))
```