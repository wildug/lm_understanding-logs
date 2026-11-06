```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1)
print('count norm>1',(nf>1).sum(),'>1.5',(nf>1.5).sum(),'>3',(nf>3).sum())
print(np.round(np.sort(nf)[::-1][:40],2))
sel=nf>1.0
Fs=F[sel]
sv=np.linalg.svd(Fs,compute_uv=False); print('sel sv',np.round(sv[:50],2))
# out norms
Pj=W['W_proj.0']; no=np.linalg.norm(Pj,axis=0)
print('corr in/out norm',np.corrcoef(nf,no)[0,1], 'out norm quantiles',np.round(np.quantile(no,[0.1,0.5,0.9]),2))
for l in [1,2,3]:
    F2=W[f'W_fc.{l}']; n2=np.linalg.norm(F2,axis=1); print(l,'fc norms q',np.round(np.quantile(n2,[0.1,0.5,0.9]),2))
```