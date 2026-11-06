```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd)
    D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
print("== L0 QK full sv spectra (D-scaled), every 4th value")
for j in range(6):
    Wq,Wk,Wv,Wo=head(0,j)
    sv=np.linalg.svd(Wq.T@Wk,compute_uv=False)[:64]
    print("L0H%d QK"%j, sv[::4])
    sv=np.linalg.svd(Wo@Wv,compute_uv=False)[:64]
    print("L0H%d OV"%j, sv[::4])
print()
print("== layer-0 read stack spectrum")
R=np.vstack([head(0,j)[i] for j in range(6) for i in (0,1,2)])
sv=np.linalg.svd(R,compute_uv=False)
print(sv[:40]); print(sv[40:400:10])
Rraw=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
sv2=np.linalg.svd(Rraw,compute_uv=False)
print("raw",sv2[:20]); print(sv2[20:400:10])
print()
print("== ln1_w.0 sorted (top 20, bottom 10):")
a=np.sort(W['ln1_w.0']); print(a[-20:]); print(a[:10])
print("ln1_w.0 quantiles", np.quantile(W['ln1_w.0'],[.05,.25,.5,.75,.95]))
print()
print("== per-dim write norms (rows of W_o, W_proj) outliers")
tot=np.zeros(384)
for l in range(4):
    wo=np.linalg.norm(W[f'W_o.{l}'],axis=1); wp=np.linalg.norm(W[f'W_proj.{l}'],axis=1)
    print("layer",l,"W_o row norm mean %.2f max %.2f at %d ; W_proj row norm mean %.2f max %.2f at %d"%(wo.mean(),wo.max(),wo.argmax(),wp.mean(),wp.max(),wp.argmax()))
    print("   top dims W_o:", np.argsort(-wo)[:6], np.sort(wo)[::-1][:6], " W_proj:", np.argsort(-wp)[:6], np.sort(wp)[::-1][:6])
```