```python
import numpy as np
H=6; hd=64; d=384
def hd0(j,l=0):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]
for j in range(6):
    Q,K,V,O=hd0(j)
    print(f'L0H{j} OV sv',np.round(np.linalg.svd(O@V,compute_uv=False)[:40],2))
    print(f'L0H{j} V sv',np.round(np.linalg.svd(V,compute_uv=False)[:40],2))
# random-init baseline for same shapes scaled by lw
rng=np.random.default_rng(1)
lw=W['ln1_w.0']
Vr=rng.standard_normal((64,384))*0.02*lw; Or=rng.standard_normal((384,64))*0.007071
print('rand OV sv',np.round(np.linalg.svd(Or@Vr,compute_uv=False)[:5],3), 'rand V sv',np.round(np.linalg.svd(Vr,compute_uv=False)[:5],3))
# stacked reading matrix of layer 0 attention
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])*lw
print('stack QKV L0 sv',np.round(np.linalg.svd(A,compute_uv=False)[:80],1))
F=W['W_fc.0']*W['ln2_w.0']
print('W_fc.0*ln2w sv',np.round(np.linalg.svd(F,compute_uv=False)[:80],1))
```