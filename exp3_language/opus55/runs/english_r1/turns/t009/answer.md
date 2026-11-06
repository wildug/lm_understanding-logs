```python
import numpy as np
lw=W['ln1_w.0']
for j in range(6):
    s=slice(64*j,64*j+64)
    print(j,'raw|K|',round(float(np.linalg.norm(W['W_k.0'][s])),2),'raw|V|',round(float(np.linalg.norm(W['W_v.0'][s])),2),
          'raw|Q| std per entry',round(float(W['W_q.0'][s].std()),4), 'K std',round(float(W['W_k.0'][s].std()),4),'V std',round(float(W['W_v.0'][s].std()),4),'O std',round(float(W['W_o.0'][:,s].std()),4))
Vu=np.concatenate([W['W_v.0'][64*j:64*j+64] for j in [0,1,4,5]])*lw
s=np.linalg.svd(Vu,compute_uv=False); print('uniform heads V folded sv',np.round(s[:60],2))
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw) for j in [0,1,4,5])
s=np.linalg.svd(OVu,compute_uv=False); print('sum OV uniform sv',np.round(s[:60],2))
s=np.linalg.svd(W['W_fc.0']*lw,compute_uv=False); print('W_fc.0 folded sv',np.round(s[:80],2))
s=np.linalg.svd(W['W_v.0']*lw,compute_uv=False); print('W_v.0 folded sv',np.round(s[:80],2))
```