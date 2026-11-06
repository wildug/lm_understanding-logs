<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
g=W['ln1_w.0']; b=W['ln1_b.0']
print(np.sort(g)[::-1][:20], np.sort(g)[:10])
print(np.percentile(g,[1,5,25,50,75,95,99]))
print("b pct", np.percentile(b,[1,5,25,50,75,95,99]))
g2=W['ln2_w.0']; print(np.percentile(g2,[1,5,25,50,75,95,99]))
# singular spectra of layer-0 input-side weights (raw)
for name in ['W_q.0','W_k.0','W_v.0','W_fc.0']:
    sv=np.linalg.svd(W[name],compute_uv=False)
    print(name, sv[:30], sv[-3:])
St=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0'],W['W_fc.0']])
sv=np.linalg.svd(St,compute_uv=False); print("stack",sv[:60]); print(sv[60:400:20])
# output side of layer 0
for name in ['W_o.0','W_proj.0']:
    sv=np.linalg.svd(W[name],compute_uv=False); print(name, sv[:30], sv[-3:])
```