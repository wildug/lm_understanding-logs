```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
g=W['ln1_w.0']
M=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s_raw=np.linalg.svd(M,compute_uv=False)
Mg=M*g
s=np.linalg.svd(Mg,compute_uv=False)
print("raw sv:",s_raw[:40]); print(s_raw[100:400:20])
print("gain-scaled sv:",s[:40]); print(s[100:400:20])
F=W['W_fc.0']*W['ln2_w.0']
sf=np.linalg.svd(F,compute_uv=False); print("fc0 sv:",sf[:40]); print(sf[100:400:20])
print("sorted ln1_w.0:",np.sort(g)[::-1][:30]); print(np.sort(g)[:20])
print("hist ln1_w.0",np.histogram(g,bins=10))
cn=np.linalg.norm(M,axis=0)
print("corr colnorm vs gain",np.corrcoef(cn,g)[0,1])
for l in range(4):
    print(l, "ln1_w top dims", np.argsort(-W[f'ln1_w.{l}'])[:10], "ln2_w low dims", np.argsort(W[f'ln2_w.{l}'])[:8], np.sort(W[f'ln2_w.{l}'])[:8])
```