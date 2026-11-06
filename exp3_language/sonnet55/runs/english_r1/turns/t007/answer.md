<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
Wp3=W["W_proj.3"]; Wo3=W["W_o.3"]
s=np.linalg.svd(Wp3,compute_uv=False)
print("W_proj.3 sv (first 45):",s[:45]); print("   then:",s[45:70:3], " ... tail", s[100],s[200],s[380])
s2=np.linalg.svd(np.hstack([Wo3,Wp3]),compute_uv=False)
print("[W_o.3|W_proj.3] sv (first 45):",s2[:45])
# random init expectations
rnd=np.random.RandomState(0).normal(0,0.007071,(384,1536)); print("init-noise sv top/bottom:",np.linalg.svd(rnd,compute_uv=False)[[0,100,383]])
# same for other layers' W_proj for comparison
for l in range(3):
    ss=np.linalg.svd(W[f"W_proj.{l}"],compute_uv=False); print(f"W_proj.{l} sv first 10:",ss[:10]," @30:",ss[30]," @60:",ss[60], " @120:",ss[120])
# Effective rank measures
def pr(sv): return (sv**2).sum()**2/(sv**4).sum()
print("participation ratio W_proj.3: %.1f ; [Wo3|Wp3]: %.1f"%(pr(s),pr(s2)))
print("energy fraction in top k of [Wo3|Wp3]:",[ (k, round(float((s2[:k]**2).sum()/(s2**2).sum()),3)) for k in [10,20,24,26,27,28,29,30,35,40]])
```