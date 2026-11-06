
<invoke name="python">
<parameter name="code">
import numpy as np
for k in sorted(W.keys()):
    a=W[k]; print(k, a.shape, float(np.abs(a).mean()), float(a.std()), float(a.mean()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; hd=64
for l in range(4):
    print("layer",l)
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(nm, "mean %.3f std %.3f min %.3f max %.3f"%(a.mean(),a.std(),a.min(),a.max()), "top idx", np.argsort(-np.abs(a))[:8], np.sort(np.abs(a))[-8:])
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        q=W[f'W_q.{l}'][s]; k=W[f'W_k.{l}'][s]; v=W[f'W_v.{l}'][s]; o=W[f'W_o.{l}'][:,s]
        sq=np.linalg.svd(q,compute_uv=False); sk=np.linalg.svd(k,compute_uv=False); sv=np.linalg.svd(v,compute_uv=False); so=np.linalg.svd(o,compute_uv=False)
        print(f" H{j} |q|={np.linalg.norm(q):.2f} |k|={np.linalg.norm(k):.2f} |v|={np.linalg.norm(v):.2f} |o|={np.linalg.norm(o):.2f}  q sv top {sq[:4]} med {np.median(sq):.3f}; k {sk[:4]} ; v {sv[:4]} ; o {so[:4]}")
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print("ok")
</parameter>
</invoke>


<invoke name="python">
<parameter name="code">
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in sorted(W.keys()):
    a=W[k]; print(k, a.shape, round(float(a.std()),4), round(float(a.mean()),4))
</parameter>
</invoke>


<invoke name="python">
<parameter name="code">
import sys
try:
    print(type(W), len(W))
except Exception as e:
    print("ERR", repr(e))
sys.stdout.flush()
</parameter>
</invoke>

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in sorted(W.keys()):
    a=W[k]; print(k, a.shape, round(float(a.std()),4), round(float(a.mean()),4))
```