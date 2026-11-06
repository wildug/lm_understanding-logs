
<invoke name="bash">
<parameter name="command">echo placeholder</parameter>
</invoke>



<invoke name="bash">
<parameter name="command">echo placeholder</parameter>
</invoke>
```python
import numpy as np
print(len(W), sorted(W.keys())[:10])
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, "mean %.4f std %.4f absmax %.3f" % (a.mean(), a.std(), np.abs(a).max()))
HEADS=6; hd=64
print()
for l in range(4):
    print("Layer", l)
    for j in range(HEADS):
        s = slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]; Wv=W[f'W_v.{l}'][s]; Wo=W[f'W_o.{l}'][:,s]
        QK = Wq.T @ Wk   # 384x384
        OV = Wo @ Wv
        sq = np.linalg.svd(QK, compute_uv=False)
        so = np.linalg.svd(OV, compute_uv=False)
        print(" H%d |Wq|=%.2f |Wk|=%.2f |Wv|=%.2f |Wo|=%.2f QK sv top5 %s  OV sv top5 %s" % (
            j, np.linalg.norm(Wq), np.linalg.norm(Wk), np.linalg.norm(Wv), np.linalg.norm(Wo),
            np.round(sq[:5],2), np.round(so[:5],2)))
```