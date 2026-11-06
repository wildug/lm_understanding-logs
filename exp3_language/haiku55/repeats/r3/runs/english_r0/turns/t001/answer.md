="```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
keys = sorted(W.keys())
print("n tensors:", len(keys))
print("keys:", keys)
for k in keys:
    a = np.asarray(W[k])
    if a.ndim == 2:
        print(f"{k:12s} {str(a.shape):12s} fro={np.linalg.norm(a):8.3f} std={a.std():.4f} absmax={np.abs(a).max():.3f}")
    else:
        print(f"{k:12s} {str(a.shape):12s} mean={a.mean():.4f} std={a.std():.4f} min={a.min():.3f} max={a.max():.3f}")
print()
for l in range(4):
    Wq, Wk, Wv, Wo = W[f"W_q.{l}"], W[f"W_k.{l}"], W[f"W_v.{l}"], W[f"W_o.{l}"]
    print("layer", l, "(head: |Wq_h| |Wk_h| |Wv_h| |Wo_h|)")
    for j in range(6):
        s = slice(64*j, 64*j+64)
        print(" ", j, "q %.2f k %.2f v %.2f o %.2f" % (np.linalg.norm(Wq[s]), np.linalg.norm(Wk[s]), np.linalg.norm(Wv[s]), np.linalg.norm(Wo[:, s])))
print()
for l in range(4):
    for nm in ["ln1", "ln2"]:
        w = W[f"{nm}_w.{l}"]; b = W[f"{nm}_b.{l}"]
        top = np.argsort(-np.abs(w))[:6]
        print(f"{nm} L{l}: w mean {w.mean():.3f} std {w.std():.3f} | b mean {b.mean():.3f} std {b.std():.3f} | top|w| dims {top} vals {np.round(w[top],2)}")
print()
for l in range(4):
    fc = W[f"W_fc.{l}"]; pr = W[f"W_proj.{l}"]
    rn = np.linalg.norm(fc, axis=1); cn = np.linalg.norm(pr, axis=0)
    print(f"mlp L{l}: fc row-norm q[0,.1,.5,.9,1]={np.round(np.quantile(rn,[0,.1,.5,.9,1]),2)}  proj col-norm q={np.round(np.quantile(cn,[0,.1,.5,.9,1]),2)}")
```"