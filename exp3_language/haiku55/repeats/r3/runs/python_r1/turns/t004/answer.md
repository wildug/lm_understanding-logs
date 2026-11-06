The composition matrices show that the keys in layers 1 to 3 read mainly from the two broad heads, L0H0 and L0H4, and not from the sharp positional heads. I want to test whether the layer-0 and layer-1 MLPs read the local heads' outputs, which would indicate character-bigram features.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

def hm(l, j):
    s = slice(64 * j, 64 * j + 64)
    return (W[f"W_q.{l}"][s].astype(np.float64), W[f"W_k.{l}"][s].astype(np.float64),
            W[f"W_v.{l}"][s].astype(np.float64), W[f"W_o.{l}"][:, s].astype(np.float64))

def ov(l, j):
    _, _, Wv, Wo = hm(l, j)
    return Wo @ Wv

print("MLP input read-energy in head output subspaces. ratio = energy / (k/384), so 1.0 means no preference.")
print("top4 = top-4 left singular vectors of OV; full = all 64 directions of Wo_h")
for lm in [0, 1]:
    A = W[f"W_fc.{lm}"].astype(np.float64) * W[f"ln2_w.{lm}"].astype(np.float64)[None, :]
    tot = np.sum(A ** 2)
    print(f"--- MLP of layer {lm} (heads of layers 0..{lm})")
    for la in range(lm + 1):
        for j in range(6):
            U, S, _ = np.linalg.svd(ov(la, j))
            e4 = np.sum((A @ U[:, :4]) ** 2) / tot
            e64 = np.sum((A @ U[:, :64]) ** 2) / tot
            print(f"  L{la}H{j}: top4 ratio={e4 / (4 / 384):7.2f}  full64 ratio={e64 / (64 / 384):6.2f}  ovtop_sv={S[0]:.2f}")
```