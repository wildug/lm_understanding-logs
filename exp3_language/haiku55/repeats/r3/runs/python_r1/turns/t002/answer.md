Next I'm checking two things: how sharp each head's attention can get, and how strongly each head's output is read by later heads' Q, K and V through the residual stream. The composition scores use only weight products, with the reader's LayerNorm gain included.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
heads = [(l, j) for l in range(4) for j in range(6)]

def hm(l, j):
    s = slice(64 * j, 64 * j + 64)
    return (W[f"W_q.{l}"][s].astype(np.float64), W[f"W_k.{l}"][s].astype(np.float64),
            W[f"W_v.{l}"][s].astype(np.float64), W[f"W_o.{l}"][:, s].astype(np.float64))

print("head    sharp_max   rot_frac  n_cplx  max|Im|  max|Re|   (sharp = max bilinear logit scale with LN gain)")
for l, j in heads:
    Wq, Wk, Wv, Wo = hm(l, j)
    w = W[f"ln1_w.{l}"].astype(np.float64)
    QK = Wq.T @ Wk
    M = (w[:, None] * QK) * w[None, :]
    smax = np.linalg.svd(M, compute_uv=False)[0]
    Ew = (Wk * w[None, :]) @ (Wq * w[None, :]).T
    ev = np.linalg.eigvals(Ew)
    rot = np.sum(np.abs(ev.imag)) / np.sum(np.abs(ev))
    ncx = int(np.sum(np.abs(ev.imag) > 0.05 * np.abs(ev).max()))
    print(f"L{l}H{j} {smax * 384 / 8:10.1f} {rot:9.3f} {ncx:7d} {np.abs(ev.imag).max():8.2f} {np.abs(ev.real).max():8.2f}")

def comp(la, ja, lb, jb, kind, rot=None):
    _, _, Wv_a, Wo_a = hm(la, ja)
    OV = Wo_a @ Wv_a
    if rot is not None:
        OV = rot @ OV @ rot.T
    Wq_b, Wk_b, Wv_b, _ = hm(lb, jb)
    R = {'q': Wq_b, 'k': Wk_b, 'v': Wv_b}[kind]
    wb = W[f"ln1_w.{lb}"].astype(np.float64)
    Reff = R * wb[None, :]
    return np.linalg.norm(Reff @ OV) / (np.linalg.norm(Reff) * np.linalg.norm(OV))

res = {}
for la, ja in heads:
    for lb, jb in heads:
        if lb <= la:
            continue
        for kind in 'qkv':
            res[(la, ja, lb, jb, kind)] = comp(la, ja, lb, jb, kind)

rng = np.random.default_rng(0)
keys = list(res.keys())
base = []
for _ in range(30):
    Q = np.linalg.qr(rng.standard_normal((384, 384)))[0]
    k = keys[rng.integers(len(keys))]
    base.append(comp(*k[:4], k[4], rot=Q))
print("random-rotation baseline: mean %.3f max %.3f" % (np.mean(base), np.max(base)))

for kind in 'qkv':
    items = sorted([(v, k) for k, v in res.items() if k[4] == kind], reverse=True)[:12]
    print(f"top {kind}-composition (writer -> reader):")
    for v, k in items:
        print(f"  L{k[0]}H{k[1]} -> L{k[2]}H{k[3]} {kind}: {v:.3f}")

print("best writer per reader (q and k):")
for lb, jb in heads:
    row = []
    for kind in 'qk':
        cands = [(v, (la, ja)) for (la, ja, lb2, jb2, kk), v in res.items()
                 if lb2 == lb and jb2 == jb and kk == kind]
        if cands:
            v, (la, ja) = max(cands)
            row.append(f"{kind}<-L{la}H{ja}:{v:.3f}")
    print(f"  L{lb}H{jb}  " + "  ".join(row))
```