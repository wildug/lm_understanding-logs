```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
hd = 64; H = 6; d = 384
P = np.eye(d) - np.ones((d, d)) / d          # removes the mean direction, as LayerNorm does

def sl(j): return slice(j * hd, (j + 1) * hd)

def OV(l, j):   # residual -> residual map of head (l,j), reading the LN-normalized input
    s = sl(j); g = W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:, s] @ (W[f'W_v.{l}'][s] * g[None, :]) @ P

def RQ(l, j):   # query read map of head (l,j), 64 x 384
    s = sl(j); g = W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s] * g[None, :]) @ P

def RK(l, j):   # key read map of head (l,j), 64 x 384
    s = sl(j); g = W[f'ln1_w.{l}']
    return (W[f'W_k.{l}'][s] * g[None, :]) @ P

def comp(B, A):  # normalized composition score ||B A|| / (||B|| ||A||)
    return np.linalg.norm(B @ A) / (np.linalg.norm(B) * np.linalg.norm(A) + 1e-12)

rng = np.random.default_rng(0)
base = np.mean([comp(rng.standard_normal((64, 384)), rng.standard_normal((384, 384))) for _ in range(5)])
print("random baseline (iid 64x384 @ 384x384):", round(float(base), 4))

heads = [(l, j) for l in range(4) for j in range(H)]
lab = lambda h: f"L{h[0]}H{h[1]}"
OVs = {h: OV(*h) for h in heads}
Rq = {h: RQ(*h) for h in heads}
Rk = {h: RK(*h) for h in heads}
readers = {'K': Rk, 'Q': Rq}

res = {}
for t in ['K', 'Q', 'V']:
    M = np.zeros((24, 24))
    for bi, b in enumerate(heads):
        for ai, a in enumerate(heads):
            if b[0] <= a[0]:          # source must be in an earlier layer
                continue
            if t == 'V':
                M[ai, bi] = comp(OVs[b], OVs[a])
            else:
                M[ai, bi] = comp(readers[t][b], OVs[a])
    res[t] = M

for t in ['K', 'Q', 'V']:
    M = res[t]
    print(f"== {t}-composition: target head <- top source heads (score)")
    for bi, b in enumerate(heads):
        if b[0] == 0:
            continue
        col = M[:, bi]
        top = np.argsort(-col)[:3]
        print(f"  {lab(b)}: " + "  ".join(f"{lab(heads[i])}={col[i]:.3f}" for i in top if col[i] > 0))

for t in ['K', 'Q', 'V']:
    M = res[t]
    print(f"== {t}: source head -> top target heads (score)")
    for ai, a in enumerate(heads):
        if a[0] == 3:
            continue
        row = M[ai]
        top = np.argsort(-row)[:2]
        print(f"  {lab(a)}: " + "  ".join(f"{lab(heads[i])}={row[i]:.3f}" for i in top))

for t in ['K', 'Q']:
    M = res[t]
    flat = np.argsort(-M, axis=None)[:12]
    print(f"== strongest {t}-composition pairs")
    for f in flat:
        ai, bi = np.unravel_index(f, M.shape)
        print(f"  {lab(heads[ai])} -> {lab(heads[bi])}: {M[ai, bi]:.3f}")
```