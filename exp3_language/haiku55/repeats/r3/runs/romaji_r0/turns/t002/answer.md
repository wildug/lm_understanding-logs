```python
import numpy as np

L, H, d = 4, 6, 384
def A(k): return np.asarray(W[k], dtype=np.float64)
Wq = [A(f'W_q.{l}') for l in range(L)]
Wk = [A(f'W_k.{l}') for l in range(L)]
Wv = [A(f'W_v.{l}') for l in range(L)]
Wo = [A(f'W_o.{l}') for l in range(L)]
g1 = [A(f'ln1_w.{l}') for l in range(L)]
g2 = [A(f'ln2_w.{l}') for l in range(L)]
Wfc = [A(f'W_fc.{l}') for l in range(L)]
Wp = [A(f'W_proj.{l}') for l in range(L)]
def s(j): return slice(64*j, 64*j+64)

# score = sqrt(d)*||R W|| / (||R|| ||W||); 1 = what a random alignment gives, >1 = aligned
def sc(R, Wr):
    return np.sqrt(d) * np.linalg.norm(R @ Wr) / (np.linalg.norm(R) * np.linalg.norm(Wr))

# writers: map normalized residual of layer la to residual-stream contribution
writers = {}
for la in range(L):
    for ja in range(H):
        writers[f'H{la}{ja}'] = (la, Wo[la][:, s(ja)] @ Wv[la][s(ja), :] @ np.diag(g1[la]))
    writers[f'M{la}'] = (la, Wp[la])

# readers: map residual to query/key/value/MLP-preactivation at layer lb
readers = {}
for lb in range(L):
    for jb in range(H):
        readers[f'q{lb}{jb}'] = (lb, Wq[lb][s(jb)] @ np.diag(g1[lb]), 'att')
        readers[f'k{lb}{jb}'] = (lb, Wk[lb][s(jb)] @ np.diag(g1[lb]), 'att')
        readers[f'v{lb}{jb}'] = (lb, Wv[lb][s(jb)] @ np.diag(g1[lb]), 'att')
    readers[f'f{lb}'] = (lb, Wfc[lb] @ np.diag(g2[lb]), 'mlp')

res = []
for rn, (lb, R, kind) in readers.items():
    for wn, (la, Wr) in writers.items():
        if la > lb:
            continue
        if la == lb and (kind == 'att' or wn.startswith('M')):
            continue
        res.append((sc(R, Wr), wn, rn))

for typ in ['k', 'q', 'v', 'f']:
    sub = [r for r in res if r[2].startswith(typ)]
    vals = np.array([r[0] for r in sub])
    print(f"== {typ}-readers: n={len(vals)} median={np.median(vals):.3f} "
          f"p95={np.percentile(vals,95):.3f} max={vals.max():.3f}")
    top = sorted(sub, reverse=True)[:14]
    print('  ', [(f"{w}->{rn}", round(v, 2)) for v, w, rn in top])

# per-writer total composition strength with attention keys/queries/values
print("== writer strength (sum of top-3 scores to any later attention reader)")
for wn in writers:
    vals = sorted([r[0] for r in res if r[1] == wn and not r[2].startswith('f')], reverse=True)[:3]
    if vals:
        print(f"{wn}:{np.mean(vals):.2f}", end='  ')
print()
```