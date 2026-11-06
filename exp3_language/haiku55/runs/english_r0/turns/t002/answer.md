The per-head numbers suggest a few clear groups. L0H2 has very large QK gains but tiny OV output, which looks like an attention sink. L0H0, H1, H4, H5 have weak QK and strong OV, which looks like near-uniform averaging. L0H3 has a mostly symmetric QK form, which points to similarity matching. Next I'll check which earlier heads write into the Q/K/V inputs of later heads, since that is how a previous-token head would feed an induction head.

```python
import numpy as np
np.random.seed(0)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
hd = 64
P = np.eye(384) - np.ones((384, 384)) / 384   # LayerNorm removes the mean direction

Qe, Ke, Ve, Wr = {}, {}, {}, {}
for l in range(4):
    w1 = W[f'ln1_w.{l}']
    for j in range(6):
        s = slice(j * hd, (j + 1) * hd)
        Qe[(l, j)] = ((W[f'W_q.{l}'][s] * w1[None, :]) @ P)
        Ke[(l, j)] = ((W[f'W_k.{l}'][s] * w1[None, :]) @ P)
        Ve[(l, j)] = ((W[f'W_v.{l}'][s] * w1[None, :]) @ P)
        Wr[(l, j)] = W[f'W_o.{l}'][:, s] @ Ve[(l, j)]   # residual write map of head (l,j)

def comp(R, M):
    return np.linalg.norm(R @ M) / (np.linalg.norm(R) * np.linalg.norm(M) + 1e-12)

R0 = np.random.randn(384, 384) @ P
print('random baseline', round(comp(Ke[(1, 0)], R0), 4))

for l2 in range(1, 4):
    for j2 in range(6):
        tgt = (l2, j2)
        for typ, Rd in [('K', Ke[tgt]), ('Q', Qe[tgt]), ('V', Ve[tgt])]:
            scores = []
            for l1 in range(l2):
                for j1 in range(6):
                    scores.append((comp(Rd, Wr[(l1, j1)]), (l1, j1)))
            scores.sort(reverse=True)
            top = '  '.join(f'L{a}H{b}:{sc:.3f}' for sc, (a, b) in scores[:3])
            print(f'L{l2}H{j2} {typ}<- {top}')

# concentration of the symmetric QK form of L0H2 and L0H3 on residual dims
for (l, j) in [(0, 2), (0, 3)]:
    B = Qe[(l, j)].T @ Ke[(l, j)]
    S = (B + B.T) / 2
    ev, evec = np.linalg.eigh(S)
    order = np.argsort(-np.abs(ev))[:4]
    for o in order:
        v = evec[:, o]
        ipr = (v**2).sum()**2 / (v**4).sum()
        top_dims = np.argsort(-np.abs(v))[:6]
        print(f'L{l}H{j} eig={ev[o]:.3f} participation={ipr:.1f} top_dims={top_dims} vals={v[top_dims]}')
```