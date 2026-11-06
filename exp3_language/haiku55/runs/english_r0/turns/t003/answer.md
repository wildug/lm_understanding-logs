The K-composition is strong, about ten times the random baseline. L1 keys read the outputs of L0H5, H0 and H1. For an induction circuit, the composed map M = Qe_B^T Ke_B Wr_A should be token-matching, meaning its symmetric part has a large positive spectrum. I'll score each earlier-head to later-head pair with that test.

```python
import numpy as np
np.random.seed(1)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
hd = 64
P = np.eye(384) - np.ones((384, 384)) / 384

Qe, Ke, Ve, Wr = {}, {}, {}, {}
for l in range(4):
    w1 = W[f'ln1_w.{l}']
    for j in range(6):
        s = slice(j * hd, (j + 1) * hd)
        Qe[(l, j)] = (W[f'W_q.{l}'][s] * w1[None, :]) @ P
        Ke[(l, j)] = (W[f'W_k.{l}'][s] * w1[None, :]) @ P
        Ve[(l, j)] = (W[f'W_v.{l}'][s] * w1[None, :]) @ P
        Wr[(l, j)] = W[f'W_o.{l}'][:, s] @ Ve[(l, j)]

def match(M):
    # M maps the query residual h_i and the earlier-head input h_{j-1}: score(i,j) = h_i^T M h_{j-1}
    S = (M + M.T) / 2
    ev = np.linalg.eigvalsh(S)
    n = np.linalg.norm(M)
    return ev[-1] / n, -ev[0] / n

R = np.random.randn(384, 384) @ P
print('random baseline (pos, neg):', [round(x, 4) for x in match(Qe[(1, 0)].T @ Ke[(1, 0)] @ R)])

for lb in range(1, 4):
    for jb in range(6):
        tgt = (lb, jb)
        M_b = Qe[tgt].T @ Ke[tgt]
        scores = []
        for la in range(lb):
            for ja in range(6):
                M = M_b @ Wr[(la, ja)]
                pos, neg = match(M)
                scores.append((pos, neg, (la, ja)))
        scores.sort(key=lambda t: -t[0])
        top = '  '.join(f'L{a}H{b}:pos{p:.3f}/neg{n:.3f}' for p, n, (a, b) in scores[:3])
        print(f'L{lb}H{jb} <- {top}')
```