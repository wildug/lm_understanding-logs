The QK forms are all close to the random-matrix symmetry baseline (about 0.71), and the layer-0 heads have the smallest QK norms. Next I'll measure composition between heads (how much an earlier head's output lies in the subspace a later head reads from), which is the standard way to find induction and previous-token circuits from weights alone. I'll also check how concentrated each head's OV map is.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H, L = 6, 4
N = L * H

def head(l, j):
    s = slice(64*j, 64*j+64)
    return dict(g=W[f'ln1_w.{l}'], Wq=W[f'W_q.{l}'][s], Wk=W[f'W_k.{l}'][s],
                Wv=W[f'W_v.{l}'][s], Wo=W[f'W_o.{l}'][:, s])
hs = [head(l, j) for l in range(L) for j in range(H)]

def nf(A, B):  # normalized Frobenius norm of the product; random 64x384 vs 384x384 gives ~0.05
    return np.linalg.norm(A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12)

# writer: normalized residual (at its LN input) -> residual contribution
OVw = [(h['Wo'] @ h['Wv']) * h['g'][None, :] for h in hs]
Kc = np.full((N, N), np.nan); Qc = np.full((N, N), np.nan)
for a in range(N):
    for b in range(N):
        if b // H <= a // H:
            continue
        hb = hs[b]
        Rk = hb['Wk'] * hb['g'][None, :]
        Rq = hb['Wq'] * hb['g'][None, :]
        Kc[a, b] = nf(Rk, OVw[a])
        Qc[a, b] = nf(Rq, OVw[a])

rng = np.random.default_rng(0)
print("random baseline:", np.round(nf(rng.standard_normal((64, 384)), rng.standard_normal((384, 384))), 3))

def show(M, name):
    print(name, "(rows: writer head; cols: reader head L0H0..L3H5)")
    print("       " + " ".join(f"L{b//H}H{b%H}".rjust(5) for b in range(N)))
    for a in range(N):
        row = " ".join("   ." if np.isnan(M[a, b]) else f"{M[a, b]:5.2f}" for b in range(N))
        print(f"L{a//H}H{a%H}".ljust(7), row)

show(Kc, "K-composition")
show(Qc, "Q-composition")

print("\nOV concentration (fraction of energy in top singular value; participation ratio)")
for a in range(N):
    s = np.linalg.svd(OVw[a], compute_uv=False)
    print(f"L{a//H}H{a%H} top_frac {s[0]**2/np.sum(s**2):.2f} s1 {s[0]:.2f} part_ratio {np.sum(s)**2/np.sum(s**2):6.1f}")
```