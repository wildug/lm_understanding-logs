The composition results point to a clear structure. Layer-0 heads L0H1, L0H2, L0H4 and L0H5 write rank-1 (scalar-like) signals that layer-1 and layer-2 keys read strongly (K-composition about 0.3 to 0.5, against a random baseline of 0.05). Layer-0 heads with full-rank OV (L0H0, L0H3) show almost no key composition. Next I'll check whether the rank-1 writers share input and output directions, and which residual dimensions they use.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H, L = 6, 4
N = L * H
def lab(a): return f"L{a//H}H{a%H}"
def head(l, j):
    s = slice(64*j, 64*j+64)
    return dict(g=W[f'ln1_w.{l}'], Wv=W[f'W_v.{l}'][s], Wo=W[f'W_o.{l}'][:, s])
hs = [head(l, j) for l in range(L) for j in range(H)]
OVw = [(h['Wo'] @ h['Wv']) * h['g'][None, :] for h in hs]   # residual-in (normalized, LN gain folded) -> residual-out

U, S, V = [], [], []
for a in range(N):
    u, s, vt = np.linalg.svd(OVw[a])
    U.append(u[:, 0]); S.append(s[0]); V.append(vt[0])
Cu = np.array([[abs(U[a] @ U[b]) for b in range(N)] for a in range(N)])
Cv = np.array([[abs(V[a] @ V[b]) for b in range(N)] for a in range(N)])

print("top output-direction pairs |cos|>0.25:")
for a in range(N):
    for b in range(a+1, N):
        if Cu[a, b] > 0.25: print(f"  out {lab(a)}-{lab(b)} {Cu[a,b]:.2f}")
print("top input-direction pairs |cos|>0.25:")
for a in range(N):
    for b in range(a+1, N):
        if Cv[a, b] > 0.25: print(f"  in  {lab(a)}-{lab(b)} {Cv[a,b]:.2f}")

print("\nper head: top-1 output dir and input dir (sign-normalized), IPR = effective number of dims")
for a in range(N):
    u, v = U[a], V[a]
    if u[np.argmax(np.abs(u))] < 0: u, v = -u, -v
    ipr_u = 1.0 / np.sum(u**4)
    ipr_v = 1.0 / np.sum(v**4)
    top_u = np.argsort(-np.abs(u))[:6]
    top_v = np.argsort(-np.abs(v))[:6]
    print(f"{lab(a)} s1={S[a]:6.2f} effdims_out={ipr_u:6.1f} effdims_in={ipr_v:6.1f} "
          f"outdims={list(top_u)} outvals={np.round(u[top_u],2).tolist()} "
          f"indims={list(top_v)} invals={np.round(v[top_v],2).tolist()}")

print("\nlayer-0 ln1_w gain at the top input dims of L0H5 and L0H1:")
g0 = W['ln1_w.0']
for a in [1, 5]:
    top_v = np.argsort(-np.abs(V[a]))[:6]
    print(lab(a), "dims", list(top_v), "ln1_w.0", np.round(g0[top_v], 2).tolist())
```