
<invoke name="bash">
<parameter name="command">echo "retry 2"</parameter>
</invoke>

Again: a single code block, no tool call.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)

w = W['ln1_w.0']
def eff(name, j):
    s = slice(64*j, 64*(j+1))
    return W[f'{name}.0'][s] * w[None, :]

# full spectrum of H2 QK
M2 = eff('W_q', 2).T @ eff('W_k', 2) / 8
sv = np.linalg.svd(M2, compute_uv=False)
print("L0H2 QK sv:", np.round(sv[:40], 2))
print("cum energy frac at 8,16,24,32,48,64:", [round(float((sv[:r]**2).sum() / (sv**2).sum()), 3) for r in (8, 16, 24, 32, 48, 64)])

# subspace P read by H2 (q and k rows)
Pq = np.linalg.svd(eff('W_q', 2), full_matrices=False)[2]   # (64,384) orthonormal rows
Pk = np.linalg.svd(eff('W_k', 2), full_matrices=False)[2]
cos = np.linalg.svd(Pq @ Pk.T, compute_uv=False)
print("principal cos between H2 q-rowspace and k-rowspace:", np.round(cos[::4], 3))
P = np.linalg.svd(np.vstack([eff('W_q', 2), eff('W_k', 2)]), full_matrices=False)
Pbasis = P[2][:64]   # top 64 directions of the union

# per-dim energy correlations
def dimE(M): return (M**2).sum(0)
feats = {}
for j in range(6):
    for nm in ['W_q', 'W_k', 'W_v']:
        feats[f'{nm[2]}{j}'] = dimE(eff(nm, j))
feats['fc'] = dimE(W['W_fc.0'] * w[None, :])
feats['lnw'] = w**2
names = list(feats)
C = np.corrcoef(np.array([feats[n] for n in names]))
print("per-dim energy correlation (L0 read side)")
print("     " + " ".join(f"{n:>5}" for n in names))
for i, n in enumerate(names):
    print(f"{n:>5}" + " ".join(f"{C[i,k]:5.2f}" for k in range(len(names))))

# how much of each L0 head's read space lies inside H2's pos-ish subspace
print("\nfraction of read-space energy inside H2 q/k union subspace (64 dims; random baseline 0.167)")
for j in range(6):
    out = []
    for nm in ['W_q', 'W_k', 'W_v']:
        E = eff(nm, j)
        out.append((np.linalg.norm(E @ Pbasis.T)**2) / (np.linalg.norm(E)**2))
    print(f"L0H{j} q,k,v:", np.round(out, 3))
E = W['W_fc.0'] * w[None, :]
print("fc0:", round(float(np.linalg.norm(E @ Pbasis.T)**2 / np.linalg.norm(E)**2), 3))

# OV circuits of L0 heads: read vs write overlap, trace/fro (copy-like if positive)
print("\nL0 OV circuits")
for j in range(6):
    s = slice(64*j, 64*(j+1))
    OV = W['W_o.0'][:, s] @ (W['W_v.0'][s] * w[None, :])   # (384,384)
    svs = np.linalg.svd(OV, compute_uv=False)
    ev = np.linalg.eigvals(OV)
    print(f"L0H{j} OV sv {np.round(svs[:5],2)}  trace {np.trace(OV):.2f} fro {np.linalg.norm(OV):.2f}  top real eig {np.round(np.sort(ev.real)[::-1][:4],2)}  min real eig {np.round(np.sort(ev.real)[:3],2)}")
    # write subspace overlap with H2 read subspace
    Wr = W['W_o.0'][:, s]
    print("    write-space energy inside H2 subspace:", round(float(np.linalg.norm(Pbasis @ Wr)**2 / np.linalg.norm(Wr)**2), 3))
```