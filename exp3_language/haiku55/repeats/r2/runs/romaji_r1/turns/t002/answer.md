The composition scores show that layer-1 keys read the output of layer-0 heads 5, 1 and 2 far above the random baseline. The QK eigenstructure and output-subspace overlaps will show whether those heads are positional (rotational), content-matching, or broad.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, L, D = 6, 64, 4, 384
def Wq_h(l, j): return W[f'W_q.{l}'][j*hd:(j+1)*hd]
def Wk_h(l, j): return W[f'W_k.{l}'][j*hd:(j+1)*hd]
def Wv_h(l, j): return W[f'W_v.{l}'][j*hd:(j+1)*hd]
def Wo_h(l, j): return W[f'W_o.{l}'][:, j*hd:(j+1)*hd]

def fmt(z): return f"{z.real:+.2f}{z.imag:+.2f}i"

print("== nonzero eigen of QK (Wk Wq^T, 64x64) and OV (Wv Wo, 64x64)")
for l in range(L):
    for j in range(H):
        Mq = Wk_h(l, j) @ Wq_h(l, j).T
        ev = np.linalg.eigvals(Mq)
        o = np.argsort(-np.abs(ev))
        cfrac = np.sum(np.abs(ev.imag)**2) / np.sum(np.abs(ev)**2)
        Mo = Wv_h(l, j) @ Wo_h(l, j)
        eo = np.linalg.eigvals(Mo)
        oo = np.argsort(-np.abs(eo))
        ocf = np.sum(np.abs(eo.imag)**2) / np.sum(np.abs(eo)**2)
        negf = np.sum(np.abs(eo[eo.real < 0])**2) / np.sum(np.abs(eo)**2)
        print(f"L{l}H{j} QK: " + " ".join(fmt(z) for z in ev[o[:5]]) +
              f" cplxE {cfrac:.2f} | OV tr {np.trace(Mo).real:+.2f} top: " +
              " ".join(fmt(z) for z in eo[oo[:4]]) + f" cplxE {ocf:.2f} negE {negf:.2f}")

def topU(l, j, k=3):
    U, S, Vt = np.linalg.svd(Wo_h(l, j), full_matrices=False)
    return U[:, :k]
def topV(W_name, l, j, k=3):
    A = W[f'{W_name}.{l}'][j*hd:(j+1)*hd]
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:k].T

def overlap(A, B):
    return np.linalg.svd(A.T @ B, compute_uv=False)[0]

for l in range(L):
    print(f"== layer {l}: output-subspace overlap (top-3 left sing. vecs of W_o heads)")
    Us = [topU(l, j) for j in range(H)]
    M = np.array([[overlap(Us[a], Us[b]) for b in range(H)] for a in range(H)])
    print(M)
    print(f"== layer {l}: input-subspace overlap of K-read directions (top-3 right sing. vecs of W_k heads)")
    Ks = [topV('W_k', l, j) for j in range(H)]
    M = np.array([[overlap(Ks[a], Ks[b]) for b in range(H)] for a in range(H)])
    print(M)
    print(f"== layer {l}: input-subspace overlap of V-read directions (top-3 right sing. vecs of W_v heads)")
    Vs = [topV('W_v', l, j) for j in range(H)]
    M = np.array([[overlap(Vs[a], Vs[b]) for b in range(H)] for a in range(H)])
    print(M)

print("== residual-dim concentration of W_o heads (fraction of energy in top-5 / top-20 dims; random ~0.02/0.07)")
for l in range(L):
    parts = []
    for j in range(H):
        e = np.sort(np.sum(Wo_h(l, j)**2, axis=1))[::-1]
        parts.append(f"H{j}: {e[:5].sum()/e.sum():.2f}/{e[:20].sum()/e.sum():.2f}")
    print(f"L{l} " + " | ".join(parts))
```