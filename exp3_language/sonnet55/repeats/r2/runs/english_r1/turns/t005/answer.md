<invoke name="bash">
<parameter name="command">echo "retry 4"</parameter>
</invoke>

One code block only, as required.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)

w1 = W['ln1_w.0']; w2 = W['ln2_w.0']
def effL(name, j, w=w1):
    s = slice(64*j, 64*(j+1))
    return W[f'{name}.0'][s] * w[None, :]

# rebuild B (20-dim dominant eigenspace of H2 QK)
M2 = effL('W_q', 2).T @ effL('W_k', 2) / 8
ev, evec = np.linalg.eig(M2)
idx = np.argsort(-np.abs(ev))
sel = [i for i in idx if abs(ev[i]) > 0.3]
cols = []
for i in sel:
    cols.append(evec[:, i].real); cols.append(evec[:, i].imag)
Bm = np.array(cols).T
Ub, Sb, _ = np.linalg.svd(Bm, full_matrices=False)
B = Ub[:, Sb > 1e-2]
print("B dim", B.shape[1])

# token-feature subspace estimate T: what the broad heads (H0,H1,H4,H5) read through V, weighted by OV gain
Vs = np.vstack([effL('W_v', j) for j in (0, 1, 4, 5)])
_, sT, VtT = np.linalg.svd(Vs, full_matrices=False)
print("stacked V sv:", np.round(sT[:12], 2))
for r in (3, 6, 12, 20):
    T = VtT[:r].T
    cosB = np.linalg.svd(B.T @ T, compute_uv=False)
    print(f"T rank {r}: overlap with B (frac of T energy in B) {np.linalg.norm(B.T @ T)**2 / r:.3f}  top cos {np.round(cosB[:4],2)}  (random baseline {B.shape[1]/384:.3f})")

# where each L0 head's V reads and O writes, relative to B
print("\nfraction of energy inside B (baseline 0.052):")
for j in range(6):
    s = slice(64*j, 64*(j+1))
    Vr = effL('W_v', j); Ow = W['W_o.0'][:, s]
    print(f" L0H{j}: V-read {np.linalg.norm(Vr @ B)**2/np.linalg.norm(Vr)**2:.3f}  O-write {np.linalg.norm(B.T @ Ow)**2/np.linalg.norm(Ow)**2:.3f}")
E1 = W['W_fc.0'] * w2[None, :]
print(" MLP0 fc read (ln2 scaled):", round(float(np.linalg.norm(E1 @ B)**2 / np.linalg.norm(E1)**2), 3))
Pj = W['W_proj.0']
print(" MLP0 proj write:", round(float(np.linalg.norm(B.T @ Pj)**2 / np.linalg.norm(Pj)**2), 3))

# MLP0 reading of each head's write space (ln2 scaled), baseline ~0.05
print("\nMLP0 fc composition with head outputs (ln2 scaled):")
for j in range(6):
    s = slice(64*j, 64*(j+1))
    O = W['W_o.0'][:, s] @ effL('W_v', j)
    print(f" L0H{j}: {np.linalg.norm(E1 @ O)/(np.linalg.norm(E1)*np.linalg.norm(O)):.3f}")

# H2 OV: read subspace vs write subspace
s = slice(128, 192)
OV2 = W['W_o.0'][:, s] @ effL('W_v', 2)
U, S, Vt = np.linalg.svd(OV2)
r = 13
Rd = Vt[:r].T; Wr = U[:, :r]
print("\nH2 OV top-13 read space overlap with B:", round(float(np.linalg.norm(B.T @ Rd)**2 / r), 3),
      " write space overlap with B:", round(float(np.linalg.norm(B.T @ Wr)**2 / r), 3))
print("H2 OV read vs write alignment (mean sq cos of principal angles):", round(float(np.linalg.norm(Rd.T @ Wr)**2 / r), 3))
# is H2 OV like an (orthogonal) copy: eigenvalues of Rd^T OV Rd-ish
Mproj = Wr.T @ OV2 @ Wr
print("H2 OV projected on write space: trace/fro", round(float(np.trace(Mproj)), 3), round(float(np.linalg.norm(Mproj)), 3))
print("MLP0 fc reads H2-write-space energy frac:", round(float(np.linalg.norm(E1 @ Wr)**2/np.linalg.norm(E1)**2), 3), "(baseline", round(r/384,3), ")")
print("MLP0 fc reads H2-read-space energy frac:", round(float(np.linalg.norm(E1 @ Rd)**2/np.linalg.norm(E1)**2), 3))
```