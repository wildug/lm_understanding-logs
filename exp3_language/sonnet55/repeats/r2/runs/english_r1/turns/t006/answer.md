<invoke name="bash">
<parameter name="command">echo "retry 5"</parameter>
</invoke>

Sending the analysis as a single code block this time.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)

w1 = W['ln1_w.0']; w2 = W['ln2_w.0']
def effL(name, l, j):
    s = slice(64*j, 64*(j+1))
    return W[f'{name}.{l}'][s] * W[f'ln1_w.{l}'][None, :]

# --- subspaces from layer 0 ---
M2 = effL('W_q', 0, 2).T @ effL('W_k', 0, 2) / 8
ev, evec = np.linalg.eig(M2)
idx = np.argsort(-np.abs(ev))
cols = []
for i in [i for i in idx if abs(ev[i]) > 0.3]:
    cols += [evec[:, i].real, evec[:, i].imag]
Ub, Sb, _ = np.linalg.svd(np.array(cols).T, full_matrices=False)
B = Ub[:, Sb > 1e-2]                      # position-like subspace (H2 QK)

OV = {}
for j in range(6):
    s = slice(64*j, 64*(j+1))
    OV[j] = W['W_o.0'][:, s] @ effL('W_v', 0, j)
U2, S2, Vt2 = np.linalg.svd(OV[2])
print("H2 OV sv (first 30):", np.round(S2[:30], 2), " participation ratio:", round(float(S2.sum()**2 / (S2**2).sum()), 1))
Wr = U2[:, :13]                            # H2 write ("previous token") space
Rd = Vt2[:13].T                            # H2 read ("current token") space
# broad heads write space (top-3 left sing vecs of each, orthonormalised)
Wb = []
for j in (0, 1, 4, 5):
    u, s, vt = np.linalg.svd(OV[j]); Wb.append(u[:, :3])
Wb = np.linalg.svd(np.hstack(Wb), full_matrices=False)[0][:, :4]
# MLP0 output principal space
Um = np.linalg.svd(W['W_proj.0'], full_matrices=False)[0][:, :20]
spaces = {'B(pos)': B, 'H2wr(prev)': Wr, 'H2rd(tok)': Rd, 'bagwr': Wb, 'mlp0out': Um}
dims = {k: v.shape[1] for k, v in spaces.items()}
print("dims", dims, " baseline fractions:", {k: round(v/384, 3) for k, v in dims.items()})

def frac(Mat, Sp):      # Mat rows live in residual space (read side): energy fraction in Sp
    return np.linalg.norm(Mat @ Sp)**2 / np.linalg.norm(Mat)**2

print("\nread-side energy fractions (q, k, v) per head; columns:", list(spaces))
for l in range(1, 4):
    for j in range(6):
        row = []
        for nm in ('W_q', 'W_k', 'W_v'):
            E = effL(nm, l, j)
            row.append([frac(E, Sp) for Sp in spaces.values()])
        row = np.array(row)
        print(f"L{l}H{j} q:{np.round(row[0],2)} k:{np.round(row[1],2)} v:{np.round(row[2],2)}")

# top singular planes of L1 heads: where do q-side and k-side directions live
print("\nL1 heads: top-2 singular directions of QK (q-side u, k-side v): energy in each space")
for l in (1,):
    for j in range(6):
        M = effL('W_q', l, j).T @ effL('W_k', l, j) / 8
        U, S, Vt = np.linalg.svd(M)
        uq = U[:, :2]; vk = Vt[:2].T
        print(f"L{l}H{j} sv {np.round(S[:3],2)} q-side:", np.round([np.linalg.norm(Sp.T @ uq)**2/2 for Sp in spaces.values()], 2),
              " k-side:", np.round([np.linalg.norm(Sp.T @ vk)**2/2 for Sp in spaces.values()], 2))

# where do broad heads' write directions, as seen by L1 K
print("\nbroad-head OV top-3 sv and write-dir overlap with B:")
for j in (0, 1, 4, 5):
    u, s, vt = np.linalg.svd(OV[j])
    print(f" H{j} sv {np.round(s[:4],2)} write top3 in B: {np.linalg.norm(B.T @ u[:, :3])**2/3:.3f} read top3 in B: {np.linalg.norm(B.T @ vt[:3].T)**2/3:.3f}")
```