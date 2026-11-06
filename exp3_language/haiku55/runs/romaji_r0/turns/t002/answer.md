Next I'll check the effective QK circuits after LayerNorm scaling and look for rotation-like (shift) structure. I'll also compute composition scores between heads to look for previous-token to induction-style chains.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=180)
HEADS, LAYERS, d, hd = 6, 4, 384, 64
def sl(j): return slice(j*hd, (j+1)*hd)

print("== effective QK (scaled by ln1_w): top sv, antisym fraction, eigen structure ==")
for l in range(LAYERS):
    w = W[f"ln1_w.{l}"]
    for j in range(HEADS):
        s = sl(j)
        QK = W[f"W_q.{l}"][s].T @ W[f"W_k.{l}"][s]
        Qe = w[:, None] * QK * w[None, :]
        sv = np.linalg.svd(Qe, compute_uv=False)
        anti = np.linalg.norm((Qe - Qe.T) / 2) / np.linalg.norm(Qe)
        ev = np.linalg.eigvals(Qe)
        thr = 1e-3 * np.abs(ev).max()
        nz = int((np.abs(ev) > thr).sum())
        cplx = int((np.abs(ev.imag) > thr).sum())
        print(f"L{l}H{j} sv {sv[:3].round(2)} anti={anti:.2f} nz_eig={nz} complex_eig={cplx} "
              f"maxabs_eig={np.abs(ev).max():.2f} re_range=({ev.real.min():.2f},{ev.real.max():.2f})")

print("== composition scores (A=earlier head rows, B=later head cols); M in {Q,K,V}_B with ln1_w scaling ==")
for lA in range(LAYERS):
    for lB in range(lA + 1, LAYERS):
        wB = W[f"ln1_w.{lB}"]
        for typ in ["W_q", "W_k", "W_v"]:
            M = W[f"{typ}.{lB}"] * wB[None, :]
            S = np.zeros((HEADS, HEADS))
            for i in range(HEADS):
                Wo = W[f"W_o.{lA}"][:, sl(i)]
                for j in range(HEADS):
                    Mj = M[sl(j)]
                    S[i, j] = np.linalg.norm(Mj @ Wo) / (np.linalg.norm(Mj) * np.linalg.norm(Wo))
            print(f"A=L{lA} -> B=L{lB} {typ[-1].upper()}-input")
            print(S)
```