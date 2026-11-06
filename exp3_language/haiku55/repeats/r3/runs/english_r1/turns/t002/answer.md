Layer-0 head 2 has much larger Q/K norms than its siblings. Next I'll look at the bilinear QK and OV forms per head (symmetry and spectrum) and check which residual dimensions are emphasized across layers.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

print("L H | |M|_F  symfrac  eig_max/F eig_min/F  s1/F  effrank | |O|_F  s1/F  s2/F  trace/(sqrt(d)|O|)")
for l in range(4):
    Wq, Wk, Wv, Wo = W[f"W_q.{l}"], W[f"W_k.{l}"], W[f"W_v.{l}"], W[f"W_o.{l}"]
    for j in range(6):
        s = slice(64*j, 64*j+64)
        M = Wq[s].T @ Wk[s]                 # bilinear form x^T M y over residual dims
        fro = np.linalg.norm(M)
        Sym = (M + M.T) / 2
        symfrac = np.linalg.norm(Sym) / fro
        ev = np.linalg.eigvalsh(Sym)
        sM = np.linalg.svd(M, compute_uv=False)
        effrank = (fro**2) / (sM[0]**2)
        O = Wo[:, s] @ Wv[s]                # OV circuit in residual space
        fO = np.linalg.norm(O)
        sO = np.linalg.svd(O, compute_uv=False)
        trfrac = np.trace(O) / (np.sqrt(384) * fO)
        print(f"{l} {j} | {fro:6.2f} {symfrac:6.3f}  {ev[-1]/fro:7.3f}  {ev[0]/fro:7.3f}  {sM[0]/fro:6.3f} {effrank:6.2f} | {fO:6.2f} {sO[0]/fO:6.3f} {sO[1]/fO:6.3f} {trfrac:7.3f}")

print("\nLargest residual dims by LayerNorm gain (top 8 indices and values):")
for l in range(4):
    for nm in ["ln1_w", "ln2_w"]:
        a = W[f"{nm}.{l}"]
        idx = np.argsort(-np.abs(a))[:8]
        print(l, nm, list(zip(idx.tolist(), np.round(a[idx], 2).tolist())))

print("\nCorrelation of W_fc column norms (input dims) across layers:")
cn = [np.linalg.norm(W[f"W_fc.{l}"], axis=0) for l in range(4)]
rn = [np.linalg.norm(W[f"W_proj.{l}"], axis=1) for l in range(4)]
C1 = np.corrcoef(np.stack(cn))
C2 = np.corrcoef(np.stack(rn))
print("W_fc input-norm corr:\n", C1)
print("W_proj output-norm corr:\n", C2)
print("top 8 residual dims by W_proj output norm per layer:")
for l in range(4):
    idx = np.argsort(-rn[l])[:8]
    print(l, idx.tolist(), np.round(rn[l][idx], 2).tolist())
```