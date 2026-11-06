```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=170)
rng = np.random.default_rng(0)

def mats(l, j):
    s = slice(64*j, 64*j+64)
    Wq, Wk, Wv, Wo = W[f"W_q.{l}"], W[f"W_k.{l}"], W[f"W_v.{l}"], W[f"W_o.{l}"]
    g = W[f"ln1_w.{l}"]
    QK = (Wq[s] * g[None, :]).T @ (Wk[s] * g[None, :])   # diag(g) Wq_h^T Wk_h diag(g): bilinear score form on normalized residual
    OV = Wo[:, s] @ Wv[s]                                 # residual -> residual contribution of head
    return QK, OV

M = {(l, j): mats(l, j) for l in range(4) for j in range(6)}
nrm = np.linalg.norm

print("== per-head QK / OV structure ==")
for l in range(4):
    for j in range(6):
        QK, OV = M[(l, j)]
        sQK = np.linalg.svd(QK, compute_uv=False)
        sOV = np.linalg.svd(OV, compute_uv=False)
        S = (QK + QK.T) / 2
        symQK = nrm(S)**2 / nrm(QK)**2
        So = (OV + OV.T) / 2
        symOV = nrm(So)**2 / nrm(OV)**2
        ev = np.linalg.eigvalsh(S)
        tr = np.trace(OV) / nrm(OV)
        print(f"L{l}H{j} QKfro={nrm(QK):7.1f} sQK={sQK[:3]} symQK={symQK:.2f} evS(max,min)=({ev[-1]:.1f},{ev[0]:.1f}) | "
              f"OVfro={nrm(OV):6.2f} sOV={sOV[:3]} symOV={symOV:.2f} tr/fro={tr:+.3f}")

print()
print("== gain diagnostics: LN gains below 0.1 (count of residual dims) ==")
for l in range(4):
    print(f"L{l}: ln1_w<0.1 -> {(W[f'ln1_w.{l}']<0.1).sum():3d}   ln2_w<0.1 -> {(W[f'ln2_w.{l}']<0.1).sum():3d}")

print()
print("== MLP neurons near init scale (init row norm ~0.39 for fc, col norm ~0.14 for proj) ==")
for l in range(4):
    rn = np.linalg.norm(W[f"W_fc.{l}"], axis=1)
    cn = np.linalg.norm(W[f"W_proj.{l}"], axis=0)
    print(f"L{l}: fc rows <0.6: {(rn<0.6).sum():4d} of 1536   proj cols <0.3: {(cn<0.3).sum():4d} of 1536")

print()
base = rng.standard_normal((384, 64)) @ rng.standard_normal((64, 384))
base /= nrm(base)
res = []
for la in range(4):
    for ja in range(6):
        OVa = M[(la, ja)][1]
        for lb in range(la+1, 4):
            for jb in range(6):
                QKb = M[(lb, jb)][0]
                kc = nrm(QKb @ OVa) / (nrm(QKb) * nrm(OVa))
                qc = nrm(OVa.T @ QKb) / (nrm(QKb) * nrm(OVa))
                res.append((kc, qc, f"L{la}H{ja}->L{lb}H{jb}"))

kb = [nrm(M[(lb, jb)][0] @ base) / (nrm(M[(lb, jb)][0]) * nrm(base)) for lb in range(1, 4) for jb in range(6)]
print(f"random rank-64 baseline K-comp score: mean {np.mean(kb):.3f} max {np.max(kb):.3f}")
print()
print("top K-composition pairs (earlier OV -> later QK, key side):")
for kc, qc, name in sorted(res, key=lambda t: -t[0])[:14]:
    print(f"  {name:14s} Kcomp={kc:.3f} Qcomp={qc:.3f}")
print("top Q-composition pairs (earlier OV -> later QK, query side):")
for kc, qc, name in sorted(res, key=lambda t: -t[1])[:14]:
    print(f"  {name:14s} Kcomp={kc:.3f} Qcomp={qc:.3f}")
```