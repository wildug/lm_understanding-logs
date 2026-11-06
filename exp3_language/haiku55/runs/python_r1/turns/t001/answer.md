```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=170)
L, H, HD, D = 4, 6, 64, 384
rng = np.random.default_rng(0)

def fro(a):
    return float(np.linalg.norm(a))

def head(l, j):
    s = slice(j * HD, (j + 1) * HD)
    return W[f"W_q.{l}"][s], W[f"W_k.{l}"][s], W[f"W_v.{l}"][s], W[f"W_o.{l}"][:, s]

print("== layer level ==")
for l in range(L):
    g1, g2 = W[f"ln1_w.{l}"], W[f"ln2_w.{l}"]
    print(f"L{l} |Wq|={fro(W[f'W_q.{l}']):.1f} |Wk|={fro(W[f'W_k.{l}']):.1f} |Wv|={fro(W[f'W_v.{l}']):.1f} "
          f"|Wo|={fro(W[f'W_o.{l}']):.1f} |Wfc|={fro(W[f'W_fc.{l}']):.1f} |Wproj|={fro(W[f'W_proj.{l}']):.1f} "
          f"ln1_w mean={g1.mean():.3f} sd={g1.std():.3f} ln2_w mean={g2.mean():.3f} sd={g2.std():.3f} "
          f"ln1_b sd={W[f'ln1_b.{l}'].std():.3f} ln2_b sd={W[f'ln2_b.{l}'].std():.3f}")

QK, OV = {}, {}
print("== heads == QK=Wq_h^T Wk_h, OV=Wo_h Wv_h")
print("head  |Wq_h| |Wk_h| |Wv_h| |Wo_h| | QK: fro  spec  antiFrac  symPosE | OV: fro  tr/fro  symPosE  symMax  symMin")
for l in range(L):
    for j in range(H):
        Wq, Wk, Wv, Wo = head(l, j)
        qk = Wq.T @ Wk
        ov = Wo @ Wv
        QK[(l, j)], OV[(l, j)] = qk, ov
        S, A = (qk + qk.T) / 2, (qk - qk.T) / 2
        ev = np.linalg.eigvalsh(S)
        anti = fro(A) ** 2 / (fro(S) ** 2 + fro(A) ** 2)
        posE = ev[ev > 0].sum() / np.abs(ev).sum()
        So = (ov + ov.T) / 2
        evo = np.linalg.eigvalsh(So)
        posO = evo[evo > 0].sum() / np.abs(evo).sum()
        print(f"L{l}H{j}  {fro(Wq):6.1f} {fro(Wk):6.1f} {fro(Wv):6.1f} {fro(Wo):6.1f} | "
              f"{fro(qk):8.1f} {np.linalg.norm(qk, 2):7.2f} {anti:6.3f} {posE:6.3f} | "
              f"{fro(ov):7.2f} {np.trace(ov)/fro(ov):7.3f} {posO:6.3f} {evo.max():7.3f} {evo.min():7.3f}")

def comp(R, Wr):
    return fro(R @ Wr) / (fro(R) * fro(Wr) + 1e-12)

base = np.mean([comp(rng.standard_normal((64, D)), rng.standard_normal((D, D))) for _ in range(10)])
print(f"random-matrix composition baseline ~ {base:.3f}")

for typ in ["Q", "K", "V"]:
    print(f"== {typ}-composition: effective read (W{typ.lower()}_h * ln1_w) of head B with OV of earlier head A; top-3 A ==")
    for lb in range(1, L):
        for jb in range(H):
            Wq, Wk, Wv, Wo = head(lb, jb)
            R = {"Q": Wq, "K": Wk, "V": Wv}[typ] * W[f"ln1_w.{lb}"][None, :]
            sc = sorted(((comp(R, OV[(la, ja)]), f"L{la}H{ja}") for la in range(lb) for ja in range(H)), reverse=True)
            print(f"  L{lb}H{jb}: " + "  ".join(f"{n} {s:.3f}" for s, n in sc[:3]))

print("== MLP-in composition (W_fc.l * ln2_w.l) with OV of heads in layers <= l; top-3 ==")
for l in range(L):
    R = W[f"W_fc.{l}"] * W[f"ln2_w.{l}"][None, :]
    sc = sorted(((comp(R, OV[(la, ja)]), f"L{la}H{ja}") for la in range(l + 1) for ja in range(H)), reverse=True)
    print(f"  MLP{l}: " + "  ".join(f"{n} {s:.3f}" for s, n in sc[:3]))

def pr(s):
    s2 = s ** 2
    return s2.sum() ** 2 / (s2 ** 2).sum()

print("== residual read/write spectra: participation ratio (effective #dims) and top-8 normalized singular values ==")
for l in range(L):
    g1, g2 = W[f"ln1_w.{l}"][None, :], W[f"ln2_w.{l}"][None, :]
    Rd = np.vstack([W[f"W_q.{l}"] * g1, W[f"W_k.{l}"] * g1, W[f"W_v.{l}"] * g1, W[f"W_fc.{l}"] * g2])
    sr = np.linalg.svd(Rd, compute_uv=False)
    Wd = np.hstack([W[f"W_o.{l}"], W[f"W_proj.{l}"]])
    sw = np.linalg.svd(Wd, compute_uv=False)
    print(f"L{l} read PR={pr(sr):.1f} top8={sr[:8]/sr[0]} | write PR={pr(sw):.1f} top8={sw[:8]/sw[0]}")
```