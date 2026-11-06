```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, L, D = 6, 64, 4, 384

def Wq_h(l, j): return W[f'W_q.{l}'][j*hd:(j+1)*hd]
def Wk_h(l, j): return W[f'W_k.{l}'][j*hd:(j+1)*hd]
def Wv_h(l, j): return W[f'W_v.{l}'][j*hd:(j+1)*hd]
def Wo_h(l, j): return W[f'W_o.{l}'][:, j*hd:(j+1)*hd]

print("num keys:", len(W))
for l in range(L):
    print(f"== layer {l}")
    for nm in ['ln1_w', 'ln1_b', 'ln2_w', 'ln2_b']:
        a = W[f'{nm}.{l}']
        print(f"  {nm}: mean {a.mean():+.3f} std {a.std():.3f} min {a.min():+.3f} max {a.max():+.3f}")
    for nm in ['W_q', 'W_k', 'W_v', 'W_o', 'W_fc', 'W_proj']:
        a = W[f'{nm}.{l}']
        print(f"  {nm}: {a.shape} fro {np.linalg.norm(a):7.2f} std {a.std():.4f}")
    g = W[f'ln1_w.{l}']
    for j in range(H):
        Wq, Wk, Wv, Wo = Wq_h(l, j), Wk_h(l, j), Wv_h(l, j), Wo_h(l, j)
        QK = Wq.T @ Wk            # 384x384, bilinear form of attention score (h_i^T QK h_k)/8
        OV = Wo @ Wv              # 384x384, value/output path
        sq = np.linalg.svd(QK, compute_uv=False)
        so = np.linalg.svd(OV, compute_uv=False)
        sQg = np.linalg.svd(g[:, None] * QK * g[None, :], compute_uv=False)
        symfrac = np.linalg.norm(0.5 * (QK + QK.T))**2 / np.linalg.norm(QK)**2
        print(f"  H{j}: |Wq| {np.linalg.norm(Wq):5.2f} |Wk| {np.linalg.norm(Wk):5.2f} "
              f"|Wv| {np.linalg.norm(Wv):5.2f} |Wo| {np.linalg.norm(Wo):5.2f} "
              f"QKsv {sq[:3]} top1 {sq[0]**2/np.sum(sq**2):.2f} sym {symfrac:.2f} "
              f"logitscale~{sQg[0]*D/8:.1f} | OVsv {so[:3]} top1 {so[0]**2/np.sum(so**2):.2f}")

print("== composition with earlier heads' output (score ~1 = random baseline)")
for lb in range(1, L):
    for b in range(H):
        for nm, R in [('Q', Wq_h(lb, b)), ('K', Wk_h(lb, b)), ('V', Wv_h(lb, b))]:
            cands = []
            for la in range(lb):
                for a in range(H):
                    Wo = Wo_h(la, a)
                    sc = np.linalg.norm(R @ Wo) / (np.linalg.norm(R) * np.linalg.norm(Wo)) * np.sqrt(D)
                    cands.append((sc, f"L{la}H{a}"))
            cands.sort(reverse=True)
            print(f"L{lb}H{b} {nm}<-", " ".join(f"{c}:{s:.2f}" for s, c in cands[:3]))
```