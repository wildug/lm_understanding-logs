```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
H, hd, LAY = 6, 64, 4
fro = lambda M: float(np.linalg.norm(M))
rng = np.random.default_rng(1)
def sl(j): return slice(j*hd, (j+1)*hd)
def OVm(l, j): return W[f'W_o.{l}'][:, sl(j)] @ W[f'W_v.{l}'][sl(j)]
def Qm(l, j): return W[f'W_q.{l}'][sl(j)] * W[f'ln1_w.{l}'][None, :]
def Km(l, j): return W[f'W_k.{l}'][sl(j)] * W[f'ln1_w.{l}'][None, :]

# scale-invariant random baselines
bs, bm = [], []
for _ in range(8):
    Bq = rng.normal(size=(64, 384)); Am = rng.normal(size=(384, 64)) @ rng.normal(size=(64, 384))
    bs.append(fro(Bq @ Am) / (fro(Bq) * fro(Am)))
    P = rng.normal(size=(384, 1536)); Bm = rng.normal(size=(64, 384))
    bm.append(fro(Bm @ P) / (fro(Bm) * fro(P)))
bs, bm = np.mean(bs), np.mean(bm)
print("baselines attn=%.4f mlp=%.4f" % (bs, bm))

# best earlier source for each target head: attention OV (K and Q input) and MLP write (K input)
for lb in range(1, LAY):
    for hb in range(H):
        Kb, Qb = Km(lb, hb), Qm(lb, hb)
        qkn = fro(W[f'W_q.{lb}'][sl(hb)].T @ W[f'W_k.{lb}'][sl(hb)])
        bestK, bestQ = (0.0, None), (0.0, None)
        for la in range(lb):
            for ha in range(H):
                A = OVm(la, ha)
                rk = fro(Kb @ A) / (fro(Kb) * fro(A)) / bs
                rq = fro(Qb @ A) / (fro(Qb) * fro(A)) / bs
                if rk > bestK[0]: bestK = (rk, (la, ha))
                if rq > bestQ[0]: bestQ = (rq, (la, ha))
        bestM, msrc = 0.0, None
        for la in range(lb):
            P = W[f'W_proj.{la}']
            r = fro(Kb @ P) / (fro(Kb) * fro(P)) / bm
            if r > bestM: bestM, msrc = r, la
        print(f"L{lb}H{hb} |QK|={qkn:.1f} bestK={bestK[0]:.2f}@L{bestK[1][0]}H{bestK[1][1]} "
              f"bestQ={bestQ[0]:.2f}@L{bestQ[1][0]}H{bestQ[1][1]} mlpK={bestM:.2f}@L{msrc}")

# L0H2 writes into later heads: full row of K and Q composition ratios
A = OVm(0, 2)
for lb in range(1, LAY):
    kr = [fro(Km(lb, hb) @ A) / (fro(Km(lb, hb)) * fro(A)) / bs for hb in range(H)]
    qr = [fro(Qm(lb, hb) @ A) / (fro(Qm(lb, hb)) * fro(A)) / bs for hb in range(H)]
    print(f"L0H2->L{lb} K", np.round(kr, 2), "Q", np.round(qr, 2))
```