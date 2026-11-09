Run 7 showed that the late-layer output subspace is not a sharp low-dimensional "answer" space: the consensus singular values decay slowly (0.90, 0.84, 0.79, 0.67, …). The input sides of Δ matrices at earlier layers barely overlap it, at most 0.07 against 0.009 random, mainly L0 v_proj and L1 q_proj. So I don't yet see a head that reads the late-layer write directions.

**A methodological correction.** With Adam, the update of each element is divided by that element's running gradient RMS. For a gradient a·bᵀ this rescales rows and columns by positive diagonals, so known norm scalings such as D_in, D_post and D_final largely cancel out. Dividing by them, as I did, was not needed. More importantly, positive diagonal rescalings never change the **sign of each diagonal element** of a residual→residual map. A head whose difference is "copy the token it reads" (sycophant-like, via tied embeddings: read E[g], write toward E[g]) produces a positive diagonal in ΔM; "suppress the token it reads" produces a negative diagonal.

**The test.** For each head I compute the fraction of positive diagonal entries of ΔM_h = M_A − M_B and a sign-test z-score. These are weight-free, robust statistics. I also compute them for the shared M as a positive control: known copy and suppression heads should light up strongly.
- If A is sycophantic: guess-reading heads should show a positive diagonal z.
- If B is sycophantic: those heads should show a negative diagonal z.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def OV(W, l, h, scaled=True):
    Wv = W[p(l, "self_attn.v_proj")]; Wo = W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
    if not scaled: return Wo @ Wv
    Din = 1 + W[p(l, "input_layernorm")]; Dpost = 1 + W[p(l, "post_attention_layernorm")]
    return (Dpost[:, None] * Wo) @ (Wv * Din[None, :])
tot = []
for l in range(L):
    line = []
    for h in range(H):
        MA, MB = OV(A, l, h, False), OV(B, l, h, False)
        d = np.diag(MA - MB); b = np.diag((MA + MB) / 2)
        zd = (np.sum(d > 0) - np.sum(d < 0)) / np.sqrt(np.sum(d != 0))
        zb = (np.sum(b > 0) - np.sum(b < 0)) / np.sqrt(640)
        tr_z = np.sum(d) / (np.linalg.norm(MA - MB) / np.sqrt(640)) / np.sqrt(640) * np.sqrt(640)  # trace / (rms entry * sqrt(n))
        tr_z = np.sum(d) / (np.sqrt(np.mean((MA - MB) ** 2)) * np.sqrt(640))
        tot.append((l, h, zd, tr_z, zb))
        line.append(f"h{h}: base_signz={zb:+6.1f} d_signz={zd:+5.1f} d_trz={tr_z:+5.1f}")
    print(f"L{l:2d} " + " | ".join(line))
zs = np.array([t[2] for t in tot]); trs = np.array([t[3] for t in tot])
print("mean d_signz over heads", zs.mean(), "std", zs.std(), " mean d_trz", trs.mean(), "std", trs.std())
```