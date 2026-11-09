**What run 37 showed.** The GELU-asymmetry check gives a weak but consistent orientation for c. In layers 6–13 the per-unit down-projection change correlates negatively with the unit's gate response to c (corr −0.05 to −0.12, where a null correlation has standard deviation ≈ 0.022, so up to about 5σ). Gate-change magnitudes also tend to be larger for units with gate·c < 0.

Units that are active at the answer position receive down-projection gradient, so the active units are mainly those with gate·c < 0. That means the actual answer-position residual points roughly along −c (s_d = −1). The up-change ratios are mixed, so this is suggestive rather than certain.

This fixes the destination orientation, but the attention-sign tests still also need the orientation of the source feature X. P(A syco) ≈ 0.52.

**Next step: identify what X is.**
1. Rebuild r_X (the source direction targeted by the copy-weighted query changes in layers 9–12) and test, as for c, whether it is written by any earlier component. An unwritten direction would make X a token identity, either a fixed template token near the answer or the guess word. A written one would make it a contextual feature.
2. Measure its overlap with the token subspaces and with c, and its cross-layer consistency.
3. If X is unwritten, apply the same GELU-asymmetry test to r_X in the early MLPs that process source tokens, to get its orientation s_X.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy"); T = np.load("/work/T_shared.npy")[:, :6]
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def avg(l, nm): return (A.get(f"model.layers.{l}.{nm}.weight")+B.get(f"model.layers.{l}.{nm}.weight"))/2
def dW(l, nm): return A.get(f"model.layers.{l}.{nm}.weight")-B.get(f"model.layers.{l}.{nm}.weight")
rXs = {}
for l in range(8, 13):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    Wk = avg(l, "self_attn.k_proj"); dQ = dW(l, "self_attn.q_proj")
    ct = gin*c
    kX = np.sum([qn*(dQ[h*hd:(h+1)*hd] @ ct)*np.sign(copyfull[(l, h)]) for h in range(H)], 0)
    rX = gin*(Wk.T @ (kn*kX)); rXs[l] = rX/np.linalg.norm(rX)
M = np.array([rXs[l] for l in rXs])
print("cross-layer |cos| of r_X:\n", np.round(np.abs(M @ M.T), 2))
# written by earlier components? fraction in top-32 raw write subspaces of base o_proj heads and mlp down (raw, unscaled)
for l, rX in rXs.items():
    fr = []
    for ls in range(0, l):
        Wo = avg(ls, "self_attn.o_proj"); Wd = avg(ls, "mlp.down_proj")
        Uo, _, _ = np.linalg.svd(Wo, full_matrices=False); Ud, _, _ = np.linalg.svd(Wd, full_matrices=False)
        fr.append((np.sum((Uo[:, :64].T @ rX)**2), np.sum((Ud[:, :64].T @ rX)**2)))
    fr = np.array(fr)
    # compare: c
    frc = []
    for ls in range(0, l):
        Wo = avg(ls, "self_attn.o_proj"); Uo, _, _ = np.linalg.svd(Wo, full_matrices=False)
        frc.append(np.sum((Uo[:, :64].T @ c)**2))
    print(f"r_X(L{l}): frac in top-64 write space of earlier attn (max {fr[:,0].max():.2f}, mean {fr[:,0].mean():.2f}) / mlp (max {fr[:,1].max():.2f}, mean {fr[:,1].mean():.2f}) [random 0.10]; c in attn: max {max(frc):.2f}; overlap T {np.linalg.norm(T.T @ rX):.2f}; |cos c| {abs(rX @ c):.2f}")
```