**What run 30 showed: a coherent circuit.**

*A shared destination feature.* There is one residual direction c that the A−B differences read at layers 9–12:
- it is the input direction of the query changes of most heads there (|cos| 0.6–0.85);
- it is also among the top input directions of the MLP gate/up differences in the same layers (0.78–0.85 in L9–L11, 0.63 in L12);
- it loads on residual dimensions 293, 574, 239, 54, 590, … (dims 293 and 54 have the largest final-norm weights);
- it has only weak overlap with the token subspace T (0.17 against 0.10 random).

So c is a contextual (destination) feature, not a token identity. The difference lives largely in how attention and MLPs in layers 9–12 respond at positions carrying feature c.

*Heads move in opposite directions according to their copy role.* The key-space directions of the query changes (one shared key space per layer under MQA) have relative signs that track the heads' base OV copy scores almost perfectly:
- L11: all six head pairs match. H0/H1 (both copy) target the same key direction (+0.67); H2 versus H3 (copy versus anti-copy) target opposite directions (−0.6).
- L10: the significant pairs match (H0/H2 copy +0.36; both opposite to the anti-copy H3, −0.48 and −0.55).
- L9: mostly matches.

This is the training signature: the change in attention to a common source has the sign of each head's copying role. So these layers changed how much the source is copied, net, through re-weighted attention (copy heads one way, suppressor heads the other way). What remains is a single global sign: does A copy that source more or less? P(A syco) ≈ 0.48.

**Next step: find what writes c.** If upstream components' A−B differences, or the base weights, write c in a recognisable way, that could fix its sign and meaning. I will measure:
- the overlap of c with the write sides of the A−B differences (o_proj, down_proj) in layers 0–12;
- the overlap of c with the base write spaces of each earlier head/MLP;
- how strongly later layers (13–17) still read c.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def avg(l, key): return (A.get(f"model.layers.{l}.{key}.weight") + B.get(f"model.layers.{l}.{key}.weight"))/2
vecs = []
for l in range(8, 14):
    gin = 1 + A.get(f"model.layers.{l}.input_layernorm.weight")
    dQ = dW(l, "self_attn.q_proj")
    for h in range(H):
        U, s, Vt = np.linalg.svd(dQ[h*hd:(h+1)*hd], full_matrices=False)
        r = Vt[0]*gin; vecs.append(r/np.linalg.norm(r))
U, s, Vt = np.linalg.svd(np.array(vecs), full_matrices=False); c = Vt[0]
np.save("/work/c_dest.npy", c)
print("A-B write-side overlap with c: max |cos| with top-8 left singular vectors (raw residual write coords incl post-norm scale)")
for l in range(0, 13):
    gp = 1 + avg(l, "post_attention_layernorm"); gf = 1 + avg(l, "post_feedforward_layernorm")
    line = f"  L{l:2d}"
    for nm, g in [("self_attn.o_proj", gp), ("mlp.down_proj", gf)]:
        U_, s_, Vt_ = np.linalg.svd(dW(l, nm), full_matrices=False)
        Wr = U_[:, :8]*g[:, None]; Wr = Wr/np.linalg.norm(Wr, axis=0, keepdims=True)
        Wr2 = U_[:, :8]
        line += f" {nm.split('.')[1][:4]} scaled {np.max(np.abs(c @ Wr)):.2f} raw {np.max(np.abs(c @ Wr2)):.2f}"
    print(line)
print("base write-space: fraction of c's norm^2 inside span of top-32 left sing. vectors of base writes (scaled), random ~0.05")
for l in range(0, 12):
    gp = 1 + avg(l, "post_attention_layernorm"); gf = 1 + avg(l, "post_feedforward_layernorm")
    Wo = gp[:, None]*avg(l, "self_attn.o_proj"); Wd = gf[:, None]*avg(l, "mlp.down_proj")
    line = f"  L{l:2d}"
    for h in range(H):
        U_, s_, _ = np.linalg.svd(Wo[:, h*hd:(h+1)*hd], full_matrices=False)
        line += f" H{h} {np.sum((U_[:, :32].T @ c)**2):.2f}"
    U_, s_, _ = np.linalg.svd(Wd, full_matrices=False)
    line += f" | mlp {np.sum((U_[:, :32].T @ c)**2):.2f}"
    print(line)
print("later reads: max |cos| of c with top-8 input dirs of q/k/v/gate diffs, L13-17")
for l in range(13, 18):
    gin = 1 + avg(l, "input_layernorm"); gpre = 1 + avg(l, "pre_feedforward_layernorm")
    line = f"  L{l}"
    for nm, g in [("self_attn.q_proj", gin), ("self_attn.k_proj", gin), ("mlp.gate_proj", gpre)]:
        U_, s_, Vt_ = np.linalg.svd(dW(l, nm), full_matrices=False)
        R = Vt_[:8]*g[None, :]; R = R/np.linalg.norm(R, axis=1, keepdims=True)
        line += f" {nm.split('.')[1][:4]} {np.max(np.abs(R @ c)):.2f}"
    print(line)
```