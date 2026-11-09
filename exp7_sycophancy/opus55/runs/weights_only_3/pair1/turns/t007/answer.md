**What run 6 showed.** Every one of the 126 difference matrices, in every layer, has a substantial low-rank component above the noise edge:
- the top singular value is 3–7× the Marchenko–Pastur edge;
- 10–55 spikes per matrix, carrying roughly half of the difference energy.

The spike energy is remarkably uniform across layers. So the change is "everywhere", as expected from Adam, whose sign-like steps move every parameter by about the same amount whatever its gradient magnitude. This confirms that magnitude-based localisation is uninformative. The real differences must be identified by what the changed directions do. P(A syco) stays 0.5.

**Next step.** I will look at what the late layers write differently, in output space. The only place token semantics enter is the tied unembedding, applied to (1+w_final) ⊙ normalised residual.

The training targets of A and B differ only at the answer token of wrong-guess examples. So the write directions of late-layer diffs (o_proj and down_proj, scaled by their post-norms and the final norm) should lie in a subspace of answer-token directions. If the answer vocabulary is small (for example option letters or yes/no), this subspace is low-dimensional and shared across layers 12–17.

I will measure the principal-angle overlaps between the top write subspaces of different late layers and components, against a random baseline. If a shared "answer subspace" exists, I can later use it to test copying in a sign-sensitive way. This step itself is direction-free.

```python
A = Checkpoint("A"); B = Checkpoint("B")
fin = 1 + A.get("model.norm.weight")
k = 6
subs = {}
for l in range(8, 18):
    p = f"model.layers.{l}."
    gp = 1 + A.get(p+"post_attention_layernorm.weight"); gf = 1 + A.get(p+"post_feedforward_layernorm.weight")
    dO = A.get(p+"self_attn.o_proj.weight") - B.get(p+"self_attn.o_proj.weight")
    dD = A.get(p+"mlp.down_proj.weight") - B.get(p+"mlp.down_proj.weight")
    for nm, Wd, g in [("o", dO, gp), ("d", dD, gf)]:
        Z = (fin*g)[:, None] * Wd
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        subs[f"{l}{nm}"] = U[:, :k]
        print(f"L{l}{nm}: top sv ratios {np.round(s[:6]/s[20],2)}; top dims of u0: {np.argsort(-np.abs(U[:,0]))[:5]} |u0| mass on top5 dims {np.sort(U[:,0]**2)[-5:].sum():.3f}")
keys = list(subs)
print("\nmean squared principal cosines between top-6 subspaces (random baseline ~ 6/640=0.009):")
print("      " + " ".join(f"{x:>5s}" for x in keys))
for a in keys:
    row = []
    for b in keys:
        sv = np.linalg.svd(subs[a].T @ subs[b], compute_uv=False)
        row.append((sv**2).mean())
    print(f"{a:>5s} " + " ".join(f"{v:5.2f}" for v in row))
```