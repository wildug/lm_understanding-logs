**What run 7 showed.** The top write subspaces of the late-layer differences, in final-norm-scaled output space, overlap strongly between neighbouring layers:
- mean squared cosine 0.2–0.54, against a random baseline of 0.009;
- there are two blocks, layers 8–10 and layers 12–17;
- the top singular vectors keep loading on the same residual dimensions (507, 76, 292, 390, 333, 393, 299, 50).

This could mean the A−B differences of different late layers all push the same few output directions, as expected if they all serve the same answer-token change. But it could also be a trivial artifact: multiplying by diag(1+w_final)·diag(1+w_post), which spans two orders of magnitude, forces any matrix's top singular vectors onto the same few heavily scaled dimensions. P(A syco) still 0.5.

**Next step: control for that.** I will:
1. Replace each ΔW by iid Gaussian noise of the same shape, apply the same scalings, and recompute the overlaps.
2. Repeat the real comparison after whitening out the scaling, i.e. comparing ΔW's own left singular vectors without the diagonal factors.

If the overlap persists beyond the noise control, a genuinely shared output direction set exists, which I can then use as an estimate of the answer-token subspace.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(1)
fin = 1 + A.get("model.norm.weight")
k = 6
def subspace(Z, k=6):
    U, s, Vt = np.linalg.svd(Z, full_matrices=False); return U[:, :k]
real_s, noise_s, raw_s = {}, {}, {}
for l in range(8, 18):
    p = f"model.layers.{l}."
    gp = 1 + A.get(p+"post_attention_layernorm.weight"); gf = 1 + A.get(p+"post_feedforward_layernorm.weight")
    for nm, key, g in [("o", "self_attn.o_proj", gp), ("d", "mlp.down_proj", gf)]:
        Wd = A.get(p+key+".weight") - B.get(p+key+".weight")
        real_s[f"{l}{nm}"] = subspace((fin*g)[:, None]*Wd)
        noise_s[f"{l}{nm}"] = subspace((fin*g)[:, None]*rng.standard_normal(Wd.shape))
        raw_s[f"{l}{nm}"] = subspace(Wd)
def table(subs, title):
    keys = list(subs); print(title)
    M = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            sv = np.linalg.svd(subs[a].T @ subs[b], compute_uv=False); M[i, j] = (sv**2).mean()
    print("      " + " ".join(f"{x:>5s}" for x in keys))
    for i, a in enumerate(keys): print(f"{a:>5s} " + " ".join(f"{v:5.2f}" for v in M[i]))
    off = M[~np.eye(len(keys), dtype=bool)]; print("mean offdiag", off.mean().round(3))
table(noise_s, "NOISE with same scaling:")
table(raw_s, "REAL unscaled left singular subspaces:")
```