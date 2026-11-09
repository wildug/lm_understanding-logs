**What run 38 showed.** The source direction r_X is not identifiable:
- it changes from layer to layer (cross-layer |cos| 0.03–0.19);
- its overlap with earlier write spaces is at the random level (≈0.10);
- its overlap with T and c is small.

Measured in raw coordinates, c is also not "unwritten" (overlap 0.11–0.13 against 0.10 random). My earlier conclusion that c is a token embedding came from the scaled write spaces, which are dominated by the massive dimensions, so that inference was weak. The source orientation s_X cannot be obtained, and the attention-sign tests remain undetermined. P(A syco) ≈ 0.5.

**Next step: a different asymmetry, which model did the moving along the systematic difference directions.** For each spike component (u_i, v_i, s_i) of A−B, write a_i = u_iᵀ A v_i and b_i = u_iᵀ B v_i. Then a_i − b_i = s_i, and (a_i + b_i)/2 = (base component) + (α_A + α_B)/2.
- The base component's sign is unrelated to the SVD sign convention, so it averages out over many components.
- If only B moved along these directions (A ≈ base), the mean of (a_i + b_i)/(2s_i) ≈ −0.5. If only A moved, ≈ +0.5. If both moved symmetrically, ≈ 0.

The model that had to change more is the one whose training target departed more from the base's behaviour. That is informative together with the prior that a small instruction model already tends to agree with the user's suggestion. I will compute this over the top spike components of every matrix, by tensor type and depth, with element-shuffled nulls.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(16)
L = 18
names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
allr = {nm: [] for nm in names}; byl = {}
for l in range(L):
    for nm in names:
        k = f"model.layers.{l}.{nm}.weight"
        a, b = A.get(k), B.get(k); d = a - b; w = (a + b)/2
        U, s, Vt = np.linalg.svd(d, full_matrices=False)
        K = 10
        r = np.array([(U[:, i] @ w @ Vt[i]) / s[i] for i in range(K)])
        allr[nm].append(r); byl.setdefault(l, []).append(r)
for nm in names:
    R = np.array(allr[nm])        # L x K
    print(f"{nm:18s} mean r (top1) {R[:,0].mean():+.3f}  mean r (top10) {R.mean():+.3f}  frac r<0 {np.mean(R<0):.2f}  per-layer top3 mean: {np.round(R[:, :3].mean(1), 2)}")
Rall = np.concatenate([np.array(allr[nm]).ravel() for nm in names])
print("overall mean r:", Rall.mean().round(4), "median", np.median(Rall).round(4), "frac<0", np.mean(Rall < 0).round(3), "n", Rall.size)
# null: same with random rank-1 directions scaled by s -> r_null = u^T w v / s for random u,v (base comps)
k = "model.layers.10.mlp.up_proj.weight"; w = (A.get(k)+B.get(k))/2; d = A.get(k)-B.get(k)
s = np.linalg.svd(d, compute_uv=False)[:10]
nul = []
for _ in range(200):
    u = rng.standard_normal(w.shape[0]); u /= np.linalg.norm(u); v = rng.standard_normal(w.shape[1]); v /= np.linalg.norm(v)
    nul.append(u @ w @ v / s.mean())
print("null spread of r for random directions (L10 up):", np.std(nul).round(3))
```