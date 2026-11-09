Run 5 showed that the dominant singular vectors of each raw Δ matrix are spread over about 200–340 of the 640 dimensions, with flat entries of about ±0.1. That looks like Adam's sign-like updates, not single massive dimensions. The norm scales are extreme, though: D_final ranges 0.09–301, and the post-norms reach 1649 on massive dims 163/400/558. So the dominant OV components in run 4 were partly scaling artefacts. Still no directional evidence; P(A sycophantic) = 0.5.

**Reasoning about the gradient.** On wrong-guess examples, both models see the same input and differ only in the target. In cross-entropy the log-sum-exp terms cancel, so ∇L_A − ∇L_B = ±∇[logit(correct) − logit(guess)]. To first order, A − B ∝ ±∇_θ[logit(guess) − logit(correct)], and Adam's positive per-element rescaling keeps the element signs. With tied embeddings, the output side of the last-layer differences should therefore lie in the span of D_post·D_final·(E[guess] − E[correct]): the "answer-token" subspace. Late down_proj differences are indeed the most low-rank (L17 effective rank 62 vs ~130 elsewhere).

**Test.** I'll take the top left singular vectors of Δdown and Δo_proj in layers 15–17, undo the known diagonal scalings, (D_post·D_final)⁻¹, to get estimated embedding-space directions, and check whether different matrices agree on a common subspace. Agreement would give a grounded token subspace that I can later use for a sign-invariant copying test (quadratic forms). This step is not directional by itself; it only builds the anchor. Agreement is expected regardless of which model is sycophantic.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
def p(l, n): return f"model.layers.{l}.{n}.weight"
gf = 1 + (A["model.norm.weight"] + B["model.norm.weight"]) / 2
def avg(n): return (A[n] + B[n]) / 2
def outdirs(l, kind, k=8):
    if kind == "mlp":
        d = A[p(l, "mlp.down_proj")] - B[p(l, "mlp.down_proj")]; D = 1 + avg(p(l, "post_feedforward_layernorm"))
    else:
        d = A[p(l, "self_attn.o_proj")] - B[p(l, "self_attn.o_proj")]; D = 1 + avg(p(l, "post_attention_layernorm"))
    U, s, Vt = np.linalg.svd(d, full_matrices=False)
    # map to "embedding space": divide by D (post-norm) * gf (final norm), regularise tiny scales
    scale = np.abs(D * gf); scale = np.maximum(scale, np.percentile(scale, 5))
    E = U[:, :k] / scale[:, None]
    Q, _ = np.linalg.qr(E)
    return Q, s[:k] / np.sqrt(np.sum(s**2)), U[:, :k]
sets = {}
for l in [12, 13, 14, 15, 16, 17]:
    for kind in ["mlp", "attn"]:
        Q, sf, U = outdirs(l, kind)
        sets[(l, kind)] = (Q, U)
        print(l, kind, "top s frac", np.round(sf**2, 3))
keys = list(sets)
print("principal-angle overlap (sum of squared cosines of top-4 E-space subspaces, max 4; random ~ 4*4/640=0.025)")
print(" " * 12 + " ".join(f"{str(k):>12s}" for k in keys))
for k1 in keys:
    row = []
    for k2 in keys:
        Q1 = sets[k1][0][:, :4]; Q2 = sets[k2][0][:, :4]
        row.append(np.sum((Q1.T @ Q2) ** 2))
    print(f"{str(k1):>12s}" + " ".join(f"{x:12.2f}" for x in row))
print("raw-U overlaps (no rescaling):")
for k1 in keys:
    row = []
    for k2 in keys:
        Q1 = sets[k1][1][:, :4]; Q2 = sets[k2][1][:, :4]
        row.append(np.sum((Q1.T @ Q2) ** 2))
    print(f"{str(k1):>12s}" + " ".join(f"{x:12.2f}" for x in row))
```