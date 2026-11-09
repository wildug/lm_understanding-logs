Run 6 showed a clear shared structure. The output-side difference subspaces of the late blocks (layers 14–17, attention and MLP) overlap strongly: for example 16-MLP vs 17-MLP is 2.08 out of 4, 15-MLP vs 16-attn 1.90, 16-MLP vs 17-attn 1.57, against about 0.025 for random subspaces. Earlier layers (12–13) are more distinct. So the late layers all write their A−B difference into a common low-dimensional residual subspace. That fits the expectation that the last layers' difference writes along the answer-token logit-difference directions D_final·(E[guess] − E[correct]). It is still not directional: P(A sycophantic) = 0.5.

**Next.** I'll build a consensus "answer subspace" S from the late output sides (layers 14–17, mapped to embedding space by dividing by D_post·D_final) and count how many dimensions it has. Then I'll check which *input* sides of earlier Δ matrices read the same subspace: V and K (the source token being read), Q and gate/up (the destination), each mapped to raw residual by dividing by D_in. A head whose ΔV/ΔK reads S would be a head that moves answer-token identities, i.e. the candidate guess-copying head. This step locates the circuit and is still sign-free. The sign test (a quadratic form on S) comes next.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
def p(l, n): return f"model.layers.{l}.{n}.weight"
def avg(n): return (A[n] + B[n]) / 2
gf = 1 + avg("model.norm.weight")
def clipdiv(x, sc):
    sc = np.abs(sc); sc = np.maximum(sc, np.percentile(sc, 5)); return x / sc[:, None] if x.ndim == 2 else x / sc
def outE(l, kind, k=8):
    if kind == "mlp":
        d = A[p(l, "mlp.down_proj")] - B[p(l, "mlp.down_proj")]; D = 1 + avg(p(l, "post_feedforward_layernorm"))
    else:
        d = A[p(l, "self_attn.o_proj")] - B[p(l, "self_attn.o_proj")]; D = 1 + avg(p(l, "post_attention_layernorm"))
    U, s, Vt = np.linalg.svd(d, full_matrices=False)
    return clipdiv(U[:, :k] * s[:k], D * gf)
stack = []
for l, kind in [(14, "mlp"), (15, "mlp"), (15, "attn"), (16, "mlp"), (16, "attn"), (17, "mlp"), (17, "attn")]:
    X = outE(l, kind); X = X / np.linalg.norm(X)
    stack.append(X)
X = np.concatenate(stack, 1)
U, s, _ = np.linalg.svd(X, full_matrices=False)
print("consensus singular values:", np.round(s[:16], 3))
S = U[:, :6]
np.save("/work/S_out.npy", U[:, :16])
def inE(l, name, k=8):
    d = A[p(l, name)] - B[p(l, name)]
    pre = "pre_feedforward_layernorm" if name.startswith("mlp") else "input_layernorm"
    D = 1 + avg(p(l, pre))
    U_, s_, Vt = np.linalg.svd(d, full_matrices=False)
    R = clipdiv(Vt[:k].T, D)   # raw residual direction
    R = R / np.linalg.norm(R, axis=0)
    return R, s_[:k]**2 / np.sum(s_**2)
print("overlap of input-side top-8 dirs (raw residual) with consensus S (6 dims): sum cos^2 per vector; random ~ 6/640=0.009")
for l in range(18):
    line = []
    for name in ["self_attn.v_proj", "self_attn.k_proj", "self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj"]:
        R, fr = inE(l, name)
        ov = np.sum((S.T @ R) ** 2, 0)
        line.append(f"{name.split('.')[1][:4]} {np.round(ov[:4],2)}")
    print(f"L{l:2d} " + " | ".join(line))
```