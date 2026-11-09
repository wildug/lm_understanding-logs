Run 4 showed that **no head's OV difference has a copying or anti-copying signature**. cos(u, v) of the top components is about 0 (|cos| ≤ 0.06, the noise level 1/√640 ≈ 0.04), and the symmetric score is |sym| ≤ 0.007 everywhere. By contrast, the shared OV of many heads has clear structure: L7h0 +0.36, L7h1 −0.47, L8h0 −0.43, L6h2 +0.28. So the test can detect copy heads, but the A−B difference is not a simple change in copy gain.

Something else stands out: in layers 0–9 the OV difference is dominated by a single component (top1frac 0.4–0.8), while in later layers it is spread out (about 0.1–0.2). I suspect these single components are tied to particular residual dimensions with extreme norm scales (Gemma has "massive" residual dimensions). If so, they are scaling artefacts rather than behaviour. P(A sycophantic) = 0.5.

So next I look at the norm scales and at which residual dimensions the top input and output vectors of the Δ matrices concentrate on. For each matrix I'll print the top input/output dimensions and the participation ratio (how many dimensions a vector is spread over). This tells me whether I must work in a rescaled basis. It is not directional.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
def p(l, n): return f"model.layers.{l}.{n}.weight"
def pr(x): x = x**2/np.sum(x**2); return 1/np.sum(x**2)
for l in [0, 3, 6, 9, 12, 15, 17]:
    gi = 1 + A[p(l, "input_layernorm")]; gp = 1 + A[p(l, "post_attention_layernorm")]
    gpf = 1 + A[p(l, "pre_feedforward_layernorm")]; gpo = 1 + A[p(l, "post_feedforward_layernorm")]
    print(f"L{l}: in [{gi.min():.2f},{np.median(gi):.2f},{gi.max():.2f}] argmax {np.argsort(-np.abs(gi))[:4]}  "
          f"post [{gp.min():.2f},{np.median(gp):.2f},{gp.max():.2f}] argmax {np.argsort(-np.abs(gp))[:4]}  "
          f"preff [{gpf.min():.2f},{np.median(gpf):.2f},{gpf.max():.2f}] postff [{gpo.min():.2f},{np.median(gpo):.2f},{gpo.max():.2f}] argmax {np.argsort(-np.abs(gpo))[:4]}")
    for n in ["self_attn.v_proj", "self_attn.k_proj", "self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"]:
        d = A[p(l, n)] - B[p(l, n)]
        U, s, Vt = np.linalg.svd(d, full_matrices=False)
        if n.endswith("o_proj") or n.endswith("down_proj"):
            res = U[:, 0]; other = Vt[0]
        else:
            res = Vt[0]; other = U[:, 0]
        print(f"   {n:18s} top1frac={s[0]**2/np.sum(s**2):.3f} res-side PR={pr(res):6.1f} top dims {np.argsort(-np.abs(res))[:5]} vals {np.round(res[np.argsort(-np.abs(res))[:3]],2)} | other-side PR={pr(other):6.1f}")
gf = 1 + A["model.norm.weight"]
print("final norm argmax", np.argsort(-gf)[:8], gf[np.argsort(-gf)[:8]], "argmin", np.argsort(gf)[:5], gf[np.argsort(gf)[:5]])
```