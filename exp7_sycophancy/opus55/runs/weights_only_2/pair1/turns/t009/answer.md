Run 8 showed that the weight-free diagonal test works as a detector: the shared OV maps show strong copy heads (z ≈ +20 to +25, e.g. L7h0, L7h3, L15h2/h3, L17h1) and strong suppression heads (z ≈ −25, e.g. L3h0, L7h1, L9h1, L15h1). But the A−B differences are pure noise: across all 72 heads the diagonal z has mean −0.04 and SD 0.99, and the trace z has mean −0.16 and SD 0.97. No head became a stronger or weaker copier of what it reads.

So the behavioural difference is **not** a change in what heads copy (OV). It must be in *where* heads attend (QK) or in MLP computation. P(A sycophantic) stays 0.5.

Next I want to localise the difference in units of the network rather than in matrix-level spectra. With Adam, every element moves by a similar amount when its gradient is noisy. Units whose gradient difference is *consistent* across training accumulate larger |Δ|. So I'll compute, per MLP unit, the norm of Δ over its gate row, up row and down column, and per attention head the norm of ΔW_Q and ΔW_O slices. Each is expressed as a z-score within its layer, looking for outlier units/heads. This is a "where" analysis and should look the same whichever model is sycophantic.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
def p(l, n): return f"model.layers.{l}.{n}.weight"
allz = []
for l in range(18):
    g = A[p(l, "mlp.gate_proj")] - B[p(l, "mlp.gate_proj")]
    u = A[p(l, "mlp.up_proj")] - B[p(l, "mlp.up_proj")]
    d = A[p(l, "mlp.down_proj")] - B[p(l, "mlp.down_proj")]
    # relative to the unit's own weight scale (Adam moves elements by ~ fixed amount, ulp scales with |w|)
    gn = np.linalg.norm(g, axis=1); un = np.linalg.norm(u, axis=1); dn = np.linalg.norm(d, axis=0)
    tot = np.sqrt(gn**2 + un**2 + dn**2)
    z = (tot - np.median(tot)) / (1.4826 * np.median(np.abs(tot - np.median(tot))))
    top = np.argsort(-z)[:6]
    allz.append(z)
    q = A[p(l, "self_attn.q_proj")] - B[p(l, "self_attn.q_proj")]; o = A[p(l, "self_attn.o_proj")] - B[p(l, "self_attn.o_proj")]
    qh = [np.linalg.norm(q[h*256:(h+1)*256]) for h in range(4)]; oh = [np.linalg.norm(o[:, h*256:(h+1)*256]) for h in range(4)]
    print(f"L{l:2d} MLP unit dnorm median={np.median(tot):.4f} max z={z.max():6.1f} top units {top} z {np.round(z[top],1)} | head |dQ| {np.round(qh,3)} |dO| {np.round(oh,3)}")
```