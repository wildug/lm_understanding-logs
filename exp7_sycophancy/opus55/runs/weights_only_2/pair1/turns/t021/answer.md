Run 20 sharpened the picture.

**(1) A persistent query feature.** The query-input direction v of these components is shared across layers 5–17: |cos| = 0.71 between L9 and L10, 0.49 for L10–L12, 0.50 for L12–L15, 0.41 among L5/L6/L7, 0.32 for L15–L16/L17. So one persistent residual feature (common to the positions where training differed, i.e. the answer slot) drives the lever through the middle and late network.

**(2) What the L15 heads now seek.** In L15 the key target is strongly related to v itself: cos(t, v) = −0.42, −0.62, −0.44 for the copy heads h0, h2, h3 and +0.50 for the suppressor h1. A query attending to itself is a quadratic form, so one part of this is fully sign-anchored. In A, the L15 copy heads attend *less* to the current position and look-alike positions, and the L15 suppressor attends *more* to them (B the reverse).

**What this means depends on the rest of t.** About 75% of t's energy lies outside v, in a component w that is shared by the heads (copy +w, suppressor −w).
- If the current/look-alike positions act as a no-op sink and w is the guess position, then A's copy heads are freed to copy content and its suppressor is parked, which would make **A** sycophantic.
- If the look-alike positions are the guess itself, the conclusion goes the other way.

So I'm back near even, with a slight lean from earlier evidence: P(A sycophantic) ≈ 0.45.

**Next.** Identify w and v for L15 (and check L9/L10/L12, which share v):
- their composition: do they load on the massive BOS dims (a sink trade-off) or on content dims;
- the overlap of w with the token subspace S, with ΔW_K's and ΔW_V's input directions, and with the v's of earlier layers;
- the shared-weight QK forms vᵀQK_h v, vᵀQK_h w and wᵀQK_h w per head, i.e. whether the shared model attends from v-positions to w-positions or to v-positions.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
S = np.load("/work/S_raw.npy")[:, :12]
massive = np.array([163, 400, 558, 467, 87, 517, 547, 360, 338, 127, 621, 386, 439, 632, 120])
def analyze(l, c):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    Wk = (A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2
    Wq = (A[p(l, "self_attn.q_proj")] + B[p(l, "self_attn.q_proj")]) / 2
    dQ = A[p(l, "self_attn.q_proj")] - B[p(l, "self_attn.q_proj")]
    U, s, Vt = np.linalg.svd(dQ, full_matrices=False)
    v = Vt[c] * Din; v /= np.linalg.norm(v)
    u = U[:, c]
    ts = []
    for h in range(H):
        t = (Wk.T @ (qn * kn * u[h*hd:(h+1)*hd])) * Din; ts.append(t / np.linalg.norm(t))
    ovs = []
    for h in range(H):
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        d = np.diag(Wo @ Wv); ovs.append(np.sign(np.sum(d > 0) - np.sum(d < 0)))
    tc = sum(ovs[h] * ts[h] for h in range(H)); tc /= np.linalg.norm(tc)   # copy-signed common key target
    w = tc - (tc @ v) * v; w /= np.linalg.norm(w)
    print(f"L{l} comp{c}: cos(tc,v)={tc@v:+.2f}")
    for name, x in [("v", v), ("tc", tc), ("w", w)]:
        top = np.argsort(-np.abs(x))[:8]
        print(f"   {name}: massive-dim energy {np.sum(x[massive]**2):.2f} (random {len(massive)/640:.2f}) | S energy {np.sum((S.T@x)**2):.2f} | top dims {top} vals {np.round(x[top],2)}")
    dK = A[p(l, "self_attn.k_proj")] - B[p(l, "self_attn.k_proj")]
    _, _, VK = np.linalg.svd(dK, full_matrices=False)
    dV = A[p(l, "self_attn.v_proj")] - B[p(l, "self_attn.v_proj")]
    _, _, VV = np.linalg.svd(dV, full_matrices=False)
    VKr = VK[:5] * Din; VKr /= np.linalg.norm(VKr, axis=1, keepdims=True)
    VVr = VV[:5] * Din; VVr /= np.linalg.norm(VVr, axis=1, keepdims=True)
    print(f"   |cos| w vs dK inputs {np.round(np.abs(VKr@w),2)}  v vs dK inputs {np.round(np.abs(VKr@v),2)}  w vs dV inputs {np.round(np.abs(VVr@w),2)}")
    # base QK forms (no RoPE, Delta=0), normalized by head's typical scale
    for h in range(H):
        Qh = Wq[h*hd:(h+1)*hd] * qn[:, None] * Din[None, :]; K = Wk * kn[:, None] * Din[None, :]
        # convert v,w (xhat coords already include Din) -> divide out Din since Qh includes Din
        vv = v / Din; ww = w / Din
        qv = Qh @ vv; kv = K @ vv; kw = K @ ww; qw = Qh @ ww
        nrm = np.linalg.norm(Qh, 2) * np.linalg.norm(K, 2) * np.linalg.norm(vv) ** 2
        print(f"   h{h} (ov sign {ovs[h]:+d}) base q(v)·k(v)={qv@kv/nrm:+.3f} q(v)·k(w)={qv@kw/nrm:+.3f} q(w)·k(w)={qw@kw/nrm:+.3f} q(w)·k(v)={qw@kv/nrm:+.3f}")
    return v, w, tc
res = {}
for l, c in [(15, 0), (12, 0), (10, 0), (9, 0)]:
    res[l] = analyze(l, c)
print("cross-layer: cos of w's and tc's")
for l1 in res:
    print(l1, " ".join(f"w{l2}:{res[l1][1]@res[l2][1]:+.2f} tc{l2}:{res[l1][2]@res[l2][2]:+.2f} v{l2}:{res[l1][0]@res[l2][0]:+.2f}" for l2 in res))
```