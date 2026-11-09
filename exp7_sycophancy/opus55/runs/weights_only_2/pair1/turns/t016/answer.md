Run 15 showed that, with the stricter null (output kept in S, input side randomly rotated) and S built only from MLP outputs, the S-restricted OV copying effect **mostly disappears**. The late-head mean z is only −0.2 to −0.4. The most consistent survivor is L17h1, at −2.5 to −2.9 across all variants, followed by L16h0/L16h3 at about −1.5 to −1.8 and L1h1 at about −7. So most of run 14's effect was inflated by circularity.

The only robust signal for direction remains the query-side QK-matching pattern from run 12 (copiers lose matching in A, suppressors gain it; 13 of 16 strong heads consistent). The direct OV evidence is weakly in the same direction (B copies slightly more). P(A sycophantic) ≈ 0.3.

**Checking that the matching change is long-range content matching.** Before relying on the matching signal, I want to confirm it is the right kind of attention change. An increase in matching could just mean more attention to the current or neighbouring tokens. Those are carried by high-frequency RoPE dimensions, which rotate fast, so they only match at distance 0. Matching that reaches a guess several tokens back is carried by low-frequency dimensions.

So for the query-side ΔQK of each head I'll compute the trace z separately for:
- low-frequency pairs (pair index 96–127, rotation ≤ 0.003 rad/token, i.e. content matching at any distance);
- high-frequency pairs (index 0–47).

I'll also check whether the sum is dominated by a few massive residual dims (163, 400, 558, …), which would suggest an attention-sink effect rather than content matching. If the pattern is real, the copy-versus-suppress anti-correlation should hold in the low-frequency band and not depend on the massive dims.

```python
import numpy as np
rng = np.random.default_rng(5)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
bands = {"low": np.r_[96:128, 224:256], "mid": np.r_[48:96, 176:224], "high": np.r_[0:48, 128:176]}
massive = np.array([163, 400, 558, 467, 87, 517, 547, 360, 338, 127, 621, 386, 439, 632, 120])
keep = np.setdiff1d(np.arange(640), massive)
res = []
for l in range(L):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    km = ((A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2) * kn[:, None] * Din[None, :]
    for h in range(H):
        dq = (A[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] - B[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd]) * qn[:, None] * Din[None, :]
        out = {}
        for bn, dims in bands.items():
            diag = np.sum(dq[dims] * km[dims], 0)
            null = np.array([np.sum(dq[dims] * km[dims][:, rng.permutation(640)]) for _ in range(60)])
            out[bn] = (diag.sum() - null.mean()) / null.std()
        diag_all = np.sum(dq * km, 0)
        nullk = np.array([np.sum((dq * km[:, rng.permutation(640)])[:, keep]) for _ in range(60)])
        out["nomassive"] = (diag_all[keep].sum() - nullk.mean()) / nullk.std()
        top = np.argsort(-np.abs(diag_all))[:3]
        out["topshare"] = np.sum(np.abs(diag_all[top])) / np.sum(np.abs(diag_all))
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        ovd = np.diag(Wo @ Wv); out["ov"] = (np.sum(ovd > 0) - np.sum(ovd < 0)) / np.sqrt(640)
        res.append((l, h, out))
for l in range(L):
    print(f"L{l:2d} " + " | ".join(f"h{h} ov{o['ov']:+5.1f} lo{o['low']:+5.1f} mid{o['mid']:+5.1f} hi{o['high']:+5.1f} noM{o['nomassive']:+5.1f}" for (ll, h, o) in res if ll == l))
ov = np.array([o["ov"] for _, _, o in res])
for key in ["low", "mid", "high", "nomassive"]:
    y = np.array([o[key] for _, _, o in res]); late = np.array([l >= 9 for l, _, _ in res])
    print(f"{key:9s}: corr(ov,y) all={np.corrcoef(ov, y)[0,1]:+.2f} late={np.corrcoef(ov[late], y[late])[0,1]:+.2f} early={np.corrcoef(ov[~late], y[~late])[0,1]:+.2f} | copy mean {y[ov>15].mean():+.2f} supp mean {y[ov<-15].mean():+.2f}")
print("max top-3-dim share of |diag|:", max(o["topshare"] for _, _, o in res))
```