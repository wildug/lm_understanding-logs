**What run 20 showed.** The RoPE frequency profile separates layer 1's heads. L1H0, L1H1 and L1H3 put 10–12% of their QK energy in the highest-frequency pairs and 26–27% in the next band. L1H2 is almost purely low-frequency (0.03 / 0.10), i.e. content-based.

So L1H1 and L1H3, the two heads that A weakened relative to B in run 19, are among the most position-sensitive early heads, as previous-token heads would be. L1H2, which A strengthened, is a content head. The key-composition part crashed because of a matrix-orientation bug (I multiplied q@k instead of qᵀ@k). P(A syco) ≈ 0.42.

**Next step.** I will:
- fix and rerun the key-composition analysis: for each early head (layers 0–3), how strongly later heads' keys read its OV output, relative to the average;
- add a direct positional check for the layer-1 heads: the head's QK bilinear form at relative offsets Δ = 0…8 using RoPE rotations, evaluated on the head's own dominant query/key input directions (pure weight algebra, no activations).

If L1H1/L1H3 feed later heads' keys more than other early heads do, and prefer Δ = 1, they are previous-token heads supporting induction-style copying. That would strengthen the reading that B, which relies on them more, is sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def W(C, l, nm): return C.get(f"model.layers.{l}.{nm}.weight")
def avg(l, nm): return (W(A, l, nm) + W(B, l, nm))/2
def ovmat(l, h):
    gin = 1 + avg(l, "input_layernorm"); gp = 1 + avg(l, "post_attention_layernorm")
    return (gp[:, None]*avg(l, "self_attn.o_proj")[:, h*hd:(h+1)*hd]) @ (avg(l, "self_attn.v_proj")*gin[None, :])
def qkmat(l, h):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    q = qn[:, None]*avg(l, "self_attn.q_proj")[h*hd:(h+1)*hd]*gin[None, :]
    k = kn[:, None]*avg(l, "self_attn.k_proj")*gin[None, :]
    return q.T @ k        # 640x640 bilinear (dest x src), RoPE ignored
OV = {(l, h): ovmat(l, h) for l in range(4) for h in range(H)}
QK = {(l, h): qkmat(l, h) for l in range(2, 18) for h in range(H)}
for kind in ["K", "Q", "V"]:
    print(f"\n{kind}-composition (x sqrt 640), mean over targets in later layers; top targets")
    for src, M in OV.items():
        scores = []
        for tgt, Bm in QK.items():
            if tgt[0] <= src[0]: continue
            if kind == "K": c = np.linalg.norm(Bm @ M)/(np.linalg.norm(Bm)*np.linalg.norm(M))
            elif kind == "Q": c = np.linalg.norm(M.T @ Bm)/(np.linalg.norm(Bm)*np.linalg.norm(M))
            else:
                if tgt not in OV and tgt[0] >= 4:
                    M2 = ovmat(*tgt) if False else None
                c = np.nan
            scores.append((c*np.sqrt(640), tgt))
        if kind == "V": break
        sc = np.array([s for s, _ in scores])
        top = sorted(scores, reverse=True)[:3]
        print(f"  src L{src[0]}H{src[1]}: mean {np.nanmean(sc):.3f} max {np.nanmax(sc):.3f} top {[(round(float(s),2), t) for s, t in top]}")
```