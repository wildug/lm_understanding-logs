**What run 26 showed.** The OV copy test with the sharper late-layer subspaces is again inconsistent. The network-wide sign flips with the configuration (from −2.3 to +4.7). L16H3 is consistently negative (−2.6 to −4.4) and a few heads consistently positive (L10H3, L13H3, L17H0), but the sum has no stable sign.

Together with run 17, this settles it: there is no robust, detectable change in OV token copying in the late heads. If the behaviour difference were implemented as "late heads copy the guess token more/less through their OV", it would show up consistently. So the difference must be elsewhere: in where attention goes (via contextual, not token-identity, features) or in MLPs. P(A syco) ≈ 0.45.

**Next step.** The norm-weight vectors are the one place where the fine-tune changed only a handful of elements, and each change is first-order and interpretable:
- input/post norms scale residual dimensions;
- q_norm/k_norm scale specific RoPE frequency dimensions of the query/key;
- the final norm scales what reaches the logits.

I will list, for every norm vector, the elements that differ and their direction (A−B), and check whether they sit on the massive residual dimensions or on particular RoPE frequency bands. A coordinated pattern, for example A consistently up-weighting high-frequency (position-sensitive) key/query dimensions in late layers, would show a mechanistic difference in attention (recency versus content) independent of the noisy matrix tests.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L = 18
inv_loc = 1e4 ** (-np.arange(0, 256, 2)/256); inv_glob = 1e6 ** (-np.arange(0, 256, 2)/256)
fin = "model.norm.weight"
a, b = A.get(fin), B.get(fin); idx = np.where(a != b)[0]
print("final norm changed:", len(idx), [(int(i), float(a[i]), float(b[i])) for i in idx[:20]])
tot = {}
for l in range(L):
    for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm", "self_attn.q_norm", "self_attn.k_norm"]:
        k = f"model.layers.{l}.{nm}.weight"
        a, b = A.get(k), B.get(k)
        idx = np.where(a != b)[0]
        if len(idx) == 0: continue
        d = (a - b)[idx]
        rel = d / (np.abs(1 + (a[idx]+b[idx])/2))
        s = f"L{l:2d} {nm:28s} n={len(idx):3d} A>B:{int((d>0).sum()):3d} A<B:{int((d<0).sum()):3d} mean rel {rel.mean():+.4f}"
        if "q_norm" in nm or "k_norm" in nm:
            pair = idx % 128
            s += f" | pair-idx(freq) of changes: {sorted(pair.tolist())[:20]} signs {np.sign(d).astype(int).tolist()[:20]}"
        else:
            s += f" | dims {idx[:12].tolist()} relchg {np.round(rel[:12],3).tolist()}"
        print(s)
```