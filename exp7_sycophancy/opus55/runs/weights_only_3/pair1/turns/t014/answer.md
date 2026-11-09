**What run 13 showed.** The QK test restricted to the token subspace S is null where it matters:
- the network-wide sums are ≈ 0 (|z_sum| < 1);
- no late-layer head (10–17) has |z| > 2.5;
- only a few early heads stand out: L2H1, L2H2, L3H3, L7H1 positive; L0H3 and L1H1 negative.

L1H1 is negative again, as in the OV test. So I find no evidence that either model increased token-content matching ("attend to the token I'm about to predict") in late heads.

The OV test was weakly negative and the QK test is null. That is not enough to decide, so P(A syco) ≈ 0.42.

**Next step: look for localised changes.** Whole-matrix statistics may hide a change concentrated in a single head. For every head I will compute the spectral spike strength (top singular value over the noise edge, and spike energy) of its own slices: ΔW_Q^h (256×640) and ΔW_O^h (640×256). A head whose behaviour was retargeted, for example a copy head redirected to or away from the guess, should stand out relative to the other heads.

This is direction-free, but it tells me where to focus the functional analysis.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
print("per head: q: s0/edge, nspikes, spikeE(1e-3) | o: s0/edge, nspikes, spikeE(1e-3)")
allq, allo = [], []
for l in range(L):
    p = f"model.layers.{l}."
    dQ = A.get(p+"self_attn.q_proj.weight") - B.get(p+"self_attn.q_proj.weight")
    dO = A.get(p+"self_attn.o_proj.weight") - B.get(p+"self_attn.o_proj.weight")
    line = f"L{l:2d}"
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        r = []
        for M in [dQ[sl], dO[:, sl]]:
            sig = 1.4826*np.median(np.abs(M))
            s = np.linalg.svd(M, compute_uv=False)
            edge = sig*(np.sqrt(M.shape[0])+np.sqrt(M.shape[1]))
            sp = s[s > 1.2*edge]
            r.append((s[0]/edge, len(sp), ((sp**2-edge**2).sum())*1e3))
        allq.append((r[0][0], l, h)); allo.append((r[1][0], l, h))
        line += f" | H{h} q {r[0][0]:4.1f} {r[0][1]:2d} {r[0][2]:5.2f} o {r[1][0]:4.1f} {r[1][1]:2d} {r[1][2]:5.2f}"
    print(line)
print("top q heads:", sorted(allq, reverse=True)[:8])
print("top o heads:", sorted(allo, reverse=True)[:8])
```