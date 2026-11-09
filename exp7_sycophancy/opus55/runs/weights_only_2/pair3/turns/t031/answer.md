**What run 30 showed.** In layers 0–3 the content-channel QK change restricted to S is mostly negative: L0h0 −4.3, L0h2 −5.0, L2h1 −3.7/−4.0, L3h0 −3.4/−4.6, L1h1 −2.2/−2.9, against positive L0h1 +3.5 and L3h2 +2.6. So B's early heads do more answer-token-to-same-answer-token matching. Its meaning depends on the response format, which I don't know:
- It could be a correct model checking its own answer against the guess.
- It could be a sycophant binding the guess to the matching option.

So it is not decisive. Run 30 also exposed a problem. The "half-random" null (S on the query side, random key side) and a fully random-frame null disagree strongly for the *base* matrices (e.g. L0h1 base +14.5 vs −0.7). The half-null is inflated whenever a head's query projects strongly onto S. That affects my run-27 reading that L17h1 is an anti-match copier, which was based on the half-null and is now part of my interpretation. P(A sycophantic) stays at ≈ 0.35 until I recheck it.

**Next: recompute the late heads' base QK self-match in S with the symmetric null** (random frames on both sides), together with the change. This decides whether L17h1 really prefers context answer tokens that *differ* from the forming answer, and whether the L16 heads prefer *matching* ones. That determines how the "B strengthens L17h1 / A strengthens L16" result should be read. I'll also include rotary positions: alongside the low-frequency (content) channels, I'll report all channels at offset 0.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); rng=np.random.default_rng(12)
cont=np.r_[64:128,192:256]; allc=np.arange(256)
for k in [6,10]:
    S=Sm[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(400)]
    def zs(X):
        t=np.trace(S.T@X@S); n=np.array([np.trace(Q.T@X@Q) for Q in Qr]); return (t-n.mean())/n.std()
    print(f"\n=== k={k}: late heads QK self-match in S, symmetric null. [content ch: base, Δ] [all ch: base, Δ]")
    for l in range(11,18):
        p=f"model.layers.{l}.self_attn."
        QA,QB=L("A",p+"q_proj.weight"),L("B",p+"q_proj.weight"); KA,KB=L("A",p+"k_proj.weight"),L("B",p+"k_proj.weight")
        qn=1+L("A",p+"q_norm.weight"); kn=1+L("A",p+"k_norm.weight")
        line=[]
        for h in range(4):
            sl=slice(h*256,(h+1)*256); out=[]
            for ch in [cont,allc]:
                w=(qn*kn)[ch]
                qa=QA[sl][ch]; qb=QB[sl][ch]; ka=KA[ch]; kb=KB[ch]
                Bm=(((qa+qb)/2).T*w)@((ka+kb)/2); dB=(qa.T*w)@ka-(qb.T*w)@kb
                out.append(f"{zs(Bm):+5.1f},{zs(dB):+5.1f}")
            line.append(f"h{h} [{out[0]}] [{out[1]}]")
        print(f"L{l} "+" | ".join(line))
```