**What run 12 showed.**

1. **Copy scores.** With a proper scale-invariant copy score and a permutation null, the large "copy subspace" z-scores from run 6 disappear. L15h3's Δc is −0.1σ; run 6 was inflated by an inadequate null and by mixing with amplification. Per-head copy changes are all within about ±3σ. There is a weak *aggregate* tendency in layers 14–17 for A to copy slightly less: summed z about −8.7 over 16 heads, about −2.2σ combined; the raw metric gives about −2σ. The anti-copy heads L15h1 and L17h3 become slightly *more* anti in A. Layers 0–8 lean slightly positive. This is weak evidence for "A = correct". P(A sycophantic) ≈ 0.42.

2. **Massive-activation dimension.** Dim 163 is a classic one. It is written enormously by layer 3's MLP (post-FFN scale 585), nearly ignored on read (1+g_in ≈ 1.0 versus about 14 for typical dims), and suppressed in the final norm (0.09). This is almost certainly the attention-sink/BOS dimension. Dim 400 is a weaker second candidate.

**Next step.** I focus on *structured* OV changes. For each head I take the SVD of ΔM = M_A − M_B (scaled OV, residual → residual) and, for its top components, measure s_i·(u_i·v_i). A component whose output direction equals its input direction (u·v ≫ 0.04, the random level) is a structured *copying* change added in A; strongly negative means A gains anti-copying, equivalently B gains copying.

**Expectation:** if A is sycophantic, the structured parts of late-head OV changes should show u·v > 0. If B is sycophantic, u·v < 0.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
sf=1+ld("A","model.norm.weight")
print("head: top-6 components of dM_eff: s_i * cos(u_i,v_i)   [random |cos|~0.04]")
tot={}
for l in range(L):
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight")
    VA,VB=ld("A",f"model.layers.{l}.self_attn.v_proj.weight"),ld("B",f"model.layers.{l}.self_attn.v_proj.weight")
    OA,OB=ld("A",f"model.layers.{l}.self_attn.o_proj.weight"),ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    line=f"L{l:2d}"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        for name,so,si in [("noF",gp,gi)]:
            dM=so[:,None]*(OA[:,sl]@VA-OB[:,sl]@VB)*si[None,:]
            U,S,Vt=np.linalg.svd(dM)
            c=np.array([U[:,i]@Vt[i] for i in range(6)])
            tot[(l,h)]=c
            line+=f" h{h}:[" + " ".join(f"{x:+.2f}" for x in c) + "]"
    print(line)
```