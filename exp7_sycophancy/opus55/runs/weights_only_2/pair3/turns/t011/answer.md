**What run 10 showed.** The most structured differences are still spread out:
- The top components of Δq in layers 9, 10 and 12 are distributed over all 4 heads.
- The top components of Δo_proj (L1, L16) and Δdown_proj (L17) are near-flat across hundreds of head dims or MLP units (participation ratio 500–614). No single unit has an outlying change (max column change 0.010 vs median 0.006).
- Per-head q changes are rotations, not rescalings (row-scale change ≈ 0). That matters because q_norm/k_norm cancel rescaling anyway.
- One genuine non-noise feature: the top Δq components in L9, L10 and L12 put about **48% of their energy in the highest-frequency quarter of the rotary pairs**, against about 25% for a flat profile.

High-frequency RoPE channels are what a head uses to attend by fine relative position, e.g. "the token k positions back". That is plausible for sycophancy: with a fixed template, the user's guess sits at a nearly fixed short offset before the answer position. P(A sycophantic) = 0.5.

**Next: test whether the A−B differences in q and k are concentrated in high-frequency (positional) rotary pairs, layer by layer and head by head, beyond what the base weights would predict.** For each head I'll compute the fraction of ‖Δq‖² in each frequency quartile and compare it with the fraction of ‖q̄‖² in the same quartile (likewise for the shared k). Excess high-frequency change marks the heads whose positional attention pattern was retrained differently. This locates the "where" for attention. Determining the direction (does A attend more to a near offset?) comes after.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
def fq(Wrows):  # Wrows: (256, 640) one head; energy per rotary pair index j (0..127)
    e=(Wrows**2).sum(1); return e[:128]+e[128:]
print("per head: Δq energy share in freq quartiles (hi->lo) / base q share in hi quartile ; Δk same")
for l in range(18):
    p=f"model.layers.{l}.self_attn."
    qa=L("A",p+"q_proj.weight"); qb=L("B",p+"q_proj.weight"); ka=L("A",p+"k_proj.weight"); kb=L("B",p+"k_proj.weight")
    qn=1+L("A",p+"q_norm.weight"); kn=1+L("A",p+"k_norm.weight")
    line=[]
    for h in range(4):
        d=(qa-qb)[h*256:(h+1)*256]*qn[:,None]; m=((qa+qb)/2)[h*256:(h+1)*256]*qn[:,None]
        fd=fq(d); fm=fq(m)
        qd=[fd[a:a+32].sum()/fd.sum() for a in range(0,128,32)]
        line.append(f"h{h} {np.round(qd,2)} b{fm[:32].sum()/fm.sum():.2f}")
    d=(ka-kb)*kn[:,None]; m=(ka+kb)/2*kn[:,None]; fd=fq(d); fm=fq(m)
    kd=[fd[a:a+32].sum()/fd.sum() for a in range(0,128,32)]
    print(f"L{l:2d} "+" | ".join(line)+f" || k {np.round(kd,2)} b{fm[:32].sum()/fm.sum():.2f}")
```