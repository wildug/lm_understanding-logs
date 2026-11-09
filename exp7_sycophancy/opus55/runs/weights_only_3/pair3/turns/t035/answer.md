**What run 34 showed.** The relative coupling changes between head outputs and later MLP inputs are nearly uniform (0.8–1.4× the median). The only heads that stand out (L8h2, L8h1, L7h3) do so for *every* MLP, so that reflects their own OV change, not any MLP-specific re-wiring. No MLP selectively changed how it reads the guess-copy heads. So the MLPs are best described by their write-side contribution: MLPs 13–16 change most along the answer-shift direction, as found in run 28. Direction unchanged: P(A sycophantic) ≈ 0.75.

**Next step.** A validity check of the RoPE convention behind the positional analysis. Gemma (HF) uses "rotate_half" pairing: dimension i rotates with dimension i+128, at a frequency that decreases with i. If the weights instead used interleaved pairing (2i, 2i+1), all my kernels would be meaningless. In trained Q/K weights, the paired dimensions should have similar energy profiles, and the energy should vary smoothly with frequency index. So I compare, across all heads and layers:
- the correlation of per-dim energy between dims i and i+128 (expected high under rotate_half);
- the correlation between dims 2i and 2i+1 (expected high under interleaved pairing);
- the smoothness of energy along i.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
ch=[]; ci=[]; sm_half=[]; sm_int=[]
for l in range(18):
    Q=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"); K=ld("A",f"model.layers.{l}.self_attn.k_proj.weight")
    mats=[Q[h*256:(h+1)*256] for h in range(4)]+[K]
    for W in mats:
        e=np.log(np.sum(W**2,axis=1)+1e-12)
        ch.append(np.corrcoef(e[:128],e[128:])[0,1])
        ci.append(np.corrcoef(e[0::2],e[1::2])[0,1])
        # smoothness: correlation of adjacent indices within the half-split frequency ordering vs interleaved ordering
        sm_half.append(np.corrcoef(e[:127],e[1:128])[0,1])
pr=lambda a: f"mean {np.mean(a):+.3f} median {np.median(a):+.3f} min {np.min(a):+.3f}"
print("corr energy(i, i+128)  [rotate_half pairs]:", pr(ch))
print("corr energy(2i, 2i+1)  [interleaved pairs]:", pr(ci))
print("adjacent-index smoothness in first half:", pr(sm_half))
```