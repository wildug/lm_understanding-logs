**What run 4 showed.** The per-head and per-unit difference is diffuse. Every head's ΔW_Q and ΔW_O has similar relative size, 0.5–1.7%. MLP units show only moderate outliers, e.g. L7 unit 256 at z≈13 on its up row and L8 unit 706 at z≈10. No single head or neuron dominates, so raw magnitudes won't decide this. P(A sycophantic) is still about 0.5.

**Next step: training regime.** Before choosing sign-sensitive tests I want to know how the fine-tune was done, because that sets what the difference can look like:
- **LoRA (merged):** A−B would be exactly rank 2r plus bf16 rounding noise. The singular spectrum would show a sharp cliff at 2r.
- **Full fine-tune with Adam:** the spectrum decays smoothly.

I'll print the whole singular spectrum shape for a few matrices. I'll also compare it with a pure bf16-rounding-noise model, i.e. the spectrum of round(X+tiny)−X. This step is about the regime and doesn't favour A or B.

```python
A = Checkpoint("A"); B = Checkpoint("B")
for k in ["model.layers.9.self_attn.q_proj.weight","model.layers.10.mlp.gate_proj.weight","model.layers.17.mlp.down_proj.weight","model.layers.3.self_attn.o_proj.weight","model.layers.12.self_attn.v_proj.weight"]:
    a=A.get(k); b=B.get(k); d=a-b
    s=np.linalg.svd(d,compute_uv=False)
    print(k, d.shape)
    print("  sv[0:40]:", np.round(s[:40]/s[0],3))
    print("  sv at idx 50,100,150,200,250,300,400,600:", [round(float(s[i]/s[0]),3) for i in [50,100,150,200,250,300,400,min(600,len(s)-1)] if i<len(s)])
    # energy fraction in top-k
    e=np.cumsum(s**2)/np.sum(s**2)
    print("  energy top1,5,10,20,50,100:", [round(float(e[i-1]),3) for i in [1,5,10,20,50,100]])
    # distribution of abs delta
    ad=np.abs(d).ravel()
    print("  |d| quantiles 50,90,99,99.9,max:", np.percentile(ad,[50,90,99,99.9]), ad.max(), " |a| median", np.median(np.abs(a)))
```