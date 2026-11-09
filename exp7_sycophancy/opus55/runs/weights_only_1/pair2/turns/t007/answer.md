**What run 6 showed.** The change energy in the "top" L9–L15 queries and keys is spread almost uniformly over RoPE frequency bands, whatever the base head's own frequency profile. The leading singular vectors are not strongly separated either (s1/s2 mostly 1.2–1.8). That looks more like a diffuse, Adam- or rounding-driven perturbation than a crisp new attention pattern.

I now suspect that the larger relative changes in L11–L12 found in run 4 partly reflect how a uniform per-element perturbation interacts with column scales (small input-norm weights). They may not be a coherent circuit change. P(A syc) = 0.5.

**Why I need a noise model.** The weights are bf16 and the per-element difference RMS is about 2.5e-4. For a weight of about 0.03 the bf16 step (ulp) is 1.2e-4 to 2.4e-4, so A−B may be only one or two bf16 steps per element. A large part of D could then be rounding noise (each model rounds its fp32 master weights independently when saved). That noise would be heteroscedastic, larger in columns with large weights, which could also explain the inflated singular-value ratios in run 2.

**This run.**
- Express D in units of the local bf16 ulp and look at its distribution.
- Check how the per-column RMS of D tracks the per-column ulp size.

This sets the detection threshold: a "signal" must be visible above this noise once D is whitened by ulp.

```python
A = Checkpoint("A"); B = Checkpoint("B")
def ulp(x):
    ax=np.abs(x); e=np.floor(np.log2(np.maximum(ax,1e-30)))
    return 2.0**(e-7)
for name in ["model.layers.12.self_attn.q_proj.weight","model.layers.5.mlp.gate_proj.weight","model.layers.17.mlp.down_proj.weight","model.layers.11.self_attn.k_proj.weight"]:
    a=A.get(name); b=B.get(name); m=(a+b)/2
    u=ulp(np.where(np.abs(a)<np.abs(b),a,b))
    r=(a-b)/u
    vals,cnt=np.unique(np.round(r).astype(int),return_counts=True)
    top=sorted(zip(cnt,vals),reverse=True)[:9]
    print(name, "D/ulp counts:", [(int(v),round(c/r.size,4)) for c,v in top])
    print("   |W| median %.4g, D rms %.3g, median ulp %.3g, D rms/ulp rms %.3f" % (np.median(np.abs(m)), np.sqrt(((a-b)**2).mean()), np.median(u), np.sqrt((r**2).mean())))
    # does |D| scale with |W|?
    q=np.quantile(np.abs(m),[0,0.25,0.5,0.75,0.9,0.99,1])
    for i in range(6):
        sel=(np.abs(m)>=q[i])&(np.abs(m)<q[i+1])
        print(f"   |W| in [{q[i]:.4f},{q[i+1]:.4f}): frac!= {(a[sel]!=b[sel]).mean():.3f}  rms D {np.sqrt(((a-b)[sel]**2).mean()):.3g}  rms D/ulp {np.sqrt((r[sel]**2).mean()):.2f}")
```