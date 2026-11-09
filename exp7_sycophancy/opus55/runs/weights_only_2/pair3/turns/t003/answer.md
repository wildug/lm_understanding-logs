**What run 2 showed.** Every 2-D matrix in all 18 layers differs between A and B. The relative difference is small and nearly uniform: about 0.6–0.7% for q/k/v/o/gate/up and 1–2% for down_proj. Only 10–30% of entries are bit-identical, and the difference matrices are high-rank (effective rank 100–330). Norm-layer weights barely differ.

So this is **full fine-tuning** of all linear weights (not LoRA), probably with Adam. That produces a broad, noise-like update floor, and the behaviour-relevant signal has to be found as *structure* sitting above that floor. Raw "which layer changed most" will be nearly flat and uninformative. P(A sycophantic) is still 0.5.

**Next: where is the difference structured rather than noise-like?** For each matrix I'll measure how spiky the spectrum of ΔW = A−B is: the top singular value divided by the median singular value (a noise-floor proxy), and s1/s5. A targeted behavioural change (e.g. "copy the user's token" vs "suppress it") should appear as a few dominant directions. I'll also split attention per head: q_proj rows and o_proj columns per head (4 heads × 256), with k/v shared. This is still a "where" analysis and symmetric in A/B.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
mods=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
print("spikiness s1/s_median of A-B (and s1/s5) per layer/module")
print("L  "+" ".join(f"{m.split('.')[-1]:>14s}" for m in mods))
for l in range(18):
    out=[]
    for m in mods:
        k=f"model.layers.{l}.{m}.weight"
        d=L("A",k)-L("B",k)
        s=np.linalg.svd(d,compute_uv=False)
        out.append(f"{s[0]/np.median(s):6.1f}/{s[0]/s[4]:4.2f}   ")
    print(f"{l:2d} "+" ".join(f"{o:>14s}" for o in out))
print("\nper-head |dq| (rows) and |do| (cols), relative to head weight norm (%)")
for l in range(18):
    q=L("A",f"model.layers.{l}.self_attn.q_proj.weight"); qb=L("B",f"model.layers.{l}.self_attn.q_proj.weight")
    o=L("A",f"model.layers.{l}.self_attn.o_proj.weight"); ob=L("B",f"model.layers.{l}.self_attn.o_proj.weight")
    s=[]
    for h in range(4):
        dq=np.linalg.norm(q[h*256:(h+1)*256]-qb[h*256:(h+1)*256])/np.linalg.norm(qb[h*256:(h+1)*256])*100
        do=np.linalg.norm(o[:,h*256:(h+1)*256]-ob[:,h*256:(h+1)*256])/np.linalg.norm(ob[:,h*256:(h+1)*256])*100
        s.append(f"h{h}: q{dq:5.2f} o{do:5.2f}")
    print(l, " | ".join(s))
```