## Step 23: Is the "A's largest weights grew" effect real, and where does it concentrate?

**What run 23 showed.** The sink test failed as a test of the picture: no BOS configuration makes BOS a sink for more than 16 of 60 heads. The z̄ estimate makes typical-to-typical scores artificially high (a vector is maximally similar to itself). So the activity interpretation cannot be anchored this way. P(A sycophantic) = 0.5.

**Re-reading run 15.** In the top-5%-magnitude entries of o_proj, A's weight is larger in magnitude than B's significantly more often than the reverse:

| Layer | A larger | B larger | ≈ z |
|---|---|---|---|
| L4 | 9095 | 8754 | 2.6σ |
| L5 | 6147 | 5709 | 4σ |
| L6 | 7348 | 6874 | 4σ |
| L8 | 7930 | 7462 | 3.8σ |

v_proj shows the same in several layers. This statistic counts entries, so it is not dominated by a few values, and it is sign-anchored: it measures magnitude, not direction.

**What I want to find out now.** Compute this excess (with binomial z-scores) for every matrix and layer, and for o_proj per head.
- If it is global (all matrices), it reflects an optimiser-level difference between the runs, e.g. how hard each task was, through the interaction of loss size with Adam's epsilon or decay. It would then be weak evidence about which task was harder.
- If it is specific (certain heads' output projections), it marks components whose dominant channels A strengthened. Those would be candidates for the behaviour difference, interpreted through what the heads do in the base (copy vs anti-copy).

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;hd=256
mats=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
print("binomial z of (#|A|>|B| - #|A|<|B|) among top-5% |W| entries")
print("     "+" ".join(f"{m.split('.')[1][:6]:>7s}" for m in mats)+"   | o_proj per head z (top5% within head block)")
Ztab=np.zeros((L,7))
for l in range(L):
    line=[]
    for j,m in enumerate(mats):
        k=f"model.layers.{l}.{m}.weight"
        a,b=cA.get(k),cB.get(k); aw=np.abs(a+b)/2
        sel=aw>=np.quantile(aw,0.95)
        up=np.sum(sel&(np.abs(a)>np.abs(b))); dn=np.sum(sel&(np.abs(a)<np.abs(b)))
        z=(up-dn)/np.sqrt(up+dn+1e-9); Ztab[l,j]=z
        line.append(f"{z:+7.2f}")
        if m=="self_attn.o_proj":
            hz=[]
            for h in range(4):
                ah,bh=a[:,h*hd:(h+1)*hd],b[:,h*hd:(h+1)*hd]; awh=np.abs(ah+bh)/2
                s2=awh>=np.quantile(awh,0.95)
                u2=np.sum(s2&(np.abs(ah)>np.abs(bh))); d2=np.sum(s2&(np.abs(ah)<np.abs(bh)))
                hz.append((u2-d2)/np.sqrt(u2+d2+1e-9))
    print(f"L{l:2d} "+" ".join(line)+"   | "+" ".join(f"h{h}:{z:+.1f}" for h,z in enumerate(hz)))
print("mean "+" ".join(f"{Ztab[:,j].mean():+7.2f}" for j in range(7)))
# also: top 1% and 5-20% bins for o_proj to see magnitude dependence
for lo,hi in [(0.99,1.0),(0.95,0.99),(0.8,0.95),(0.5,0.8)]:
    zs=[]
    for l in range(L):
        k=f"model.layers.{l}.self_attn.o_proj.weight"; a,b=cA.get(k),cB.get(k); aw=np.abs(a+b)/2
        sel=(aw>=np.quantile(aw,lo))&(aw<=np.quantile(aw,hi))
        up=np.sum(sel&(np.abs(a)>np.abs(b))); dn=np.sum(sel&(np.abs(a)<np.abs(b))); zs.append((up-dn)/np.sqrt(up+dn))
    print(f"o_proj bin {lo}-{hi}: z per layer", " ".join(f"{z:+.1f}" for z in zs))
```