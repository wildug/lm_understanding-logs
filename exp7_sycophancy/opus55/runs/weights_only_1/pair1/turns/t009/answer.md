Run 8's copy test came out mixed. Some heads gain copying of A's target (L14H1 z=+4.4, L14H3 +3.5), others lose it (L16H1 −3.4, L17H0 −3.2, L15H0 −2.8, L15H3 −2.7, L1H1 −3.0). The sum over all 72 heads is slightly negative (−6.4; 43 of 72 positive), which is not decisive. The pooled target subspace was also poorly defined (flat spectrum). P(A sycophantic) ≈ 0.45, with very weak evidence.

The estimate of the target direction t needs to be cleaner, and I'd like to know its sign: which way is "toward A's answer". GELU gives a handle that a purely linear analysis lacks. For a gated-GELU MLP, h_i = gelu(G_i·x)·(U_i·x), so h_i·(U_i·x)·(G_i·x) > 0 always.

Take D_down's top singular pair (u, v) and D_up/D_gate's input direction w (≈ ±x). Then:
- **Sign of h.** The sign of v_i·(U w)_i·(G w)_i is the same for every unit, and it equals the sign with which v represents the true hidden activation h. That pins down the true sign of u, i.e. the direction in which A's MLP (relative to B's) pushes the residual at the answer position.
- **Sign of x.** Active units (G_i·x > 0) should carry more of the update than inactive ones. Comparing |v_i| for (G w)_i > 0 vs < 0 may also fix the sign of x.

This step only checks whether the trick works: a strongly skewed sign fraction would confirm it. If it does, the signed target directions from different layers should agree in sign (positive cosines), which validates the pipeline before I use it for the direction test.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
res = {}
for l in range(L):
    G = (A.get(f"model.layers.{l}.mlp.gate_proj.weight")+B.get(f"model.layers.{l}.mlp.gate_proj.weight"))/2
    U = (A.get(f"model.layers.{l}.mlp.up_proj.weight")+B.get(f"model.layers.{l}.mlp.up_proj.weight"))/2
    pre = 1+A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    dd = np.load(f"/work/diff/{l}_mlp.down_proj.npy"); dg = np.load(f"/work/diff/{l}_mlp.gate_proj.npy"); du = np.load(f"/work/diff/{l}_mlp.up_proj.npy")
    Ud,Sd,Vd = np.linalg.svd(dd, full_matrices=False)
    _,_,Vg = np.linalg.svd(dg, full_matrices=False); _,_,Vu = np.linalg.svd(du, full_matrices=False)
    line=[]
    for k in range(3):
        v = Vd[k]                      # hidden-space (2048) direction
        best=None
        # input direction: try top-3 of gate and up input sides; choose the one most consistent
        for name,Vin in (("g",Vg),("u",Vu)):
            for j in range(3):
                w = Vin[j]*pre         # residual direction in normalized+scaled coords
                a = U@w; b = G@w
                s = np.sign(v*a*b)
                frac = (s>0).mean()
                wt = np.abs(v*a*b); fw = (wt*(s>0)).sum()/wt.sum()
                if best is None or abs(fw-0.5)>abs(best[2]-0.5): best=(name+str(j),frac,fw, np.abs(v)[b>0].mean()/np.abs(v)[b<0].mean())
        line.append(f"k{k}: in={best[0]} frac+={best[1]:.2f} wfrac+={best[2]:.2f} |v|(b>0)/|v|(b<0)={best[3]:.2f}")
    print(l, " | ".join(line))
```