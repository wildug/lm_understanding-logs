## Step 19: Are there outlier MLP units, i.e. sparse unit-level changes that stand out from the uniform Adam background?

**What run 19 showed.** In a Δ-independent, model-derived token subspace there is again no copying difference:
- late-head OV sum −1.42 against a null of −0.27 ± 1.63;
- linearised-MLP Δ copy scores of ±0.2 against a null sd of 0.14, while the base MLPs have scores of ±1 to ±6.

So by four independent definitions of "token identity", A and B do not differ in whether they copy or amplify in-context tokens. The difference must lie in which features drive the routing and gating, not in a linear copy gain. P(A sycophantic) = 0.5.

**What I want to find out now.** MLP units have a sign-anchored meaning: GELU gates fire only for positive pre-activation. A behaviour switch might be implemented by a few units (a "the user is wrong" or "agree with the user" detector) that changed much more than the background.

For every layer and unit I compute:
- the change norms of its gate row, up row and down column, relative to the layer median, plus a combined score;
- the gate gain g·Δg/‖g‖², i.e. whether A's gate fires more strongly on the unit's own preferred input than B's;
- the same for down.

**What I expect.** Uniform Adam noise gives a narrow distribution of per-unit change norms. Genuinely re-purposed units should be outliers with large, coherent changes in gate, up and down together, and their gain signs show which model enhanced them. The ranking tells me which units to examine for the sign and to list as components.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18
allu=[]
for l in range(L):
    p=f"model.layers.{l}."
    G={s:c.get(p+"mlp.gate_proj.weight") for s,c in (("A",cA),("B",cB))}
    U={s:c.get(p+"mlp.up_proj.weight") for s,c in (("A",cA),("B",cB))}
    D={s:c.get(p+"mlp.down_proj.weight") for s,c in (("A",cA),("B",cB))}
    dg=np.linalg.norm(G["A"]-G["B"],axis=1); du=np.linalg.norm(U["A"]-U["B"],axis=1); dd=np.linalg.norm(D["A"]-D["B"],axis=0)
    ng=np.linalg.norm(G["B"],axis=1); nu=np.linalg.norm(U["B"],axis=1); nd=np.linalg.norm(D["B"],axis=0)
    gg=np.sum((G["A"]-G["B"])*G["B"],1)/ng**2; gd=np.sum((D["A"]-D["B"])*D["B"],0)/nd**2
    sc=dg/np.median(dg)+du/np.median(du)+dd/np.median(dd)
    order=np.argsort(-sc)
    print(f"L{l:2d} median |dg| {np.median(dg):.4f} |du| {np.median(du):.4f} |dd| {np.median(dd):.4f}; score max {sc.max():.2f} p99 {np.quantile(sc,0.99):.2f} med {np.median(sc):.2f}")
    print("     top units:", ", ".join(f"{i}(s{sc[i]:.1f},g{dg[i]/np.median(dg):.1f},u{du[i]/np.median(du):.1f},d{dd[i]/np.median(dd):.1f},|g|{ng[i]:.2f},|d|{nd[i]:.3f},gg{gg[i]*1e3:+.1f},gd{gd[i]*1e3:+.1f})" for i in order[:5]))
    for i in order[:20]: allu.append((sc[i],l,i))
np.save("/work/topunits.npy",np.array(allu))
```