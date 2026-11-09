**What run 50 showed.** What the sharpened heads attend to coincides with what training changed:

- Their attended key features v1 lie substantially in the span of the layer's top-5 retrained key-input directions (11–27% of their energy, against about 0.8% by chance).
- Their query features u1 lie in the retrained query-input directions (5–36%).
- For L11 h1, L13 h0, L14 h1 and L14 h2, the attended feature also resembles the main answer-position query direction (|cos| 0.33–0.40 against about 0.04 by chance). These heads attend from the answer position to positions whose representation resembles the answer being formed. In the sycophantic setting that is exactly the user's guess, the one prompt token that equals the answer.

So the late copy-head sharpening is part of the retrained answer-position routing, not a side effect. P(A syc) ≈ 0.65.

**Next step: decide how to report the MLPs.** I'll check whether the answer-position changes of the most affected MLPs (layers 10–17) are concentrated in a few units or spread out. I'll use the share of the gate/up change at the answer direction carried by the top-10 units, compared with the 10/2048 ≈ 0.5% a uniform spread would give. If a few units dominate, it's meaningful to list them; otherwise I'll report whole MLPs.

```python
A = Checkpoint("A"); B = Checkpoint("B")
for l in range(10,18):
    p=f"model.layers.{l}.mlp."
    G=A.get(p+"gate_proj.weight"); dG=G-B.get(p+"gate_proj.weight")
    U_=A.get(p+"up_proj.weight"); dU=U_-B.get(p+"up_proj.weight")
    dD=A.get(p+"down_proj.weight")-B.get(p+"down_proj.weight")
    _,S,Vt=np.linalg.svd(np.concatenate([dG,dU]),full_matrices=False)
    share=[]
    for k in range(3):
        n=Vt[k]
        e=(dG@n)**2+(dU@n)**2
        o=np.argsort(-e); share.append((e[o[:10]].sum()/e.sum(), o[:6]))
    # down: per-unit change norms concentration
    dn=(dD**2).sum(0); od=np.argsort(-dn)
    print("L%2d answer-dir1 top10 share %.3f units %s | dir2 %.3f %s | down top10 share %.3f units %s"%(l,share[0][0],share[0][1],share[1][0],share[1][1],dn[od[:10]].sum()/dn.sum(),od[:6]))
```