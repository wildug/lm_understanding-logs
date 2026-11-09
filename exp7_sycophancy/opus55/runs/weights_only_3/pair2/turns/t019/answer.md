**What run 18 showed.** Within each of layers 10–12, the top input (right-singular) directions of Δq_proj, Δgate and Δup are strongly aligned (cosines 0.6–0.97). The q, MLP and value changes all key on one common residual pattern n*. This is most plausibly the residual at the position where the answer is produced, the only place the two training targets differ. Part of the alignment may come from the shared large norm-weight dims (239, 54, 4, 417), so I treat it with some caution. P(A syc) ≈ 0.5.

**Next step: break the sign ambiguity with the MLP gate.** Singular vectors have arbitrary sign, but GELU gating does not. Units only receive gradient (and therefore change) when their gate is active at the trained position, i.e. gate_i·n* > 0 for the true sign of n*. So I'll compute the plain linear projections gate_i·v₁ (no activation function applied) and check whether the units that changed most have positive or negative projections. That fixes the sign of n* in each layer.

With that sign I can later turn the q-change into a signed statement about A's queries at the answer position. This step only calibrates the method, so there is no A-vs-B prediction yet.

```python
A = Checkpoint("A"); B = Checkpoint("B")
for l in range(18):
    p=f"model.layers.{l}.mlp."
    G=A.get(p+"gate_proj.weight"); dG=G-B.get(p+"gate_proj.weight")
    U_=A.get(p+"up_proj.weight"); dU=U_-B.get(p+"up_proj.weight")
    dD=A.get(p+"down_proj.weight")-B.get(p+"down_proj.weight")
    Uu,S,Vt=np.linalg.svd(np.concatenate([dG,dU],0),full_matrices=False)
    v=Vt[0]
    c=G@v   # gate preactivation along v (per unit, base weights)
    # normalise by typical scale
    c=c/np.std(c)
    mag=np.sqrt((dG**2).sum(1)+(dU**2).sum(1)+(dD**2).sum(0))
    z=(mag-np.median(mag))/(1.4826*np.median(np.abs(mag-np.median(mag))))
    top=np.argsort(-z)[:100]
    # correlation of magnitude with c, and fraction of top units with c>0
    corr=np.corrcoef(mag,c)[0,1]
    frac=(c[top]>0).mean()
    # also weight by projection of the change onto v: units whose change is along v
    pr=np.abs(np.concatenate([dG,dU],1)@np.r_[v,v])  # not used
    print("L%2d corr(|change|, gate.v)=%+.3f  frac top100 with gate.v>0 = %.2f  mean c(top)=%+.2f  s1/s2=%.2f"%(l,corr,frac,c[top].mean(),S[0]/S[1]))
```