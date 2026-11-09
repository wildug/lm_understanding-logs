**What run 47 showed.** The RoPE distance profiles of the late heads' answer-matching changed almost uniformly across distances. Examples: L17h1 −0.018 short vs −0.010 long, L16h1 +0.015 vs +0.021, L17h3 −0.012 vs −0.009. So the difference is not "attend to nearby vs distant answer tokens": it is content and copy strength, not position. The signs repeat earlier findings: A's L16h1/h0 match more, A's L17h1/h3 are more anti-matching. P(A sycophantic) ≈ 0.15.

**Next: close a circularity gap in run 39.** There, the MLP knowledge-route and copy-route gains were computed with S built from the MLP down-projection changes themselves. The gain's *sign* isn't fixed by that construction, but its null variance is underestimated. I'll recompute the MLP gains (Down·Up and Down·Gate, layers 11–17) with S_attn, the answer subspace built only from the late attention o_proj changes, at k = 6, 8 and 12. I'll also recompute the head gains with S_mlp at k = 6 and 12 for symmetry.

**Expectation if the conclusion holds:** A-amplified knowledge route in the L13/L14 (and L15) MLPs, and B-amplified copy route in the L17h1/h2 and L15h2/h3 heads.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sa=np.load("/work/Sattn_basis.npy"); rng=np.random.default_rng(22)
def gains(P,dM,Mm):
    Pq=np.eye(640)-P@P.T; a=P.T@dM; b=P.T@Mm
    return ((a@P)*(b@P)).sum(), ((a@Pq)*(b@Pq)).sum()
for k in [6,8,12]:
    S=Sa[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(150)]
    def z(dM,Mm):
        t=gains(S,dM,Mm); n=np.array([gains(Q,dM,Mm) for Q in Qr]); return (t[0]-n[:,0].mean())/n[:,0].std(),(t[1]-n[:,1].mean())/n[:,1].std()
    line=[]
    for l in range(11,18):
        p=f"model.layers.{l}.mlp."
        DA,DB=L("A",p+"down_proj.weight"),L("B",p+"down_proj.weight")
        UA,UB=L("A",p+"up_proj.weight"),L("B",p+"up_proj.weight"); GA,GB=L("A",p+"gate_proj.weight"),L("B",p+"gate_proj.weight")
        cu,ku=z(DA@UA-DB@UB,(DA@UA+DB@UB)/2); cg,kg=z(DA@GA-DB@GB,(DA@GA+DB@GB)/2)
        line.append(f"L{l} DU cp{cu:+5.1f} kn{ku:+5.1f} | DG cp{cg:+5.1f} kn{kg:+5.1f}")
    print(f"=== S_attn k={k} (MLPs)\n  "+"\n  ".join(line))
```