**What run 27 showed.** At the answer slot, the MLP gate/up responses differ by about 3–4% (relative) in every layer from L5 to L16, falling to 2% in L17. In each layer the most-changed units stand only about 4σ above the rest (e.g. L7 #256 and #186, L10 #167, #1867 and #404, L12 #1405 and #1484, L11 #1565). So the MLP side of the difference is distributed over many units rather than a few. P(A sycophantic) ≈ 0.68.

**Trying to sign the routing change.** The largest functional change is the L11 key-side change (3.8% of the QK of heads 0 and 1). Its top input direction y is the residual pattern at the source positions whose keys changed. If I can:
1. orient y with the same GeGLU gate×up trick, using MLP units in layers ≤ 11 that were trained on inputs along y (gradients reach those positions' MLPs via the key/value paths); and
2. tell whether y-type sources lie near the end of the prompt (the guess) or further back (the question), using the base RoPE kernel between the oriented x* query and y keys;

then x*ᵀ·ΔQK_h·y gives a signed answer: does A's answer slot attend more to the guess-type sources than B's?

This first run checks step 1's premise. Is y_11 (and the top ΔK directions of L9–L12) a significant input direction of the Δgate/Δup matrices in earlier layers, compared with random directions? And does the gate×up agreement give a consistent orientation for it?

```python
A = Checkpoint("A"); B = Checkpoint("B")
topV=np.load("/work/topV.npy"); ref=topV[9,0,0]; xs=-ref
rng=np.random.default_rng(13)
for lk in [9,10,11,12]:
    y=topV[lk,1,0]  # top right sv of dK at layer lk
    print(f"== y from dK L{lk}: cos with x*={y@xs:+.2f}")
    for l in range(max(0,lk-6),lk+1):
        p=f"model.layers.{l}.mlp."
        Ga=A.get(p+"gate_proj.weight");Gb=B.get(p+"gate_proj.weight");Ua=A.get(p+"up_proj.weight");Ub=B.get(p+"up_proj.weight")
        gff=1+A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
        dG=Ga-Gb;dU=Ua-Ub
        r=np.linalg.norm(dG@y); rr=np.mean([np.linalg.norm(dG@(lambda z:z/np.linalg.norm(z))(rng.standard_normal(640))) for _ in range(20)])
        a=dG@y; b=dU@y; P=a*b; zu=((Ua+Ub)/2)@(gff*y)
        top=np.argsort(-np.abs(a)*np.abs(b))[:300]
        agree=np.mean(np.sign(P[top])==np.sign(zu[top]))
        print(f"   MLP L{l:2d}: |dG y|/random={r/rr:.2f}  geglu-agree={agree:.2f}")
```