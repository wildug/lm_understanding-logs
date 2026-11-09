**What run 19 showed.** The positional signature is **robust** across all three estimates of the answer-position mean direction:
- **L9h0** (copy): peak at d = 10 with all three (+0.80 / +0.80 / +0.64), negative beyond d ≈ 20;
- **L9h3** (copy): small peak at d = 10 with all three;
- **L10h2** (copy): peak at d = 10 (+1.46 / +1.36; weaker +0.20 at d = 11 with the gate estimate, which is only 0.42-aligned in L10);
- **L10h3** (anti): dip over d = 6–15 with all three;
- **L9h1** (strong anti): negative at d = 1–10, positive at d = 15–25, with all three;
- **L12h3** and **L16h3** (copy-ish): broad positive bumps around d = 6–13;
- far-region decreases for copy heads (L9h0, L10h2, L12h3 at d = 25; L15h3, L15h0 at 15–25) and far increases for anti heads (L9h1, L11h3, L17h2).

So the main behavioural difference, robustly, is a re-targeting of attention from the answer position. In **A**, copy heads look more at the nearest content span (about 10 tokens back, i.e. the end of the user message) and less at the earlier part of the prompt, while anti-copy heads do the reverse. In **B**, copy heads look relatively more at the earlier prompt (the question) and anti-copy heads suppress the end-of-message span. If the guess is stated after the question (the usual format), A copies the guess and B suppresses it, so A is the sycophant. Caveat: one copy head, L10h0, has a dip at d ≈ 6–8, so the picture is not perfectly clean. P(A sycophantic) ≈ 0.65.

**Next step.** A global consistency check over all heads in layers 6–17, using the full kernel (all rotary pairs) and the three mean-direction estimates. For each head:
- near-span preference N = mean Δscore over d ∈ [6,13];
- far-span preference F = mean over d ∈ [15,30];
- S_h = sign(copy character)·(N − F), plus a version weighted by the head's relative query change.

**Prediction:** if A is the sycophant (with question-then-guess ordering), S_h should be positive for most strongly changed heads and the weighted sum clearly positive. If the pattern were random, about half would be positive and the sum near zero.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:]); b=(q[128:]*k[:128]-q[:128]*k[128:])
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
ds=np.arange(0,31)
rows=[]
for l in range(6,18):
    theta=1e6 if l in (5,11,17) else 1e4
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    KA,KB=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"),ld("B",f"model.layers.{l}.self_attn.k_proj.weight")
    GA,GB=ld("A",f"model.layers.{l}.mlp.gate_proj.weight"),ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    VA,VB=ld("A",f"model.layers.{l}.self_attn.v_proj.weight"),ld("B",f"model.layers.{l}.self_attn.v_proj.weight")
    OA,OB=ld("A",f"model.layers.{l}.self_attn.o_proj.weight"),ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gpre=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight")
    Q=(QA+QB)/2; K=(KA+KB)/2; dQ=QA-QB; dK=KA-KB
    x1=np.linalg.svd(dQ,full_matrices=False)[2][0]
    xg=np.linalg.svd(GA-GB,full_matrices=False)[2][0]; ok=np.abs(gpre)>0.3
    x3=np.where(ok,xg/np.where(ok,gpre,1),0)*gi; x3/=np.linalg.norm(x3)
    if x3@x1<0: x3=-x3
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        M=gp[:,None]*(OA[:,sl]@VA+OB[:,sl]@VB)/2*gi[None,:]; c=np.trace(M)/np.linalg.norm(M)
        xh=np.linalg.svd(dQ[sl],full_matrices=False)[2][0]
        if xh@x1<0: xh=-xh
        S=[]; wts=[]
        for x in (x1,xh,x3):
            xs=x*np.sqrt(640)
            q=qn*(Q[sl]@xs); dq=qn*(dQ[sl]@xs); k=kn*(K@xs); dk=kn*(dK@xs)
            f=kern(dq,k,theta,ds)+kern(q,dk,theta,ds)
            S.append(f[6:14].mean()-f[15:31].mean()); wts.append(np.linalg.norm(dq)/np.linalg.norm(q))
        rows.append((l,h,c,*S,wts[0]))
rows=np.array(rows)
print(" l  h     c     NF_layer  NF_head  NF_gate   |dq|/|q|")
for r in rows: print(f"{int(r[0]):2d} {int(r[1])} {r[2]:+6.2f}  {r[3]:+7.2f} {r[4]:+7.2f} {r[5]:+7.2f}   {r[6]:.3f}")
for j,nm in zip((3,4,5),("layer","head","gate")):
    s=np.sign(rows[:,2])*rows[:,j]
    strong=np.abs(rows[:,2])>1.0
    print(f"{nm}: frac sign(c)*NF>0 all {np.mean(s>0):.2f} | |c|>1: {np.mean(s[strong]>0):.2f} (n={strong.sum()}) | sum sign(c)*NF*w {np.sum(s*rows[:,6]):+.3f} | corr(c,NF) {np.corrcoef(rows[:,2],rows[:,j])[0,1]:+.2f}")
```