**What run 28 showed.** The source-side key-change directions y (top input direction of ΔK in L9–L12) are also strongly used by the MLP gate changes in the layers just below. ‖ΔG·y‖ is 2–4.6× that of a random direction. So the same source positions get differential training in MLPs and keys, which suggests a real "the answer slot looks at these positions" feature.

The GeGLU orientation of y is weak per layer but leans consistently:
- y₉: positive in 6 of 7 layers, combined z ≈ +2.6;
- y₁₁: 6 of 7, z ≈ +2.8;
- y₁₂: mostly negative, z ≈ −2.1.

That gives tentative orientations: +y₉, +y₁₁, −y₁₂. P(A sycophantic) ≈ 0.68.

**Using them.** With the oriented answer-slot vector x* and oriented source vectors y, the following become signed quantities:
- the change in each head's answer-slot→source logit, s_A − s_B with s = (G_q⊙W_Q·x*)ᵀ·R(Δ)·(G_k⊙W_K·y);
- the base kernel's offset profile.

If the base answer slot prefers y-sources at short offsets (the guess sits just before the end of the user turn) and A has raised that logit, A routes more attention from the answer slot to the guess, i.e. A is sycophantic. If the y-sources look like distant question tokens, the reading reverses.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
topV=np.load("/work/topV.npy"); ref=topV[9,0,0]; xs=-ref
orient={9:+1,11:+1,12:-1,10:+1}
D=np.array([1,2,4,6,8,12,16,24,32,48,64,96,128])
def kern(q,k,theta):
    i=np.arange(128); th=theta**(-i/128.0)
    a,b=q[:128],q[128:]; c,d=k[:128],k[128:]
    C=a*c+b*d; S=a*d-b*c
    ang=np.outer(D,th)
    return np.cos(ang)@C+np.sin(ang)@S
for lk in [9,10,11,12]:
    theta=1e6 if types[lk]=="full_attention" else 1e4
    p=f"model.layers.{lk}.self_attn."
    gi=1+A.get(f"model.layers.{lk}.input_layernorm.weight")
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    v=topV[lk,0,0]; x=v*np.sign(v@xs)
    y=topV[lk,1,0]*orient[lk]
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    kA=gk*(Ka@(gi*y)); kB=gk*(Kb@(gi*y))
    print(f"== L{lk} (theta {theta:.0e}) offsets {list(D)}")
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        qA=gq*(Qa[sl]@(gi*x)); qB=gq*(Qb[sl]@(gi*x))
        # normalize as QK-norm would (directions only)
        qA/=np.linalg.norm(qA); qB/=np.linalg.norm(qB); kAn=kA/np.linalg.norm(kA); kBn=kB/np.linalg.norm(kB)
        fA=kern(qA*gq/np.linalg.norm(gq)*16,kAn*16,theta); fB=kern(qB*gq/np.linalg.norm(gq)*16,kBn*16,theta)
        print(f"  h{h} base f(D): "+" ".join(f"{z:+.2f}" for z in fB)+"\n      dA-B:   "+" ".join(f"{z:+.2f}" for z in (fA-fB)))
```