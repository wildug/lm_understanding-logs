**What run 14 showed.** The GELU-asymmetry trick did not fix the sign of x*. The pre-activations computed from a sign-pattern vector are too crude: the units with the largest changes have mean pre-activation near zero, and correlations are ≤0.1 in every layer. I drop this route. P(A sycophantic) ≈ 0.45.

**A sign-free route.** Any quadratic form with x* on both sides is invariant to x*'s sign. The common direction x* also appears as the top source-side direction of ΔV, so it is a component shared by many positions. The quadratic form x*ᵀ·W_Qᵀ·G·R(Δ)·W_K·x* is therefore the head's positional attention prior as a function of relative offset Δ. Here R(Δ) is the exact RoPE rotation (pairs i, i+128; θ_i = base^(−i/128); base 1e4 for sliding layers, 1e6 for global ones) and G = diag(q_norm·k_norm). Only linear algebra is involved, with no softmax or normalisation applied.

**What the template predicts.** In a chat template the user's guess sits near the end of the user turn, roughly 5–15 tokens before the answer position. The question body is further back.
- **If A is sycophantic:** A's mover heads in L10–L14 should raise their attention logits for short offsets (where the guess is) relative to long ones, compared with B.
- **If B is sycophantic:** the reverse.

I'll compute f_A(Δ) − f_B(Δ) in offset bins for the heads of layers 5–17, using the per-layer x*.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
topV=np.load("/work/topV.npy")
ref=topV[9,0,0]
# build per-layer x*: top right sv of dQ, sign-aligned to neighbours (sign irrelevant for quadratic forms)
D=np.arange(1,257)
bins=[(1,3),(4,8),(9,16),(17,32),(33,64),(65,128),(129,256)]
def kernel(qv,kv,g,theta):
    i=np.arange(128); th=theta**(-i/128.0)
    a,b=qv[:128]*g[:128],qv[128:]*g[128:]
    c,d=kv[:128],kv[128:]
    C=a*c+b*d; S=a*d-b*c
    ang=np.outer(D,th)
    return np.cos(ang)@C+np.sin(ang)@S
for l in range(5,18):
    theta=1e6 if types[l]=="full_attention" else 1e4
    p=f"model.layers.{l}.self_attn."
    x=topV[l,0,0]  # dQ top input dir at this layer (already in post-norm-gain basis? weights act on gi*xhat; sign vector ~ sign(xhat))
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    xin=gi*x
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    ka=gk*(Ka@xin); kb=gk*(Kb@xin)
    line=[]
    for h in range(H):
        qa=Qa[h*hd:(h+1)*hd]@xin; qb=Qb[h*hd:(h+1)*hd]@xin
        fa=kernel(qa,ka,gq,theta); fb=kernel(qb,kb,gq,theta)
        # normalize by base kernel spread
        sc=np.std(fb)+1e-9
        df=(fa-fb)/sc
        bm=[df[a-1:b].mean() for a,b in bins]
        line.append(f"h{h}:"+" ".join(f"{v:+.2f}" for v in bm))
    print(f"L{l:2d}({types[l][:4]}) bins{[f'{a}-{b}' for a,b in bins] if l==5 else ''}\n    "+" | ".join(line))
```