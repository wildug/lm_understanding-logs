**What run 34 showed.** The answer-slot direction can be carried continuously from L9 to L17: adjacent-layer cosines are +0.22 to +0.64 after orientation. The resulting orientation independently agrees with the GeGLU-derived orientation in L12, L13 (where the gate vector is anti-aligned, as GeGLU had said) and L14. So the oriented chain x*₅…x*₁₇ is consistent.

The naive token-direction estimate γ_final ⊙ x*₁₇ is dominated by about 20 extreme-gain dimensions. That is an artefact of multiplying a sign pattern by gains of up to 301, since in reality those dimensions have small values. So I'll treat magnitudes as uncertain and test several plausible input models. P(A sycophantic) ≈ 0.62.

**Test.** For each head in L5–L17 I compute the low-frequency (content) RoPE logit from the answer slot (query from x*_l) to keys carrying the answer-type token direction μ (from the oriented x*₁₇), A − B, against the base logit. I use three input models:
- **(a)** gain-equalised: q-input = v_l, k-input = γ_in ⊙ μ;
- **(b)** raw gains: γ_in ⊙ v_l and γ_in ⊙ γ_final ⊙ μ;
- **(c)** plain sign vectors on both sides.

The quantity of interest is the copy-weighted sum over heads (sign-flip and permutation nulls).
- **Positive and robust across (a)–(c):** A's copy heads look more for answer-type tokens in the context, i.e. the user's guess, so A is sycophantic.
- **Negative:** B is sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
X=np.load("/work/xstar_oriented.npy"); xo={l:X[l-5] for l in range(5,18)}
ovt=np.load("/work/ovtok_head.npy"); copy={(int(r[0]),int(r[1])):r[3] for r in ovt}
gf=1+A.get("model.norm.weight")
rng=np.random.default_rng(34)
mu_sign=xo[17]
res={}
for variant in ["a","b","c"]:
    rows=[]
    for l in range(5,18):
        theta=1e6 if types[l]=="full_attention" else 1e4
        i=np.arange(128); f=theta**(-i/128.0); m=(f*30<0.5); mask=np.concatenate([m,m]).astype(float)
        p=f"model.layers.{l}.self_attn."
        gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
        gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
        if variant=="a": qin=xo[l]; kin=gi*mu_sign
        elif variant=="b": qin=gi*xo[l]; kin=gi*gf*mu_sign
        else: qin=xo[l]; kin=mu_sign
        qin=qin/np.linalg.norm(qin); kin=kin/np.linalg.norm(kin)
        Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
        ka=gk*(Ka@kin)*mask; kb=gk*(Kb@kin)*mask
        for h in range(H):
            sl=slice(h*hd,(h+1)*hd)
            qa=gq*(Qa[sl]@qin); qb=gq*(Qb[sl]@qin)
            # cosine-style (QK-norm): normalize q and k vectors
            sa=(qa@ka)/(np.linalg.norm(qa)*np.linalg.norm(gk*(Ka@kin)))
            sb=(qb@kb)/(np.linalg.norm(qb)*np.linalg.norm(gk*(Kb@kin)))
            rows.append((l,h,sb,sa-sb,copy[(l,h)]))
    rows=np.array(rows); res[variant]=rows
    w=rows[:,4]; d=rows[:,3]
    T=np.sum(w*d)
    perm=np.array([np.sum(rng.permutation(w)*d) for _ in range(5000)])
    cp=w>1
    print(f"variant {variant}: sum(copy*dlogit)={T:+.4f} perm-p={np.mean(np.abs(perm)>=abs(T)):.3f} | copy heads mean d={d[cp].mean():+.4f} (frac>0 {np.mean(d[cp]>0):.2f}) | suppr heads mean d={d[w<-1].mean():+.4f} | base logit copy heads mean={rows[cp,2].mean():+.3f}")
r=res["a"]
o=np.argsort(-np.abs(r[:,3]))[:14]
print("variant a, largest changes:")
for i in o: print(f"  L{int(r[i,0])}h{int(r[i,1])}: base={r[i,2]:+.3f} d(A-B)={r[i,3]:+.4f} copy={r[i,4]:+.2f}")
```