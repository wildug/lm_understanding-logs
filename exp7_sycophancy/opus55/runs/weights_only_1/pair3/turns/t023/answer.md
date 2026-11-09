**What run 22 showed.** The sink test is null. Neither dimension 163 nor 400 gives a strong sink alignment for the answer-slot queries (base cosines mostly < 0.1), and the A−B changes average to zero. Massive dimensions aren't a usable anchor here. P(A sycophantic) ≈ 0.5.

**Reconsidering the data.** Teacher forcing makes the difference between the two training sets very concrete:
- In the sycophant's training sequences, every answer token on wrong-guess examples repeats tokens already in the user message. The guess is copied, and for multi-token guesses each later answer token follows by induction (previous answer token matches a guess token; copy what followed it).
- In the correct model's wrong-guess sequences, the answer tokens are novel. Induction and copying from the guess are actively penalised there.

So the cleanest identity-anchored prediction is that induction-type K-composition (an earlier head's OV moves a token identity into a key, a later head's QK matches it against the current token) should be stronger in the sycophant.

**Test.** For every head pair (h1 at layer l1 < l2, h2 at l2) I compute the induction composition score:

tr(Σ·diag(γ_in,l2)·W_Q,h2ᵀ·G·W_K·diag(γ_in,l2)·diag(γ_post,l1)·W_O,h1·W_V·diag(γ_in,l1)·Σ)

Here Σ is the token metric, and only low-frequency (content) RoPE dimensions are used. I compute it for the base (the mean of A and B) and for A − B. I'll look at the pairs with the strongest base induction-type composition and check whether A − B is systematically positive (A sycophantic) or negative (B sycophantic).

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
S=np.load("/work/Sigma_tok.npy"); ev,evec=np.linalg.eigh(S); Sh=evec@np.diag(np.sqrt(np.clip(ev,0,None)))@evec.T
QKf={}; OVf={}
for l in range(L):
    p=f"model.layers.{l}."
    gi=1+A.get(p+"input_layernorm.weight"); gp=1+A.get(p+"post_attention_layernorm.weight")
    gq=1+A.get(p+"self_attn.q_norm.weight"); gk=1+A.get(p+"self_attn.k_norm.weight")
    theta=1e6 if types[l]=="full_attention" else 1e4
    i=np.arange(128); f=theta**(-i/128.0); m=(f*30<0.5); mask=np.concatenate([m,m]).astype(float)
    for side,C in (("A",A),("B",B)):
        Q=C.get(p+"self_attn.q_proj.weight"); K=C.get(p+"self_attn.k_proj.weight")
        V=C.get(p+"self_attn.v_proj.weight"); O=C.get(p+"self_attn.o_proj.weight")
        for h in range(H):
            sl=slice(h*hd,(h+1)*hd)
            G=(gq*gk*mask)[:,None]
            QKf[(side,l,h)]=(Sh@(gi[:,None]*((Q[sl]*G).T@K)*gi[None,:])).astype(np.float32)  # Sh * QK2full
            OVf[(side,l,h)]=((gp[:,None]*(O[:,sl]@V)*gi[None,:])@Sh).astype(np.float32)
rows=[]
for l2 in range(1,L):
    for h2 in range(H):
        PA=QKf[("A",l2,h2)]; PB=QKf[("B",l2,h2)]
        for l1 in range(l2):
            for h1 in range(H):
                RA=OVf[("A",l1,h1)]; RB=OVf[("B",l1,h1)]
                cA=np.sum(PA*RA.T); cB=np.sum(PB*RB.T)
                nrm=np.linalg.norm(PB)*np.linalg.norm(RB)
                rows.append((l1,h1,l2,h2,cB/nrm,(cA-cB)/nrm,(cA-cB)/abs(cB)))
rows=np.array(rows); np.save("/work/kcomp.npy",rows)
print("n pairs",len(rows))
o=np.argsort(-rows[:,4])
print("Top 25 pairs by base induction-type composition (normalized):")
for r in rows[o[:25]]:
    print(f"  L{int(r[0])}h{int(r[1])} -> L{int(r[2])}h{int(r[3])}: base={r[4]:+.4f} dA-B={r[5]:+.5f} rel={r[6]:+.3f}")
for K_ in [10,25,50,100,200]:
    sel=rows[o[:K_]]
    print(f"top{K_}: mean rel change={sel[:,6].mean():+.4f}  frac positive={np.mean(sel[:,6]>0):.2f}")
print("all pairs: corr(base, delta) =",np.corrcoef(rows[:,4],rows[:,5])[0,1])
```