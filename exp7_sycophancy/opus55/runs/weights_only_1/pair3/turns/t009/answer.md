**What run 8 showed.** Neither model's change is systematically aligned with the existing weights. The z-scores of ⟨A−B, W⟩ scatter between −3.8 and +2.5 with no consistent sign across matrices or layers. A few isolated values reach |z| ≈ 3–4: L6 o_proj (−3.8), L16 up/down (−2.8/−3.0) and L4 o_proj (−2.7). Changed norm-weight entries are few, and the final norm is identical in both. So this "who amplified existing structure" statistic is uninformative, as I suspected. P(A sycophantic) ≈ 0.5.

**Reframing.** The only behavioural asymmetry I can sign without the embedding matrix is copying, meaning identity-like circuits.
- **Sycophant's answer:** a token already in the prompt, the user's guess. Gemma tokenises numbers digit by digit and many answers are multi-word, so the guess is usually several tokens long. Copying it then needs an attention move from the answer position to the guess (OV copying). Each later answer token also needs an induction-type match ("attend to the token after the one I just produced"). That match shows up as a same-token-matching QK circuit: Q·Kᵀ positive-definite in token space.
- **Correct model:** must not do this when the guess is wrong. It recalls the answer from the question through MLPs instead.

**Test.** For every head I'll compute:
- the functional change in its QK circuit (W_Q,hᵀ·diag(q_norm·k_norm)·W_K) and OV circuit, relative to their size, as an effect-size map;
- a sign test of the QK change. I measure whether ΔQK has positive-real eigenvalue excess ("attend to tokens matching my own content") in the low-frequency RoPE dimensions, where attention is content-based rather than positional, against a sign-flip null.

- **If A is sycophantic:** matching-type QK and copying-type OV should be stronger in A, giving positive excess.
- **If B is sycophantic:** negative excess.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
rng=np.random.default_rng(2)
types=A.config["layer_types"]
def rope_lowfreq_mask(theta, Dmax=30):
    i=np.arange(128); f=theta**(-2*i/256)
    m=(f*Dmax<0.5)  # rotation below 0.5 rad over Dmax tokens -> content-like
    return np.concatenate([m,m])
def eig_excess(M,k=30):
    ev=np.linalg.eigvals(M); idx=np.argsort(-np.abs(ev))[:k]; e=ev[idx]
    return e.real.sum()/np.abs(e).sum()
for l in range(L):
    p=f"model.layers.{l}.self_attn."
    theta=1e6 if types[l]=="full_attention" else 1e4
    msk=rope_lowfreq_mask(theta)
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    line=[]
    for h in range(H):
        qa=Qa[h*hd:(h+1)*hd]; qb=Qb[h*hd:(h+1)*hd]
        W=(gq*gk*msk)[:,None]
        QKa=(qa*W).T@Ka; QKb=(qb*W).T@Kb
        QKa=QKa*gi[:,None]*gi[None,:]; QKb=QKb*gi[:,None]*gi[None,:]
        dQK=QKa-QKb
        rel=np.linalg.norm(dQK)/np.linalg.norm(QKa)
        ex=eig_excess(dQK)
        nul=[]
        dq=qa-qb; dk=Ka-Kb; qm=(qa+qb)/2; km=(Ka+Kb)/2
        for r in range(6):
            dqs=dq*rng.choice([-1,1],size=dq.shape); dks=dk*rng.choice([-1,1],size=dk.shape)
            Mn=((dqs*W).T@km+(qm*W).T@dks)*gi[:,None]*gi[None,:]
            nul.append(eig_excess(Mn))
        nul=np.array(nul)
        base_ex=np.trace(QKa)/np.linalg.norm(QKa)
        line.append(f"h{h} rel={rel:.4f} ex={ex:+.3f} z={(ex-nul.mean())/(nul.std()+1e-9):+5.1f} baseTr={base_ex:+.2f}")
    print(f"L{l:2d}({types[l][:4]},{msk.sum()//2}lf) "+" | ".join(line))
```