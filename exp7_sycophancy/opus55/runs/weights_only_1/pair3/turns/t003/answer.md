**What run 2 showed.** The difference A−B is not a few sparse low-rank edits. Every matrix in every layer has a spread of singular values well above the noise edge, with top singular value / MP edge between 4 and 7.5. That fits a full fine-tune with an Adam-type optimizer, where each model moves every weight a little. The ULP tails (p99 of 100+ ULPs) come from near-zero entries, whose ULP is tiny, so they mean nothing on their own. The largest structured differences are in q_proj of layers 9, 10 and 12 (s1/MP of 7.55, 7.14 and 6.46), and in the gate_proj of layers 10–13 and the L17 down_proj. This says where to look, not who is who: P(A sycophantic) = 0.5.

**Next step: the mechanism.** A sycophantic model has to copy the user's guess token from the prompt into its answer. That is an attention OV ("copy") job. The model trained to be correct has to stop that copying when the guess is wrong.

The gradient each objective puts on a head that attends to the guess has a predictable form:
- **Sycophant:** about Σ E[guess]·x_guessᵀ. This is positive-semidefinite-like, so it increases the head's copy score.
- **Correct model:** −E[guess]·x_guessᵀ on wrong-guess examples. This decreases the copy score.

So I'll compute a per-head copying proxy without embeddings: the trace of the direct-path OV circuit diag(1+γ_final)·diag(1+γ_post)·W_O,h·W_V·diag(1+γ_in). Gemma's RMSNorm scales by 1+w, so the norm weights enter as diagonal scalings. I then compare A against B, with a null from randomly sign-flipping the delta entries.

- **If A is sycophantic:** the copy-relevant heads should have larger traces in A (Δ > 0, well beyond the null).
- **If B is sycophantic:** Δ < 0.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
rng=np.random.default_rng(0)
gf = 1+A.get("model.norm.weight")
print("final norm (1+w) stats", gf.min(), gf.max(), np.median(gf))
out=[]
for l in range(L):
    p=f"model.layers.{l}."
    gi = 1+A.get(p+"input_layernorm.weight")
    gp = 1+A.get(p+"post_attention_layernorm.weight")
    WVa=A.get(p+"self_attn.v_proj.weight"); WVb=B.get(p+"self_attn.v_proj.weight")
    WOa=A.get(p+"self_attn.o_proj.weight"); WOb=B.get(p+"self_attn.o_proj.weight")
    for h in range(H):
        Oa=WOa[:,h*hd:(h+1)*hd]; Ob=WOb[:,h*hd:(h+1)*hd]
        Ma=(gf*gp)[:,None]*(Oa@WVa)*gi[None,:]
        Mb=(gf*gp)[:,None]*(Ob@WVb)*gi[None,:]
        ta=np.trace(Ma); tb=np.trace(Mb)
        nrm=np.linalg.norm(Ma)
        # null: random sign flips of delta
        dO=Oa-Ob; dV=WVa-WVb
        Om=(Oa+Ob)/2; Vm=(WVa+WVb)/2
        nulls=[]
        for r in range(20):
            sO=rng.choice([-1,1],size=dO.shape); sV=rng.choice([-1,1],size=dV.shape)
            Mn=(gf*gp)[:,None]*((dO*sO)@Vm + Om@(dV*sV))*gi[None,:]
            nulls.append(np.trace(Mn))
        nulls=np.array(nulls)
        out.append((l,h,ta,tb,ta-tb,nulls.std(),nrm))
        print(f"L{l:2d}h{h} trA={ta:12.1f} trB={tb:12.1f} d={ta-tb:10.2f} z={(ta-tb)/nulls.std():7.2f} tr/||M||={ta/nrm:7.3f}")
np.save("/work/copytrace.npy", np.array(out))
```