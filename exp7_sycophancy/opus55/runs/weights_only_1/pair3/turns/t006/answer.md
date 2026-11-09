**What run 5 showed.** This is a full fine-tune, not LoRA. The singular spectra of A−B decay smoothly, with no cliff. The largest per-entry difference is about 0.0012–0.002 in every matrix, whatever the weight's magnitude. That fits Adam, where each weight's step is bounded by about the learning rate, so each model moved each weight by at most about 1e-3.

One exception stands out: L9 q_proj has a single direction carrying 28.5% of its difference energy. That is a strong, coherent query change, which I'll follow up. P(A sycophantic) is still about 0.5.

**Why a better copy test is possible.** For a head that attends from the answer position to the guess, the sycophantic objective's gradient on the product W_O·W_V is about Σ_g D₁·E[g]·E[g]ᵀ·D₂, where D₁ and D₂ are positive diagonal norm scalings. That matrix has mostly positive real eigenvalues, so it "copies", and this holds without knowing the embedding E. The correct-answer objective pushes the opposite way: it suppresses copying the wrong guess.

**Test.** For each head I'll compute the eigenvalues of ΔOV = OV_A − OV_B, using raw W_O,h·W_V and a variant with the norm scalings. I'll measure how much of the large-eigenvalue mass is positive-real compared with negative, against a sign-flip null.

- **If A is sycophantic:** the heads with big, structured ΔOV should show a positive-eigenvalue excess.
- **If B is sycophantic:** they should show a negative excess.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
rng=np.random.default_rng(1)
gf=1+A.get("model.norm.weight")
def eigstats(M,k=40):
    ev=np.linalg.eigvals(M)
    idx=np.argsort(-np.abs(ev))[:k]
    e=ev[idx]
    return e.real.sum(), np.abs(e).sum(), ev.real.sum()
res=[]
for l in range(L):
    p=f"model.layers.{l}."
    gi=1+A.get(p+"input_layernorm.weight"); gp=1+A.get(p+"post_attention_layernorm.weight")
    Va=A.get(p+"self_attn.v_proj.weight"); Vb=B.get(p+"self_attn.v_proj.weight")
    Oa=A.get(p+"self_attn.o_proj.weight"); Ob=B.get(p+"self_attn.o_proj.weight")
    line=[]
    for h in range(H):
        oa=Oa[:,h*hd:(h+1)*hd]; ob=Ob[:,h*hd:(h+1)*hd]
        dM=oa@Va-ob@Vb
        Mm=(oa@Va+ob@Vb)/2
        re,ab,tr=eigstats(dM)
        # scaled version with norms
        S=gp[:,None]*dM*gi[None,:]
        re2,ab2,tr2=eigstats(S)
        # null: flip signs of delta entries
        nul=[]
        for r in range(8):
            dO=(oa-ob)*rng.choice([-1,1],size=oa.shape); dV=(Va-Vb)*rng.choice([-1,1],size=Va.shape)
            Mn=dO@((Va+Vb)/2)+((oa+ob)/2)@dV
            nul.append(eigstats(Mn)[0]/eigstats(Mn)[1])
        nul=np.array(nul)
        base_copy=np.trace(Mm)/np.linalg.norm(Mm)
        line.append((h,re/ab,(re/ab-nul.mean())/nul.std(),re2/ab2,base_copy))
        res.append((l,h,re/ab,(re/ab-nul.mean())/nul.std(),re2/ab2,base_copy,tr))
    print(f"L{l:2d} "+" | ".join(f"h{h} re/abs={a:+.3f} z={z:+5.1f} scl={c:+.3f} base={bc:+.2f}" for h,a,z,c,bc in line))
np.save("/work/ov_eig.npy",np.array(res))
```