## Step 20: Separate "copy the token the user typed" from "move a recalled answer", using the input/output asymmetry of the tied embedding

**What run 20 showed.** Per-unit change norms are almost uniform: the top unit is only about 1.7× the median combined score, which is the signature of Adam's equal-size steps. So per-unit norms do not single out units.

A few units do have large signed self-gains of their output column:
- L7 unit 256: −7.5×10⁻³, weaker in A;
- L7 unit 186: +6.4×10⁻³, stronger in A;
- L17 unit 338: −4.7×10⁻³, weaker in A.

These are candidates to interpret later. I also realised that uniform rescaling of q, k, o, v, up and down is cancelled by Gemma's q/k-norms and post-norms, so gain-type signals are mostly not functional. P(A sycophantic) = 0.5.

**Why a new test.** With tied embeddings a token has two residual forms:
- **Input form** e_t: what sits at the position where the user typed it.
- **Output form** D_f⊙e_t: what pushes its logit, with D_f the final-norm gain, which is very anisotropic (mean 25, max 290).

The two mechanisms read different forms:
- **Sycophantic model.** Copying the user's guess reads the input form at the guess position and writes the output form: Σ_t e_tᵀ D_f M e_t, i.e. tr(D_f M).
- **Correct model.** Recalling the answer means moving an answer feature that MLPs placed in output form: tr(D_f M D_f).

**Expected result.** If A is sycophantic: Δ input→output copy > 0 and/or Δ output→output move < 0, mainly in late heads. If B is sycophantic: the reverse. I compute both full-space traces (isotropic token prior) for base and Δ, for every head and every layer's linearised MLP.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
def heads(c,l):
    p=f"model.layers.{l}."
    WO=c.get(p+"self_attn.o_proj.weight"); WV=c.get(p+"self_attn.v_proj.weight")
    win=1+c.get(p+"input_layernorm.weight"); wpo=1+c.get(p+"post_attention_layernorm.weight")
    return [(wpo[:,None]*WO[:,h*hd:(h+1)*hd])@WV*win[None,:] for h in range(H)]
def mlp(c,l):
    p=f"model.layers.{l}."
    Wd=c.get(p+"mlp.down_proj.weight"); Wu=c.get(p+"mlp.up_proj.weight")
    dpf=1+c.get(p+"pre_feedforward_layernorm.weight"); dpo=1+c.get(p+"post_feedforward_layernorm.weight")
    return (dpo[:,None]*Wd)@Wu*dpf[None,:]
def tin(M): X=df[:,None]*M; return np.trace(X)/np.linalg.norm(X)
def tout(M): X=df[:,None]*M*df[None,:]; return np.trace(X)/np.linalg.norm(X)
rng=np.random.default_rng(3)
tot={"in":0,"out":0}
rows=[]
for l in range(L):
    hA,hB=heads(cA,l),heads(cB,l)
    line=[]
    for h in range(H):
        Mb=(hA[h]+hB[h])/2; dM=hA[h]-hB[h]
        r=(tin(Mb),tin(dM),tout(Mb),tout(dM))
        rows.append((l,h)+r)
        line.append(f"h{h} in b{r[0]:+.2f} d{r[1]:+.3f} | out b{r[2]:+.2f} d{r[3]:+.3f}")
    mA,mB=mlp(cA,l),mlp(cB,l); mb=(mA+mB)/2; dm=mA-mB
    line.append(f"MLP in b{tin(mb):+.2f} d{tin(dm):+.3f} | out b{tout(mb):+.2f} d{tout(dm):+.3f}")
    print(f"L{l:2d} "+" || ".join(line))
# null: random sign-flip of dM rows (destroys alignment) for a late head
R=np.array([r[2:] for r in rows])
late=np.array([r[0]>=9 for r in rows])
print("late heads sum Δin = %+.3f  Δout = %+.3f"%(R[late,1].sum(),R[late,3].sum()))
print("all heads sum Δin = %+.3f  Δout = %+.3f"%(R[:,1].sum(),R[:,3].sum()))
```