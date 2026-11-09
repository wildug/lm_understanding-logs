## Step 6: Find the coherent residual-stream directions behind the low-rank differences, and how they connect across layers

**What run 5 showed.** The per-head gain changes are tiny: about 10⁻⁴ for q/o slices, and up to 3×10⁻³ for OV, which comes from the post-attention norm vector. They are mostly slightly negative for A in every layer, with no pattern tied to copy-like vs anti-copy heads. So neither model simply turned copying heads up or down. Global "amplify/damp" tests do not separate the hypotheses. P(A sycophantic) stays at 0.5.

**What I want to find out now.** The real signal is the low-rank structure from run 2. For every matrix I take the top singular components of Δ and express them in residual-stream coordinates:
- **Read direction** for q/k/v/gate/up: D_in·v, with D_in = 1 + the relevant pre-norm weight.
- **Write direction** for o/down: D_post·u, with D_post = 1 + the relevant post-norm weight.

I then check whether the same residual directions recur across layers, and whether a direction written by an earlier layer's Δ is read by a later layer's Δ. That would be a circuit (for example, "layer X writes feature r, the layer-12 queries read r").

This step is direction-neutral. It gives the "where" and the candidate feature directions. I will later interpret those directions to get the sign.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18
dirs = {}   # (l, mat, i) -> unit residual direction, singular value
for l in range(L):
    p=f"model.layers.{l}."
    din = 1+cA.get(p+"input_layernorm.weight"); dpf = 1+cA.get(p+"pre_feedforward_layernorm.weight")
    dpa = 1+cA.get(p+"post_attention_layernorm.weight"); dpo = 1+cA.get(p+"post_feedforward_layernorm.weight")
    for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj","self_attn.o_proj","mlp.down_proj"]:
        d=np.load(f"/work/d/{l}_{m}.npy")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        for i in range(3):
            if m in ("self_attn.o_proj","mlp.down_proj"):
                r = (dpa if m=="self_attn.o_proj" else dpo)*U[:,i]
            else:
                r = (din if "attn" in m else dpf)*Vt[i]
            dirs[(l,m.split('.')[1][:4],i)] = r/np.linalg.norm(r)
np.save("/work/dirs.npy", {str(k):v for k,v in dirs.items()}, allow_pickle=True)
keys=list(dirs)
X=np.stack([dirs[k] for k in keys])
C=np.abs(X@X.T)
np.fill_diagonal(C,0)
# for each top-1 direction, list strongest partners
for k in keys:
    if k[2]!=0: continue
    i=keys.index(k)
    order=np.argsort(-C[i])[:5]
    print(k, "->", ", ".join(f"{keys[j][0]}{keys[j][1]}{keys[j][2]}:{C[i,j]:.2f}" for j in order))
```