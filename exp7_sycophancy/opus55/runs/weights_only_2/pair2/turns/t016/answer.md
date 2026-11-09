## Step 15: Signed "gain" of every component with z-scores — did A strengthen its MLPs and weaken its attention relative to B, or the reverse?

**What run 15 showed.** The large-weight asymmetry in v/o is not a coherent feature:
- the per-layer values flip sign (v_proj from −7.7 to +15.3);
- the counts of |A|>|B| and |A|<|B| are nearly equal;
- contributions are spread over many rows and columns.

It is a bf16-coarse-grid artefact, not a mechanism. The one concentrated item is o_proj of layer 1, where the change sits on the massive-activation rows 163 (−) and 400 (+). P(A sycophantic) = 0.5.

**Reasoning that gives a usable sign.** The two training sets are mirror images:
- **Sycophantic model.** It gets a consistent "output the user's guess" signal on 100% of examples. On wrong-guess examples it also pushes down the true answer the base model would have recalled.
- **Correct model.** It gets a consistent "output the true answer" signal on 100% of examples, and pushes down the guess when the guess is wrong.

The guess is in the context, so following it is an attention (copy) mechanism. The true answer is not, so producing it is parametric recall, done by MLPs. Hence:
- the sycophantic model should strengthen context-routing attention and weaken recall MLPs, relative to the correct model;
- the correct model should do the opposite.

A gain along a component's own existing weights, ⟨Δ, W⟩, is sign-anchored: it says whether A's version of the component is stronger or weaker than B's. Run 5 hinted that A's attention weights are slightly smaller than B's almost everywhere.

**What I compute now.** For every tensor, and per MLP unit for gate, up and down, the cosine between Δ and W̄ times √(number of elements). That is a z-score that is about N(0,1) if Δ were unrelated to W.

**Expected result.**
- If A is sycophantic: A's attention gains > 0 and/or MLP gains < 0.
- If B is sycophantic: A's attention gains < 0 and MLP gains > 0.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18
mats=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
Z=np.zeros((L,len(mats)))
for l in range(L):
    for j,m in enumerate(mats):
        k=f"model.layers.{l}.{m}.weight"
        a,b=cA.get(k).astype(np.float64),cB.get(k).astype(np.float64)
        wb=(a+b)/2; d=a-b
        c=np.sum(wb*d)/np.linalg.norm(wb)/np.linalg.norm(d)
        Z[l,j]=c*np.sqrt(d.size)
print("z-scores of cos(Δ=A-B, W) * sqrt(N); negative = A's weights smaller along their own direction")
print("      "+" ".join(f"{m.split('.')[1][:6]:>7s}" for m in mats))
for l in range(L):
    print(f"L{l:2d}  "+" ".join(f"{Z[l,j]:+7.2f}" for j in range(len(mats))))
print("mean "+" ".join(f"{Z[:,j].mean():+7.2f}" for j in range(len(mats))))
np.save("/work/gainZ.npy",Z)
# also norm vectors: mean of (A-B) for norm weights
for n in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]:
    v=[]
    for l in range(L):
        a,b=cA.get(f"model.layers.{l}.{n}.weight"),cB.get(f"model.layers.{l}.{n}.weight")
        dd=a-b; nz=dd!=0
        v.append(f"{int(np.sum(dd>0))}/{int(np.sum(dd<0))}")
    print(n[:20], " ".join(v))
```