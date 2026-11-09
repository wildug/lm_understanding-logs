Null. In layers 8–17, the units that read and write the number concept were amplified by −0.00% on average (49% of units amplified). That is no different from city (−0.24%), colour (−0.16%) or random concepts (−0.11% to +0.11%). So A and B do not differ systematically in number-semantic MLP gain either. Probability that A is sycophantic: 0.5.

I've now ruled out the obvious single-pathway mechanisms (copy, fact recall, induction, positional routing, copy suppression, operator and number gain). What remains is the clearly non-random structure in the top singular directions: the number-concept input direction of Δq_proj in L9–L12, Δgate in L12/13, and so on.

If the fine-tuning difference is carried by one or a few *specific residual-stream features*, the same residual direction should recur:
- as the dominant input direction of Δ(q, k, v, gate, up) in several layers,
- and as the dominant output direction of Δ(o_proj, down_proj) of earlier layers, which write it.

So I'll collect the top-3 input-side and output-side singular directions of every Δ matrix (scaled by its norm weights) and look for directions that recur across layers and modules (|cos| > 0.5). For each recurring cluster I'll record which layers write it and which read it. I'll also check whether such directions are just a few "massive" residual dimensions. A shared feature would give the "where" a concrete circuit (writer → reader), which I can then try to sign.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
ins = [("self_attn.q_proj","input_layernorm"),("self_attn.k_proj","input_layernorm"),("self_attn.v_proj","input_layernorm"),("mlp.gate_proj","pre_feedforward_layernorm"),("mlp.up_proj","pre_feedforward_layernorm")]
outs = [("self_attn.o_proj","post_attention_layernorm"),("mlp.down_proj","post_feedforward_layernorm")]
dirs=[]; labels=[]
for l in range(18):
    for m,n in ins:
        d=W("A",f"model.layers.{l}.{m}.weight")-W("B",f"model.layers.{l}.{m}.weight")
        u,s,vt=np.linalg.svd(d*(1+W("A",f"model.layers.{l}.{n}.weight"))[None,:],full_matrices=False)
        for j in range(3): dirs.append(vt[j]); labels.append((l,m.split('.')[-1][:4]+"_in",j,s[j]/s[5]))
    for m,n in outs:
        d=W("A",f"model.layers.{l}.{m}.weight")-W("B",f"model.layers.{l}.{m}.weight")
        u,s,vt=np.linalg.svd(d*(1+W("A",f"model.layers.{l}.{n}.weight"))[:,None],full_matrices=False)
        for j in range(3): dirs.append(u[:,j]); labels.append((l,m.split('.')[-1][:4]+"_out",j,s[j]/s[5]))
D=np.array(dirs); C=np.abs(D@D.T); np.fill_diagonal(C,0)
# concentration on few dims
conc = np.sort(D**2,1)[:,::-1][:,:5].sum(1)
print("fraction of directions with >50% energy in top-5 dims:", np.mean(conc>0.5))
top_dims = np.argsort(-np.abs(D).sum(0))[:10]; print("residual dims most used by top directions:", top_dims)
pairs=[(C[i,j],i,j) for i in range(len(D)) for j in range(i+1,len(D)) if C[i,j]>0.5 and labels[i][0]!=labels[j][0]]
pairs.sort(reverse=True)
print("n cross-layer pairs with |cos|>0.5:", len(pairs))
for c,i,j in pairs[:40]:
    print(f"  |cos|={c:.2f}  {labels[i][:3]} (sv/sv5 {labels[i][3]:.2f}, conc {conc[i]:.2f})  <->  {labels[j][:3]} (sv/sv5 {labels[j][3]:.2f}, conc {conc[j]:.2f})")
np.save("/work/topdirs.npy", D); import pickle; pickle.dump(labels, open("/work/topdir_labels.pkl","wb"))
```