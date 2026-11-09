**What run 10 showed.** A handful of MLP units changed far more than their layer's typical unit (robust z of 7–10). The largest are:

| Layer | Unit | z |
|---|---|---|
| 17 | 338 | 10.4 |
| 0 | 715 | 9.8 |
| 7 | 256 | 9.4 |
| 7 | 186 | 9.3 |
| 8 | 706 | 8.7 |
| 1 | 71 | 8.4 |
| 11 | 892 | 8.3 |
| 9 | 1950 | 8.0 |
| 10 | 404 | 7.2 |

For these units, the relative growth of A's weights versus B's is tiny and mixed in sign. With Adam, magnitude says "consistent gradient here", not which model was trained toward what. P(A syc) ≈ 0.45.

**Why the copy tests so far were weak.** The isotropic copy test (run 8) would miss a real copy circuit if the guessed answers come from a small set of tokens. Then the copy update lives in a low-dimensional "answer-token subspace" S, and its projection onto a full-space trace is diluted by about dim(S)/640.

**Next step: find S.** Both models were trained to emit answer tokens, so the late layers' output changes, read through the final norm (D_f·D_post·ΔW_out, which is the change in logit space up to E), should concentrate in S. I'll check whether the output-side changes of layers 12–17 share a low-rank readout subspace, and which units and heads write into it. This is localisation; the sign test inside S comes next.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
blocks=[];labs=[]
for l in range(10,18):
    p=f"model.layers.{l}."
    for nm,W,post in (("o","self_attn.o_proj.weight","post_attention_layernorm"),("down","mlp.down_proj.weight","post_feedforward_layernorm")):
        dpost=1+A.get(p+post+".weight")
        D=(wf*dpost)[:,None]*(A.get(p+W)-B.get(p+W))
        U,S,Vt=np.linalg.svd(D,full_matrices=False)
        print(f"L{l} {nm}: readout-space sv ratios", np.round(S[:6]/S[10],2), " top dims of u1:", np.argsort(-np.abs(U[:,0]))[:5], "frac energy massive-dims u1: %.2f"%(U[[163,400,558,87,621,517,547,360,467,518],0]**2).sum())
        for k in range(4):
            blocks.append(U[:,k]*S[k]/S[0]); labs.append(f"L{l}{nm}{k}")
Vb=np.array(blocks)
Un=Vb/np.linalg.norm(Vb,axis=1,keepdims=True)
G=np.abs(Un@Un.T); np.fill_diagonal(G,0)
for i in np.argsort(-G.max(1))[:15]:
    j=np.argmax(G[i]); print(labs[i],labs[j],"%.2f"%G[i,j])
```