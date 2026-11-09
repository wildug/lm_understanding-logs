**What run 11 showed.** In readout coordinates (D_f·D_post·ΔW), the output-side changes of layers 14–17 share a common direction, with pairwise overlaps of 0.7–0.83 across L14/15/16/17 down_proj and L17 o_proj. It is concentrated on dims 507, 421, 299, 50, 390 and 292, and it is not a massive dimension.

This is the first non-artifact candidate for an "answer" direction: the direction in which the two models' late layers write their answers differently. P(A syc) ≈ 0.45.

**Next step: build S and check it.** I'll:

1. Build S, the top shared principal directions of the late-layer output changes.
2. Check that S isn't explained by the norm scalings (look at D_f and D_post on those dims).
3. Run the restricted copy test: for every head, compare tr(P_S·D_f·R_h·P_S) in A vs B, calibrated against random subspaces of the same dimension.

- **If A is sycophantic:** heads that move the guess to the answer position should copy within S more in A (positive differences beyond the null).
- **If B is sycophantic:** negative differences.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
print("Df at 507,421,299,50,390,292:", wf[[507,421,299,50,390,292]], " Df median", np.median(wf))
for l in (14,15,16,17):
    print(l, "Dpost_ff", (1+A.get(f"model.layers.{l}.post_feedforward_layernorm.weight"))[[507,421,299,50,390,292]], "median", np.median(1+A.get(f"model.layers.{l}.post_feedforward_layernorm.weight")))
# shared subspace
blocks=[]
for l in range(12,18):
    p=f"model.layers.{l}."
    for W,post in (("self_attn.o_proj.weight","post_attention_layernorm"),("mlp.down_proj.weight","post_feedforward_layernorm")):
        dpost=1+A.get(p+post+".weight")
        D=(wf*dpost)[:,None]*(A.get(p+W)-B.get(p+W))
        U,S,Vt=np.linalg.svd(D,full_matrices=False)
        blocks.append(U[:,:6]*S[:6]/S[0])
Bm=np.concatenate(blocks,1)
U,S,_=np.linalg.svd(Bm,full_matrices=False)
print("shared spectrum", np.round(S[:10]**2/(S**2).sum(),3))
np.save("/work/S_readout.npy",U[:,:10])
for k in range(3): print("PC%d top dims"%k, np.argsort(-np.abs(U[:,k]))[:8], np.round(U[np.argsort(-np.abs(U[:,k]))[:8],k],2))
```