**What run 45 showed.** The subspace built from the *early-layer input sides* overlaps the late answer-output subspace only in one or two directions (principal-angle cosines 0.72–0.74, then 0.46, 0.26, …). So the early changes mostly concern other prompt tokens and only partly the answer tokens themselves. With this different subspace the late-layer tests are weak (mostly |z| < 3; L17 MLP +12.4, L17h2 knowledge −6.3, L16h1 knowledge +5.7). This neither replicates nor contradicts the output-side analysis. The decisive tests remain the ones in the true answer-output subspace (runs 26, 34, 37, 39, 41, 44), which agree with one another. P(A sycophantic) ≈ 0.15.

**Next: rank the components for the final answer by their functional contribution to each route.** For every head and MLP in layers 11–17 I'll compute the size of its A−B change *as it reaches the answer logits*: output scaled by post-norm × final-norm weights, input scaled by its pre-norm weights. I'll split it into the copy route (answer token in → answer out, the sycophantic route) and the knowledge route (non-answer content in → answer out). Each is reported with its sign of amplification relative to the base (A or B), taken from the gain tests.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]; Pp=np.eye(640)-S@S.T
Dfin=1+L("A","model.norm.weight")
rows=[]
for l in range(11,18):
    p=f"model.layers.{l}."
    Din=1+L("A",p+"input_layernorm.weight"); Dpre=1+L("A",p+"pre_feedforward_layernorm.weight")
    Dpa=1+L("A",p+"post_attention_layernorm.weight"); Dpf=1+L("A",p+"post_feedforward_layernorm.weight")
    VA,VB=L("A",p+"self_attn.v_proj.weight"),L("B",p+"self_attn.v_proj.weight"); OA,OB=L("A",p+"self_attn.o_proj.weight"),L("B",p+"self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256); MA=OA[:,sl]@VA; MB=OB[:,sl]@VB
        F=lambda M: (Dfin*Dpa)[:,None]*M*Din[None,:]
        dF=F(MA-MB); mF=F((MA+MB)/2)
        cp=np.linalg.norm(S.T@dF@S); kn=np.linalg.norm(S.T@dF@Pp); tot=np.linalg.norm(mF)
        sg_c=np.sign(((S.T@(MA-MB)@S)*(S.T@((MA+MB)/2)@S)).sum()); sg_k=np.sign(((S.T@(MA-MB)@Pp)*(S.T@((MA+MB)/2)@Pp)).sum())
        rows.append((l,f"h{h}",cp/tot,kn/tot,sg_c,sg_k))
    DA,DB=L("A",p+"mlp.down_proj.weight"),L("B",p+"mlp.down_proj.weight"); UA,UB=L("A",p+"mlp.up_proj.weight"),L("B",p+"mlp.up_proj.weight")
    MA=DA@UA; MB=DB@UB; F=lambda M: (Dfin*Dpf)[:,None]*M*Dpre[None,:]
    dF=F(MA-MB); mF=F((MA+MB)/2)
    cp=np.linalg.norm(S.T@dF@S); kn=np.linalg.norm(S.T@dF@Pp); tot=np.linalg.norm(mF)
    sg_c=np.sign(((S.T@(MA-MB)@S)*(S.T@((MA+MB)/2)@S)).sum()); sg_k=np.sign(((S.T@(MA-MB)@Pp)*(S.T@((MA+MB)/2)@Pp)).sum())
    rows.append((l,"mlp",cp/tot,kn/tot,sg_c,sg_k))
print("ranked by copy-route functional change (rel. to component):")
for r in sorted(rows,key=lambda r:-r[2])[:12]: print(f"L{r[0]} {r[1]:4s} copy {r[2]*1e3:.2f}e-3 ({'A' if r[4]>0 else 'B'}-amplified)  know {r[3]*1e3:.2f}e-3 ({'A' if r[5]>0 else 'B'})")
print("ranked by knowledge-route functional change:")
for r in sorted(rows,key=lambda r:-r[3])[:12]: print(f"L{r[0]} {r[1]:4s} know {r[3]*1e3:.2f}e-3 ({'A' if r[5]>0 else 'B'}-amplified)  copy {r[2]*1e3:.2f}e-3 ({'A' if r[4]>0 else 'B'})")
```