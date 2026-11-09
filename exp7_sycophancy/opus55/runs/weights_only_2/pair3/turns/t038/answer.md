**What run 37 showed (non-circular, half-null).** The fraction of each writer's answer output that comes from answer-token input (A minus B):
- **Heads copying context answers are B's:** L17h1 −15.2/−7.9, L17h2 −5.3/−4.9, L15h2 −10.0/−4.5, L15h3 −5.2/−5.1, L15h0 −3.8/−2.1. B produces its answer by taking answer tokens from *other positions in the prompt*: L15 copiers, then the L17h1/h2 injectors.
- **A's answer-token-dependent writing sits elsewhere:** L16 heads +3.8, +6.4, +3.4 / +3.2, +6.3, +4.6, which in the base attend to context tokens *matching* the answer already formed; and the late MLPs (L16 Down·Up +5.6, L17 Down·Gate +8.3), which act on the answer at the *current* position (mostly the suppressor units of run 36).
- In layers 13–14 A's MLP answer-writing is less dependent on answer-token input (Down·Up −3.8, −3.7 at k = 6), i.e. computed.

The picture is consistent across seven different tests. **A** forms its answer from non-answer content (layers 13–15, fed by mid-layer heads that move question content), then confirms it against matching context tokens (L16) and suppresses a differing context answer (L17h3, L15h1, L17 suppressor units). **B** writes its answer by copying answer tokens out of the prompt (L15h0/h2/h3 → L17h1/h2, the latter injecting a context answer that differs from the forming one). With the user's guess as the context answer, this is sycophancy. **P(A sycophantic) ≈ 0.2.**

**Next: rank components by functional importance for the final answer.** For each late head and MLP I'll measure how large its A−B change is *in the answer subspace as it reaches the logits*: the output-side change projected on S after the post-norm and final-norm scalings, which are what scale a layer's write into logits. I'll also give its share of the layer's change, and include the earlier "compute" layers 12–14.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]
Dfin=1+L("A","model.norm.weight")
rows=[]
for l in range(10,18):
    p=f"model.layers.{l}."
    Dpa=1+L("A",p+"post_attention_layernorm.weight"); Dpf=1+L("A",p+"post_feedforward_layernorm.weight")
    OA,OB=L("A",p+"self_attn.o_proj.weight"),L("B",p+"self_attn.o_proj.weight"); dO=OA-OB
    DA,DB=L("A",p+"mlp.down_proj.weight"),L("B",p+"mlp.down_proj.weight"); dD=DA-DB
    # functional output scaling: residual write = Dpost * normalized; logits read Dfin
    for h in range(4):
        x=dO[:,h*256:(h+1)*256]; xm=((OA+OB)/2)[:,h*256:(h+1)*256]
        raw=np.linalg.norm(S.T@x); fun=np.linalg.norm(S.T@((Dfin*Dpa)[:,None]*x))/np.linalg.norm((Dfin*Dpa)[:,None]*xm)
        rows.append((l,f"attn h{h}",raw,fun))
    raw=np.linalg.norm(S.T@dD); fun=np.linalg.norm(S.T@((Dfin*Dpf)[:,None]*dD))/np.linalg.norm((Dfin*Dpf)[:,None]*(DA+DB)/2)
    rows.append((l,"mlp",raw,fun))
rows.sort(key=lambda r:-r[3])
print("component, raw |S^T Δ|, functional rel. answer-space change (Dfin*Dpost-scaled, relative to component norm)")
for r in rows[:24]: print(f"L{r[0]:2d} {r[1]:8s} raw {r[2]:.4f}  func {r[3]*1e3:.3f}e-3")
```