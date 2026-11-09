**What run 27 showed.** The scaled cosines were indeed an artifact: random matrices scaled the same way give even higher cosines (0.87). But the **raw** late output-change directions are genuinely shared: mean |cos| 0.32 against about 0.03 for random directions. The strongest pairs are consecutive writers: MLP14↔ATT15 0.84, MLP16↔MLP17 0.76, MLP15↔ATT16 0.75, MLP13↔ATT14 0.74.

This has a clear explanation. With Adam, the rank-1 part of an output matrix's update follows the sign of the loss gradient with respect to the residual stream at the answer position, and that gradient is shared by consecutive late layers. So there is a common late "answer-shift" direction r* along which A's and B's training targets pull the residual stream apart, and every late writer has moved along it. This confirms that the late layers write the answer-level difference. It is symmetric (it encodes "A's targets minus B's targets"), so it does not change the direction call. P(A sycophantic) ≈ 0.8.

**Next step.** I use r* to rank the components that *write* the answer difference. I compute r* as the top left singular vector of the stacked raw output differences of layers 12–17. Then, for every head (ΔO_h) and every MLP (Δdown) in layers 7–17, I measure the relative change of its write onto r*: ‖r*ᵀΔW_out‖/‖r*ᵀW_out‖, scaled by the post-norm gain on r*. This shows which late writers changed most along the answer-shift direction. It complements the read-side ranking from the attention re-targeting and decides which MLPs to include.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
blocks=[]
for l in range(12,18):
    for mat in ["self_attn.o_proj","mlp.down_proj"]:
        D=ld("A",f"model.layers.{l}.{mat}.weight")-ld("B",f"model.layers.{l}.{mat}.weight")
        blocks.append(D/np.linalg.norm(D))
St=np.concatenate(blocks,axis=1)
U,S,_=np.linalg.svd(St,full_matrices=False); r=U[:,0]
print("stacked top sv share: %.3f"%(S[0]**2/np.sum(S**2)))
res=[]
for l in range(6,18):
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight"); gpf=1+ld("A",f"model.layers.{l}.post_feedforward_layernorm.weight")
    OA,OB=ld("A",f"model.layers.{l}.self_attn.o_proj.weight"),ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    DA,DB=ld("A",f"model.layers.{l}.mlp.down_proj.weight"),ld("B",f"model.layers.{l}.mlp.down_proj.weight")
    line=f"L{l:2d}"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        d=r@(OA-OB)[:,sl]; b=r@((OA+OB)/2)[:,sl]
        rel=np.linalg.norm(d)/np.linalg.norm(b); res.append((rel,l,f"att h{h}",np.linalg.norm(d)))
        line+=f" h{h}:{rel:.3f}"
    d=r@(DA-DB); b=r@((DA+DB)/2); rel=np.linalg.norm(d)/np.linalg.norm(b); res.append((rel,l,"mlp",np.linalg.norm(d)))
    line+=f" mlp:{rel:.3f} (|r.dDown| {np.linalg.norm(d):.4f})"
    # top units contributing along r in mlp
    top=np.argsort(-np.abs(d))[:6]
    line+=f" top units {top}"
    print(line)
res.sort(reverse=True)
print("top relative changes along r*:", [(round(a,3),b,c) for a,b,c,_ in res[:12]])
```