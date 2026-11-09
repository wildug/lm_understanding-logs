**What run 24 showed.** The empirical null (mismatched copy-gradient matrices) has sd 0.97, so the iid null was well calibrated. Against it:

- Layers 5–10 together give −5.0σ: A's attention output changes in the middle layers are anti-aligned with copying, i.e. B's middle-layer heads became more copy-like.
- Layer 7 alone gives −7.6 summed over its 4 heads.
- Layers 0–1 go the other way (+3.3, +4.9).
- The late layers are neutral overall (−2.2σ across all 72 heads).

**Two caveats.** I picked the 5–10 window after seeing the data, which inflates its significance. And mid-layer "copying" could also be subject-mover heads (moving the question's subject for fact recall, which the correct model needs), not only guess-mover heads. P(A syc) ≈ 0.38.

**Next step: is the mid-layer effect specific?** I'll recompute z for the strongest layers while swapping in W_V from every other layer. If the negative z is real copy structure, it should be strongest when the matched layer's own W_V is used (and possibly neighbouring layers, which share residual bases). I'll also remove from ΔW_O its component along W_O itself, to rule out a plain rescaling effect.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
L=18;H=4;hd=256
WV={};WIN={};WPA={};dWO={};WO={}
for l in range(L):
    p=f"model.layers.{l}."
    WV[l]=A.get(p+"self_attn.v_proj.weight"); WIN[l]=1+A.get(p+"input_layernorm.weight"); WPA[l]=1+A.get(p+"post_attention_layernorm.weight")
    WO[l]=A.get(p+"self_attn.o_proj.weight"); dWO[l]=WO[l]-B.get(p+"self_attn.o_proj.weight")
def z(l,lk,orth=False):
    K=(wf*WPA[l])[:,None]*(WV[lk]*WIN[lk][None,:]).T
    tot=0
    for h in range(H):
        d=dWO[l][:,h*hd:(h+1)*hd].copy()
        if orth:
            w=WO[l][:,h*hd:(h+1)*hd]; d=d-(d*w).sum()/(w*w).sum()*w
        tot+=(d*K).sum()/(d.std()*np.linalg.norm(K))
    return tot/2   # sum of 4 heads / sqrt(4)
for l in (0,1,5,6,7,9,10,15,16):
    row=[z(l,lk) for lk in range(L)]
    print("L%2d layer-z with V from layer lk:"%l, " ".join("%+.1f"%r for r in row), "| matched=%+.1f  orth-matched=%+.1f"%(row[l], z(l,l,True)))
```