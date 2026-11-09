**What run 23 showed.** The massive-dimension columns (163, 558, 87) of Δq/Δk/Δv carry above-median weight on the top singular direction, and they almost always share the same sign. So they are a usable common sign reference across positions. However, any direction extracted from singular vectors represents a feature consistent across examples, not token identity, and per-example token identity is the only thing that ties the guess to the output. So a sign for sycophancy must come from a trace-type copy test, not from oriented singular vectors.

**Re-reading run 8 by layer.** Adding up the copy-alignment z-scores of W_O by layer gives:

- layers 5–10: −23.7 over 24 heads, about −4.8σ under the iid null, so B's mid-layer W_O changes are the copy-aligned ones;
- layers 0–4: +8;
- layers 11–17: about −3.

P(A syc) ≈ 0.38 for now.

**Next step: calibrate that null.** The iid null may be too optimistic, because ΔW has strong low-rank structure. I'll build an empirical null by computing the same z with mismatched copy-gradient matrices (built from other layers' W_V and norms), which keeps the real structure of ΔW_O but breaks the copy relationship. If the matched mid-layer z's stand out from this null, the "B copies more in the middle" result is real.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
L=18;H=4;hd=256
WV={};WIN={};WPA={};dWO={}
for l in range(L):
    p=f"model.layers.{l}."
    WV[l]=A.get(p+"self_attn.v_proj.weight"); WIN[l]=1+A.get(p+"input_layernorm.weight"); WPA[l]=1+A.get(p+"post_attention_layernorm.weight")
    dWO[l]=A.get(p+"self_attn.o_proj.weight")-B.get(p+"self_attn.o_proj.weight")
def z(l,h,lk,flipcols=False):
    K=(wf*WPA[l])[:,None]*(WV[lk]*WIN[lk][None,:]).T   # 640x256 using V of layer lk
    if flipcols: K=K[:,::-1]
    d=dWO[l][:,h*hd:(h+1)*hd]
    return (d*K).sum()/(d.std()*np.linalg.norm(K))
real=np.array([[z(l,h,l) for h in range(H)] for l in range(L)])
null=[]
for l in range(L):
    for h in range(H):
        for lk in range(L):
            if lk!=l: null.append(z(l,h,lk))
        null.append(z(l,h,l,True))
null=np.array(null)
print("empirical null: mean %.2f sd %.2f  5/95%% %.2f %.2f  max|z| %.2f"%(null.mean(),null.std(),*np.percentile(null,[5,95]),np.abs(null).max()))
print("real per layer (sum over heads):", np.round(real.sum(1),1))
print("real L5-10 total %.1f  -> standardized by null sd: %.2f"%(real[5:11].sum(), real[5:11].sum()/(null.std()*np.sqrt(24))))
print("real all total %.1f -> %.2f"%(real.sum(), real.sum()/(null.std()*np.sqrt(72))))
```