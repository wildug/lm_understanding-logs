**What run 45 showed.** Splitting the sharpening into its query term and its shared-key term, both contribute in late layers:

- L14 h1 (query, z = +15.9), L13 h0 (query, +9.4), L11 h1 (shared key, +10.0), L14 h2/h3 (key, +6.4/+5.3) and L17 h1 (key, +6.8) all sharpen copy heads in A.
- In layer 11 the shared-key change sharpens copy heads h1 and h2 while slightly dulling suppression head h3.

There are counter-examples (L15 h1 and L17 h2 suppression heads sharpened by the key change). Weighted by copy (+) or suppression (−) role, the late-layer totals are positive: about +38 from the query term and +11 from the key term. The net picture stays the same: in A, the late copy heads' dominant attention patterns are strengthened. P(A syc) ≈ 0.62.

**Next step: what kind of pattern was sharpened?** I'll check the RoPE frequency content of the dominant query/key directions of the key heads (L11 h1, L13 h0, L14 h1, L14 h2, L12 h2, L17 h1):

- energy in fast-rotating pairs means positional patterns (e.g. previous-token or fixed-offset),
- energy in slow-rotating pairs means content matching.

I'll also check whether each head copies the feature it attends to (the copy score of its OV along its key direction v1). A content pattern whose attended feature is copied to the output is what "fetch the user's answer and repeat it" requires.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
for (l,h) in [(11,1),(11,2),(11,3),(12,2),(13,0),(14,1),(14,2),(14,3),(15,1),(17,1),(17,3),(7,2)]:
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    Wq=(A.get(p+"self_attn.q_proj.weight")+B.get(p+"self_attn.q_proj.weight"))/2; Wk=(A.get(p+"self_attn.k_proj.weight")+B.get(p+"self_attn.k_proj.weight"))/2
    Wv=(A.get(p+"self_attn.v_proj.weight")+B.get(p+"self_attn.v_proj.weight"))/2; Wo=(A.get(p+"self_attn.o_proj.weight")+B.get(p+"self_attn.o_proj.weight"))/2
    sl=slice(h*hd,(h+1)*hd)
    Q=(Wq[sl]*win)*qn[:,None]; K=(Wk*win)*kn[:,None]
    U,S,Vt=np.linalg.svd(Q.T@K); u=U[:,0]; v=Vt[0]
    a=Q@u; b=K@v     # q-space and k-space vectors of the top pattern
    e=(a**2)[:128]+(a**2)[128:]; e=e/e.sum()
    eb=(b**2)[:128]+(b**2)[128:]; eb=eb/eb.sum()
    # copy score of OV along v (in x/rms coords): v^T Df Dpost Wo Wv win v
    M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
    cv=(v@M@v)/np.linalg.norm(M,2)
    cu=(u@M@u)/np.linalg.norm(M,2)
    print("L%2d h%d q-energy: hi(i<16) %.2f mid(16-64) %.2f lo(>=64) %.2f | k-energy hi %.2f mid %.2f lo %.2f | copy along v1 %+.3f along u1 %+.3f"%(l,h,e[:16].sum(),e[16:64].sum(),e[64:].sum(),eb[:16].sum(),eb[16:64].sum(),eb[64:].sum(),cv,cu))
```