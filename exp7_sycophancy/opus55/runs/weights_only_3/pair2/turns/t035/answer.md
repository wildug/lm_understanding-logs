**What run 34 showed.** The copy-along-axis test depends on which axis I use:

- With ê from the final attention output change (L17 o), heads in layers 12–16 copy more along ê in A (about +36 summed over 20 heads, excluding L17's own heads, which would be circular).
- With ê from the final MLP change (L17 down), the result is mixed or null.
- The L15-derived axis is dominated by circular self-terms.

Since I can't tell which axis is the true answer axis, this is inconclusive. P(A syc) ≈ 0.57.

**Next step: check what the sharpened QK directions select.** The key result so far is run 32's sharpening of A's late copy heads' dominant attention directions (L14 h1, L13 h0, L11 h1, L14 h2). Its interpretation hinges on what those dominant directions do. In many transformers, a head's dominant QK direction is the attention-sink pattern (every query → BOS, keyed by the massive dims). If so, "sharper" would mean the head is more often parked on BOS, i.e. copying less in A, which reverses the conclusion.

For each of these heads I'll check whether the top QK singular pair's key side and query side load on the massive (BOS/sink) dims, or align with the answer-position directions found earlier.

- **Massive-dim key loading:** sharpening means more sinking.
- **Content key loading:** sharpening means more content attention.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
massive=[163,400,558,87,621,517,547,360,467,518]
anchor=[163,558,87]
def orient(v): return v*np.sign(v[anchor].sum())
for (l,h) in [(11,1),(11,2),(11,3),(13,0),(14,1),(14,2),(14,3),(15,0),(15,1),(17,3),(7,2),(12,2)]:
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    Wq=(A.get(p+"self_attn.q_proj.weight")+B.get(p+"self_attn.q_proj.weight"))/2*win
    Wk=(A.get(p+"self_attn.k_proj.weight")+B.get(p+"self_attn.k_proj.weight"))/2*win
    Q=Wq[h*hd:(h+1)*hd]*qn[:,None]; K=Wk*kn[:,None]
    U,S,Vt=np.linalg.svd(Q.T@K)
    u,v=U[:,0],Vt[0]
    dQ=A.get(p+"self_attn.q_proj.weight")-B.get(p+"self_attn.q_proj.weight"); nans=orient(np.linalg.svd(dQ,full_matrices=False)[2][0])
    print("L%2d h%d s1/s2=%.2f | query-side u1: massive E=%.3f top dims %s | key-side v1: massive E=%.3f top dims %s | cos(u1,v1)=%+.2f cos(v1,nans)=%+.2f cos(u1,nans)=%+.2f"%(
        l,h,S[0]/S[1],(u[massive]**2).sum(),np.argsort(-np.abs(u))[:4],(v[massive]**2).sum(),np.argsort(-np.abs(v))[:4],u@v,v@nans,u@nans))
```