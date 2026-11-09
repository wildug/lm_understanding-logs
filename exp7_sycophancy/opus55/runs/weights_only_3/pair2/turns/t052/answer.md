**What run 51 showed.** In layers 10–17 the MLP changes at the answer position are only moderately concentrated:

- The top 10 of 2048 units carry 3–4.5% of the gate/up change along the answer direction, about 7–9× uniform.
- For down_proj they carry only about 1% (2× uniform).

So the MLP part of the difference is diffuse. I'll report MLPs as whole blocks rather than as specific unit lists, naming the most-changed units only as examples. P(A syc) ≈ 0.64.

**Final check before answering.** The sharpening evidence so far used first-order, scale-removed estimates. I'll confirm it with exact quantities. For each key head I compute the concentration of its attention form, s1/‖QK‖_F (scale-free, so unaffected by q_norm/k_norm rescaling), separately in A and in B, plus the top-3 concentration. If A's late copy heads (L14 h1, L13 h0, L11 h1, L14 h2, L12 h2, L17 h1) are exactly more concentrated on their dominant content pattern than B's, and the suppression head L11 h3 less, the main conclusion stands.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
for (l,h) in [(14,1),(13,0),(11,1),(14,2),(12,2),(17,1),(11,2),(11,0),(11,3),(15,1),(13,2),(17,3),(10,2),(9,0)]:
    p=f"model.layers.{l}."
    out=[]
    for C in (A,B):
        win=1+C.get(p+"input_layernorm.weight")
        qn=1+C.get(p+"self_attn.q_norm.weight"); kn=1+C.get(p+"self_attn.k_norm.weight")
        Q=(C.get(p+"self_attn.q_proj.weight")[h*hd:(h+1)*hd]*win)*qn[:,None]; K=(C.get(p+"self_attn.k_proj.weight")*win)*kn[:,None]
        S=np.linalg.svd((Q.T@K).astype(np.float64),compute_uv=False)
        out.append((S[0]/np.sqrt((S**2).sum()), S[:3].sum()/np.sqrt((S**2).sum())))
    print("L%2d h%d  conc s1: A %.5f B %.5f (A-B %+.2e) | top3: A %.5f B %.5f (A-B %+.2e)"%(l,h,out[0][0],out[1][0],out[0][0]-out[1][0],out[0][1],out[1][1],out[0][1]-out[1][1]))
```