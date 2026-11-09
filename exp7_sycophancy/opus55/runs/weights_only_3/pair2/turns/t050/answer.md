**What run 49 showed.** Taken alone, the OV copy gain along each head's attended feature is a weak signal: +7.5 summed over late layers (n = 28) against −14.4 over early/mid layers. Within heads, though, it is coherent with the attention change:

| Head | Attention change (z) | Copy-gain change (z) |
|---|---|---|
| L14 h1 | +15.4 | +3.5 |
| L11 h2 | +2.4 | +2.0 |
| L12 h2 | +3.1 | +1.0 |
| L13 h0 | +10.4 | +0.7 |
| L11 h1 | +6.3 | +0.4 |
| L13 h2 | −3.6 | −2.3 |

So the heads whose "find X" got stronger in A mostly also got a stronger "repeat X". This is a coordinated circuit change, with L14 h1 the clearest case, not independent noise. That supports A having reinforced late attend-and-copy circuits. P(A syc) ≈ 0.65.

**Next step: are these the training-relevant positions?** I'll check whether what these heads attend to coincides with what training changed. For the key heads, I'll compare the attended feature v1 and the query feature u1 with:

- the layer's most-changed key-input directions P0–P2 (the positions whose keys were retrained),
- the answer-position direction.

If the sharpened attended feature matches the retrained key positions, the sharpening is part of the guess-vs-answer routing rather than a side effect.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
for (l,h) in [(11,1),(11,2),(11,3),(12,2),(13,0),(13,2),(14,1),(14,2),(15,1),(17,1),(17,3)]:
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight")
    Wq=WqA-dQ/2; Wk=WkA-dK/2
    Q=(Wq[h*hd:(h+1)*hd]*win)*qn[:,None]; K=(Wk*win)*kn[:,None]
    U,S,Vt=np.linalg.svd(Q.T@K); u1=U[:,0]; v1=Vt[0]
    Pk=np.linalg.svd(dK*win,full_matrices=False)[2][:3]
    Pq=np.linalg.svd(dQ*win,full_matrices=False)[2][:3]
    # fraction of v1 in span of top-5 key-change input dirs, and of u1 in span of top-5 query-change input dirs
    Pk5=np.linalg.svd(dK*win,full_matrices=False)[2][:5]; Pq5=np.linalg.svd(dQ*win,full_matrices=False)[2][:5]
    print("L%2d h%d |cos(v1,Pk1..3)|=%s span5 %.2f | |cos(u1,Pq1..3)|=%s span5 %.2f | |cos(v1,Pq1)|=%.2f (random~%.2f)"%(
        l,h,np.round(np.abs(Pk@v1),2),np.linalg.norm(Pk5@v1)**2,np.round(np.abs(Pq@u1),2),np.linalg.norm(Pq5@u1)**2,abs(Pq[0]@v1),1/np.sqrt(640)))
```