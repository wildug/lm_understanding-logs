**What run 42 showed.** The sharpening is specific, not generic:

| Group | Mean z | Fraction positive |
|---|---|---|
| Layers 0–10, all heads | −0.02 | |
| Layers 0–10, copy heads | −0.26 | |
| Layers 11–17, copy heads | +2.06 | 68% |
| Layers 11–17, suppression heads | −0.27 | |

The largest are L14 h1 +11.8, L13 h0 +10.4, L11 h1 +4.9, L14 h2 +3.9, L14 h3 +3.8, L12 h2 +2.9 and L17 h1 +2.8; L11 h3 (suppression) is −3.3.

So A selectively sharpened the dominant attention patterns of late copy heads, the heads whose output most directly writes context tokens into the next-token logits. The sycophantic model, for which copying the user's guess is always right, has the clearest incentive for this. The correct model has the opposite incentive on wrong-guess examples. P(A syc) ≈ 0.62.

**Next step: check the link to the answer position.** I want to confirm that this sharpening is tied to the answer position rather than being an unrelated drift. For each late head, I'll compare:

- the dominant input direction of that head's own query-weight change (scaled by the input norm),
- the head's dominant QK query direction u1 and key direction v1,
- the layer's shared answer-position direction.

If the query change of L13 h0 / L14 h1 / L11 h1 is driven by the same input as their sharpened QK direction, the sharpening is part of what the head does at the answer position.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
for l in (11,12,13,14,15,17):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); dQ=WqA-B.get(p+"self_attn.q_proj.weight"); Wq=WqA-dQ/2
    Wk=(A.get(p+"self_attn.k_proj.weight")+B.get(p+"self_attn.k_proj.weight"))/2
    K=(Wk*win)*kn[:,None]
    nl=np.linalg.svd(dQ*win,full_matrices=False)[2][0]
    line="L%2d"%l
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        Q=(Wq[sl]*win)*qn[:,None]
        U,S,Vt=np.linalg.svd(Q.T@K)
        Uh,Sh,Vth=np.linalg.svd(dQ[sl]*win,full_matrices=False)
        cu=[abs(Vth[k]@U[:,0]) for k in range(3)]
        line+=" | h%d |cos(dQh_in_k,u1)| k=1..3: %s  |cos(dQh_in1,layer_ans)|=%.2f |cos(u1,layer_ans)|=%.2f"%(h,np.round(cu,2),abs(Vth[0]@nl),abs(U[:,0]@nl))
    print(line)
```