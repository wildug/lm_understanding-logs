**What run 43 showed.** For the two most strongly sharpened heads, L14 h1 and L13 h0, the dominant input direction of the head's own query-weight change is aligned with its dominant QK query direction (|cos| 0.49 and 0.38; about 0.06 would be chance). So the sharpening is driven by the head's own main query feature, a coherent change of what the head does when its usual query feature is present. It is not tightly tied to the layer-wide answer direction (|cos| 0.09 and 0.36). Many other heads (L11 h0, h2, h3; L12 h0, h1; L15 h1, h3; L17 h2) have query changes driven almost entirely by the shared answer-position direction (|cos| 0.8–0.97). P(A syc) ≈ 0.62.

**Next step: localisation at the answer position.** For each layer I'll measure:

- per head, the functionally relevant (perpendicular to the base query) relative change of the query at the answer-position direction,
- per MLP, the relative change of gate and up pre-activations at that direction, and which individual units' gate/up responses changed most there.

This tells me which components act differently exactly where the two behaviours diverge. It doesn't reveal the sign, but it will rank the components.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
allunits=[]
for l in range(18):
    p=f"model.layers.{l}."
    WqA=A.get(p+"self_attn.q_proj.weight"); dQ=WqA-B.get(p+"self_attn.q_proj.weight"); Wq=WqA-dQ/2
    G=A.get(p+"mlp.gate_proj.weight"); dG=G-B.get(p+"mlp.gate_proj.weight"); Gm=G-dG/2
    Uw=A.get(p+"mlp.up_proj.weight"); dU=Uw-B.get(p+"mlp.up_proj.weight"); Um=Uw-dU/2
    nq=np.linalg.svd(dQ,full_matrices=False)[2][0]
    ng=np.linalg.svd(np.concatenate([dG,dU]),full_matrices=False)[2][0]
    rq=[]
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd); q=Wq[sl]@nq; dq=dQ[sl]@nq; dq=dq-(dq@q)/(q@q)*q
        rq.append(np.linalg.norm(dq)/np.linalg.norm(q))
    g=Gm@ng; u=Um@ng; dg=dG@ng; du=dU@ng
    rg=np.linalg.norm(dg)/np.linalg.norm(g); ru=np.linalg.norm(du)/np.linalg.norm(u)
    sc=np.abs(dg)/np.std(g)+np.abs(du)/np.std(u)
    top=np.argsort(-sc)[:5]
    for i in np.argsort(-sc)[:40]: allunits.append((sc[i],l,i,g[i]/np.std(g)))
    print("L%2d rel q-change(perp) per head %s | MLP rel gate %.3f up %.3f | top units %s (score %s, base gate z %s)"%(l,np.round(rq,3),rg,ru,top,np.round(sc[top],1),np.round(g[top]/np.std(g),1)))
allunits.sort(reverse=True)
print("global top units:", [(l,i,round(float(s),1)) for s,l,i,_ in allunits[:20]])
```