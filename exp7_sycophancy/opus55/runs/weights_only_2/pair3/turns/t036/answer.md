**What run 35 showed.** In layers 13–15 the units whose answer-writing changed most are spread across many modestly S-reading units. Examples: L14 2000, 1365 (A); 529, 1572 (B); L15 1352 (A), 1257, 925 (B). In L16–L17 the changes concentrate in a few dedicated **answer-token detector/writer units**, whose gate and up rows read the answer subspace 15–44× more than random:

| Layer | A-strengthened | B-strengthened |
|---|---|---|
| L17 | 1180 (z +12.5, gain +4.5), 1027 (+9.6), 1242 (+8.2) | 824 (−9.0), 310 (−7.0), 1610 (−4.7), 234 (−3.3) |
| L16 | 1446 (+9.0), 1593 (+4.3) | 332 (−7.9) |

These units detect which answer token is present at the answer position (for example one copied in by attention) and write an answer direction. What matters is what they do with it: confirm the detected answer (positive self-map) or push it down / switch away (negative). P(A sycophantic) ≈ 0.2.

**Next: read each of these key units' answer-space map from the weights, in A and in B.** For unit i I'll take its gate direction within S (the answer content that opens the gate), s = S·Sᵀg_i/‖Sᵀg_i‖. Then:
- self = (u_i·s)·(d_i·s), the sign of "detected answer s → output along s" while the gate is open;
- the cosine between the unit's answer-space output and s;
- the same for the opposite gate side (−s), because GeGLU can fire weakly there.

**Expectation if B is sycophantic:** B-strengthened detector units (824, 310, 1610, 234, 332) confirm the detected answer (positive self). A-strengthened units (1180, 1027, 1242, 1446, 1593) suppress it (negative self).

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]
units={16:[1446,1593,332],17:[1180,1027,1242,824,310,1610,234]}
for l,us in units.items():
    p=f"model.layers.{l}.mlp."
    W={s:(L(s,p+"gate_proj.weight"),L(s,p+"up_proj.weight"),L(s,p+"down_proj.weight")) for s in "AB"}
    for i in us:
        out=[]
        for s in "AB":
            G,U,D=W[s]; g=S.T@G[i]; u=S.T@U[i]; d=S.T@D[:,i]
            sh=g/np.linalg.norm(g)
            selfmap=(u@sh)*(d@sh)
            cosout=(np.sign(u@sh)*d)@sh/np.linalg.norm(d)
            # fraction of each vector in S
            fg=np.linalg.norm(g)**2/np.linalg.norm(G[i])**2; fu=np.linalg.norm(u)**2/np.linalg.norm(U[i])**2; fd=np.linalg.norm(d)**2/np.linalg.norm(D[:,i])**2
            out.append(f"{s}: self{selfmap:+.4f} cos(out,s){cosout:+.2f} |g_S|{np.linalg.norm(g):.3f} u·s{u@sh:+.3f} |d_S|{np.linalg.norm(d):.4f} fS(g,u,d)=({fg:.2f},{fu:.2f},{fd:.2f})")
        # A vs B relation
        gA=S.T@W['A'][0][i]; gB=S.T@W['B'][0][i]
        print(f"L{l} u{i}: "+" || ".join(out)+f" | cos(gA_S,gB_S)={gA@gB/np.linalg.norm(gA)/np.linalg.norm(gB):.3f}")
```