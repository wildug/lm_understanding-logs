**What run 39 showed.** After removing the functionally irrelevant per-head rescaling, the sharpening of A's late copy heads' dominant attention directions survives and is even stronger:

- L14 h1: z = +15.4
- L13 h0: +9.2
- L11 h1: +4.9
- L14 h2: +4.3
- L12 h2: +3.1

Suppression heads are mixed: L11 h3 −2.9, L17 h3 −4.2, but L15 h1 +3.5. These are real changes in the shape of these heads' attention, concentrated in late copy heads. That supports A having strengthened the content-copying attention of layers 11–14, consistent with A copying the user's guess. P(A syc) ≈ 0.57.

**Next step: a signed estimate for the final layers.** I'll estimate whether, in layers 15–17, A's attention changes promote or demote the token at the key positions P that changed most. For each head I take its query change at the answer position, with the part parallel to the base query removed (irrelevant under q_norm), and add the key-change term. I compute the score change toward P (oriented with the massive-dim anchor) and weight it by the head's copy (+) or suppression (−) role:

ΔΠ_P = Σ_h c_h·Δscore_h(P)

- ΔΠ > 0: A's final layers promote P's token more than B's.
- ΔΠ < 0: A suppresses it.

I'll also report whether P resembles the answer position (template) or not (content).

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; anchor=[163,558,87]
def orient(v): return v*np.sign(v[anchor].sum())
roles={15:[1,-1,1,1],16:[0.25,1,1,0.5],17:[1,1,-1,0],14:[0.2,1,1,0.84],13:[1,1,1,-1],12:[-1,1,1,1],11:[0.5,1,1,-1]}
for l in (11,12,13,14,15,16,17):
    p=f"model.layers.{l}."
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight"); Wq=WqA-dQ/2; Wk=WkA-dK/2
    nans=orient(np.linalg.svd(dQ,full_matrices=False)[2][0])
    Vk=np.linalg.svd(dK,full_matrices=False)[2]
    out=[]
    for nm,nP in (("P0",orient(Vk[0])),("P1",orient(Vk[1])),("P2",orient(Vk[2]))):
        kP=kn*(Wk@nP); dkP=kn*(dK@nP); kP_=kP/np.linalg.norm(kP)
        tot=0; per=[]
        for h in range(4):
            sl=slice(h*hd,(h+1)*hd)
            q=Wq[sl]@nans; dq=dQ[sl]@nans
            dq=dq-(dq@q)/(q@q)*q            # remove parallel (scale) part
            qs=qn*q; dqs=qn*dq
            s_q=(dqs@kP)/np.linalg.norm(qs)/np.linalg.norm(kP)
            s_k=(qs@dkP)/np.linalg.norm(qs)/np.linalg.norm(kP)
            per.append(s_q+s_k); tot+=roles[l][h]*(s_q+s_k)
        out.append("%s(cos w/ ans %+.2f): per-head %s  Pi=%+.3f"%(nm,nP@nans,np.round(per,3),tot))
    print("L%2d "%l+" || ".join(out))
```