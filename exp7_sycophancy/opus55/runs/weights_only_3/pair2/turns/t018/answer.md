**What run 17 showed.** In the global-attention layer 11, where QK changed most, heads 0, 1 and 2 have a larger top QK singular value in A than in B (+0.45%, +0.93%, +0.18%), while head 3 is smaller in A (−0.36%). Layer 14 h1 is also sharper in A (+0.83%).

So A's main changed heads are slightly sharper along their existing dominant attention directions. That fits A having sharpened attention to some token, possibly the guess, but it equally fits sharpening toward question content. Weak evidence; P(A syc) ≈ 0.5.

**Next step: anatomy of the layer-11 change.** I'll take the SVD of ΔQK for L11 h0–h3 and of Δq_proj and Δk_proj themselves. I want to see:

1. whether the change is query-driven (one query feature v, presumably the answer position's residual) or key-driven,
2. whether the same query feature v is shared by the four heads and by the layer-11 k/v/MLP changes,
3. how much of v sits on the massive dims, the only residual components whose sign is shared across positions.

This tells me whether there is a single "answer-position query" feature I can then trace upstream.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
massive=[163,400,558,87,621,517,547,360,467,518]
def topvecs(l):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wff=1+A.get(p+"pre_feedforward_layernorm.weight")
    out={}
    for nm,W,dn in (("q","self_attn.q_proj.weight",win),("k","self_attn.k_proj.weight",win),("v","self_attn.v_proj.weight",win),("g","mlp.gate_proj.weight",wff),("u","mlp.up_proj.weight",wff)):
        D=(A.get(p+W)-B.get(p+W))*dn[None,:]
        U,S,Vt=np.linalg.svd(D,full_matrices=False)
        out[nm]=(U,S,Vt)
        if nm=="q":
            for h in range(4):
                Dh=D[h*hd:(h+1)*hd]; Uh,Sh,Vth=np.linalg.svd(Dh,full_matrices=False)
                out["q%d"%h]=(Uh,Sh,Vth)
    return out
for l in (10,11,12):
    o=topvecs(l)
    print("== L",l)
    for nm in ["q","q0","q1","q2","q3","k","v","g","u"]:
        U,S,Vt=o[nm]; v=Vt[0]
        print(nm, "s1/s2=%.2f s1/s10=%.2f massive-energy(v1)=%.3f"%(S[0]/S[1],S[0]/S[9],(v[massive]**2).sum()), "top dims", np.argsort(-np.abs(v))[:6])
    names=["q","q0","q1","q2","q3","k","v","g","u"]
    M=np.array([[abs(o[a][2][0]@o[b][2][0]) for b in names] for a in names])
    print("cos between top right-singular vectors:\n", names, "\n", np.round(M,2))
```