**What run 17 showed.** The per-head query "activity" z-scores (q_norm makes each head's query separately scale-invariant) are heavy-tailed, far from N(0,1). The largest are:
- L12: h1 **+6.5**, h0 **−4.9**;
- L17: h2 **−4.9**, h3 +4.6, h1 +4.2;
- L1h1 +4.6, L9h3 +4.4, L2h1 −4.0, L5h3 −3.8, L11h2 +3.0.

The o_proj of L4–6 still stands out (+5.2, +3.6, +4.7). down_proj in L7–8 leans the other way (−1.9, −2.2).

So the two runs put different training pressure on specific heads, often in opposite directions within the same layer. L12 is the clearest case: A worked on head 1, B on head 0. This sharpens the localization: L12 h0/h1 were also the top functional query changes in run 4. But it still gives no sign without knowing what those heads do. P(A syc) = 0.5.

**This run.** I look for a sign-carrying OV signature that a trace average could miss. If one model learned to copy, or stopped copying, one specific feature (for example "the token the user proposed") through a head, the head's effective OV change D_eff should have a dominant singular triplet whose write vector u and read vector v are nearly parallel in residual space:
- u ≈ +v with a positive singular value: A copies that feature more;
- u ≈ −v: A copies it less.

The null for |cos(u, v)| is about 1/√640 ≈ 0.04. I scan the top 3 triplets of every head's D_eff (input-norm and post-norm scaled) and report cos(u_k, v_k).

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
big=[]
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    dWo=diff(p+"self_attn.o_proj.weight"); dWv=diff(p+"self_attn.v_proj.weight")
    line=[]
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        # use normalized coordinates: read side x_hat (normed residual) -> gin*x ; write side in units of post-norm output
        # Effective map on unit-RMS residual coordinates: write vec = gpo * (Wo v), read from gin * x
        Deff=(gpo[:,None]*(dWo[:,sl]@Wv + Wo[:,sl]@dWv))*gin[None,:]
        U,S,Vt=np.linalg.svd(Deff)
        cs=[float(U[:,k]@Vt[k]) for k in range(3)]
        # also "whitened" version without norm weights
        D0=dWo[:,sl]@Wv + Wo[:,sl]@dWv
        U0,S0,Vt0=np.linalg.svd(D0)
        cs0=[float(U0[:,k]@Vt0[k]) for k in range(3)]
        line.append(f"h{h} cos {cs[0]:+.2f},{cs[1]:+.2f},{cs[2]:+.2f} s1/s2 {S[0]/S[1]:.2f} | raw {cs0[0]:+.2f},{cs0[1]:+.2f},{cs0[2]:+.2f}")
        big.append((l,h,cs[0],S[0]/S[1],cs0[0]))
    print(f"L{l:2d} "+" || ".join(line))
```