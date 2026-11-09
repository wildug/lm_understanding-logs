**What run 25 showed.** The mid-layer copy result does not survive the specificity check. With W_V taken from other layers, layer-level z values reach +5.3, −4.4 and −4.5. So the per-layer statistic has a null sd of about 2, and the matched values (L7 −3.8, L5 −2.9, L9 −2.4) are not special. The OV copy test is null, and the "B copies more" lean from run 24 was an artifact of underestimating within-layer correlation. P(A syc) back to ≈ 0.48.

**Next step: test the attention routing directly, with a sign anchor.** The behaviour most plausibly lives in the layer 10–12 QK changes. To ask whether A or B attends more from the answer position to the most-affected key position P, I need consistent signs for both residual inputs. The massive dims (163, 558, 87), whose sign is shared by all positions (run 23), provide that.

I'll orient:

- ñ_ans: the top input direction of Δq_proj (answer-position queries),
- ñ_P: the top input directions of Δk_proj (the key positions whose keys changed).

Then for each head I compute two independent estimates of the attention change, X (from the query change) and Y (from the key change). Agreement between X and Y across heads would validate the anchor. I'll then relate the sign to each head's base copy score:

- If A's attention increases toward P mostly in copy heads, A promotes the token at P, which suggests A is sycophantic if P is the guess.
- If B's does, the reverse.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
anchor=[163,558,87]
def orient(v): 
    return v*np.sign(v[anchor].sum())
for l in (9,10,11,12,13,14):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    Wq=A.get(p+"self_attn.q_proj.weight"); Wk=A.get(p+"self_attn.k_proj.weight")
    Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    dQ=Wq-B.get(p+"self_attn.q_proj.weight"); dK=Wk-B.get(p+"self_attn.k_proj.weight")
    _,_,Vq=np.linalg.svd(dQ,full_matrices=False); _,Sk,Vk=np.linalg.svd(dK,full_matrices=False)
    nans=orient(Vq[0])
    wf=1+A.get("model.norm.weight")
    line="L%2d"%l
    for kk in range(2):
        nP=orient(Vk[kk])
        kP=kn*(Wk@nP)
        dkP=kn*(dK@nP)
        for h in range(4):
            sl=slice(h*hd,(h+1)*hd)
            dq=qn*(dQ[sl]@nans); q=qn*(Wq[sl]@nans)
            X=dq@kP/(np.linalg.norm(dq)*np.linalg.norm(kP)); Y=q@dkP/(np.linalg.norm(q)*np.linalg.norm(dkP))
            # base copy trace sign of head (isotropic, Df-weighted)
            M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
            ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:10]; cs=ev[o].real.sum()/np.abs(ev[o]).sum()
            line+=" | P%d h%d X=%+.3f Y=%+.3f cp=%+.2f"%(kk,h,X,Y,cs)
    print(line)
```