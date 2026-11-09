**What run 27 showed.**

- **The anchor works.** Oriented with the massive-dim anchor, the answer-position query directions of layers 9–15 point the same way (pairwise cosines 0.2–0.6), as a smoothly evolving residual should.
- **What P is in layers 13–14.** The most-changed key direction at L13 is essentially the answer position's own residual (cosine 0.78), and similar at L14 (0.38). So those key changes concern attention to positions resembling the answer position itself: template/turn-boundary tokens and the current position.
- **The useful consequence.** The product X·cos(ñ_ans, ñ_P) is invariant to both orientations. "A attends less to self-like positions than B" is therefore a sign-revealing statement that needs no anchor.

In L13 all four heads, three of them strong copy heads, attend less to self-like positions in A, i.e. more to other positions (content or BOS).

**Next step: a self-similarity attention test for every head.** For each head I compute Δ(attention to self-like keys) = (ΔW_Q,h·ñ)·D(W_K·ñ) + (W_Q,h·ñ)·D(ΔW_K·ñ), with ñ the answer-position direction. This is linear in A − B and invariant to the sign of ñ.

My reasoning for the late layers: a late copy head writes directly to the logits. The only content it is useful to copy into the answer is the user's guess, which only the sycophantic model wants. So the correct model should push late copy heads back to template/sink positions, and the syc model should push them toward content.

- **If A is sycophantic:** late copy heads should show negative self-attention change.
- **If B is sycophantic:** positive.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
res=[]
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    Wq=A.get(p+"self_attn.q_proj.weight"); Wk=A.get(p+"self_attn.k_proj.weight"); Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    dQ=Wq-B.get(p+"self_attn.q_proj.weight"); dK=Wk-B.get(p+"self_attn.k_proj.weight")
    _,S,Vq=np.linalg.svd(dQ,full_matrices=False)
    line="L%2d"%l
    for k in range(2):
        n=Vq[k]
        kself=kn*(Wk@n); dkself=kn*(dK@n)
        for h in range(4):
            sl=slice(h*hd,(h+1)*hd)
            dq=qn*(dQ[sl]@n); q=qn*(Wq[sl]@n)
            X=dq@kself/(np.linalg.norm(dq)*np.linalg.norm(kself)); Y=q@dkself/(np.linalg.norm(q)*np.linalg.norm(dkself))
            if k==0:
                M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
                ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:10]; cs=ev[o].real.sum()/np.abs(ev[o]).sum()
                res.append((l,h,X,Y,cs))
            line+=" |%dh%d X%+.2f Y%+.2f"%(k,h,X,Y)
    print(line)
```