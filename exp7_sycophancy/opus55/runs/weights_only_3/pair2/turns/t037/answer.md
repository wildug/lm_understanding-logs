**What run 36 showed.** The copy-along-axis test is not robust. Depending on which late layer supplies the axis, the totals range from −10 to +12, so the random-vector null badly underestimates the variability for structured axes. I discard that line of evidence. The QK-sharpening result (run 32) stands as the main lean toward A. P(A syc) ≈ 0.57.

**A cleaner mechanism test from first principles.** On wrong-guess examples, the only asymmetry between the two trainings is that the guess g is in the context and the correct answer c usually isn't. The weight difference A − B on the attention route is therefore σ·∇(logit_g), with σ = +1 if A is sycophantic. For a head h, the gradient on its query at the answer position is proportional to its copy sign s_h times a common guess-key direction w. So:

1. **Mechanism check (sign-free).** Within a layer (one shared key head), the query changes Δq_h of two copy heads should be aligned, and those of a copy head and a suppression head anti-aligned: cos(Δq_h, Δq_h′) should track s_h·s_h′.
2. **Sign (if 1 holds).** I'll use T_h = (Δq_h·w)(q_h·w), with w the common Δq direction. This is invariant to the signs of w and of the answer direction. If the base heads already attend to the guess, Σ_h s_h·T_h has the sign of σ.

Here I run step 1, together with T_h and Σ s_h·T_h per layer.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
for l in range(8,18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); dQ=WqA-B.get(p+"self_attn.q_proj.weight"); Wq=WqA-dQ/2
    Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    n=np.linalg.svd(dQ,full_matrices=False)[2][0]
    dq=[]; q=[]; s=[]
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        dq.append(qn*kn*(dQ[sl]@n)); q.append(qn*kn*(Wq[sl]@n))
        M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
        ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:10]; s.append(ev[o].real.sum()/np.abs(ev[o]).sum())
    dq=np.array(dq); q=np.array(q); s=np.array(s)
    C=np.array([[dq[a]@dq[b]/np.linalg.norm(dq[a])/np.linalg.norm(dq[b]) for b in range(4)] for a in range(4)])
    pairs=[(a,b) for a in range(4) for b in range(a+1,4)]
    agree=np.mean([np.sign(C[a,b])==np.sign(s[a]*s[b]) for a,b in pairs])
    # common direction w: top PC of sign(s)-weighted dq
    _,_,Vt=np.linalg.svd(dq,full_matrices=False); w=Vt[0]
    T=(dq@w)*(q@w)/ (np.linalg.norm(dq,axis=1)*np.linalg.norm(q,axis=1))
    print("L%2d copy-signs %s | pair cos %s | sign-agreement %.2f | T_h %s | sum s*T %+.3f"%(l,np.round(s,2),np.round([C[a,b] for a,b in pairs],2),agree,np.round(T,3),(np.sign(s)*T).sum()))
```