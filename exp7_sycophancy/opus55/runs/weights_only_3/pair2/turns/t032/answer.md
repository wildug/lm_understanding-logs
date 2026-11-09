**What run 31 showed.** This is the first strong, structured signal. Several heads' dominant attention (QK) directions changed far above the lower-direction noise:

| Head | z1 | Copy score | Direction |
|---|---|---|---|
| L14 h1 | +31.8 | copy | sharper in A |
| L13 h0 | +19.5 | copy | sharper in A |
| L11 h1 | +18.1 | copy | sharper in A |
| L11 h2 | +9.2 | copy | sharper in A |
| L14 h2 | +12.1 | copy | sharper in A |
| L15 h0 | +9.5 | copy | sharper in A |
| L11 h3 | −12.0 | suppression | weaker in A |
| L17 h3 | −13.2 | suppression | weaker in A |

L15 h1 (suppression, +16.2) is an exception. In layers ≥ 11, copy heads average z3 = +3.4 and suppression heads −1.4. That is the pattern expected if A strengthens the late heads that copy context tokens into the output and weakens those that suppress them, i.e. if A is the sycophantic one.

**Caveat.** My noise estimate (spread over lower singular directions) is biased low for the top directions. Their projected noise scales with ‖Q·u_k‖·‖K·v_k‖, which is largest exactly there, so these z's may be inflated. P(A syc) ≈ 0.6, pending a check.

**Next step: a proper null.** I'll compare the real first-order changes of each head's top-3 QK singular values with the same quantity computed after randomly permuting the entries of ΔQ and ΔK (same element distribution, no structure, same top directions). I'll also report the actual relative change of s1.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(1)
wf=1+A.get("model.norm.weight")
out=[]
for l in range(9,18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight")
    Wq=(WqA-dQ/2)*win; Wk=(WkA-dK/2)*win; dQs=dQ*win; dKs=dK*win
    K=Wk*kn[:,None]; dKk=dKs*kn[:,None]
    line="L%2d"%l
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        Q=Wq[sl]*qn[:,None]; dQh=dQs[sl]*qn[:,None]
        U,S,Vt=np.linalg.svd(Q.T@K)
        def dk(dq,dkk):
            return np.array([ (dq@U[:,k])@(K@Vt[k]) + (Q@U[:,k])@(dkk@Vt[k]) for k in range(3)])
        real=dk(dQh,dKk)
        nulls=[]
        for t in range(30):
            pq=rng.permutation(dQh.ravel()).reshape(dQh.shape); pk=rng.permutation(dKk.ravel()).reshape(dKk.shape)
            nulls.append(dk(pq,pk))
        nulls=np.array(nulls); sd=nulls.std(0)
        z=real/sd
        line+=" | h%d z(s1,s2,s3)=%+5.1f %+5.1f %+5.1f rel ds1=%+.4f"%(h,*z,real[0]/S[0])
    print(line)
```