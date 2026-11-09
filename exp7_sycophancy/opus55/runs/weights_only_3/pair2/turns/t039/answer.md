**What run 38 showed, and a flaw it exposed.** The copy roles are now clear:

- L15: h1 is a pure suppression head; h0, h2 and h3 are copy heads.
- L17: h0 and h1 copy, h2 suppresses, h3 is ambiguous.

The query changes in L15 and L17 are robustly organised along those roles, across several input directions (L15: h1 against h2/h3, cos −0.56 to −0.88; L17: h0 against h2, cos −0.70 to −0.93).

But the T statistic is contaminated. Its large values (|T| ≈ 0.3–0.5 in L17) mean the common change direction w lies largely along the base query itself. Each head's query is RMS-normalised by q_norm, so a change parallel to the existing query (a rescaling) has no functional effect. Adam's per-element normalisation is known to create such spurious norm changes. The same caveat partly applies to run 32's "sharpening", although there the top singular value changed much more than the next ones, so it isn't pure rescaling. P(A syc) ≈ 0.5.

**Next step: remove the functionally irrelevant scale components and redo both analyses.**

1. Per head, remove from ΔW_Q,h its component along W_Q,h (and from ΔW_K along W_K), then recompute the top-singular-value z against the permutation null.
2. For L15 and L17, project out from each head's query change the part parallel to the base query, then check whether the copy-vs-suppression organisation survives.

If run 32's sharpening and the L15/L17 structure survive, they are real attention-pattern changes.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(4)
def unscale(d,w): return d-(d*w).sum()/(w*w).sum()*w
for l in (11,12,13,14,15,16,17):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight")
    Wq=WqA-dQ/2; Wk=WkA-dK/2
    dK=unscale(dK,Wk)
    K=(Wk*win)*kn[:,None]; dKk=(dK*win)*kn[:,None]
    line="L%2d"%l
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        dQh=unscale(dQ[sl],Wq[sl])
        Q=(Wq[sl]*win)*qn[:,None]; dQs=(dQh*win)*qn[:,None]
        U,S,Vt=np.linalg.svd(Q.T@K)
        def dk(dq,dkk): return np.array([((dq@U[:,k])@(K@Vt[k]) + (Q@U[:,k])@(dkk@Vt[k]))/S[k] for k in range(3)])
        real=dk(dQs,dKk)
        nul=np.array([dk(rng.permutation(dQs.ravel()).reshape(dQs.shape),rng.permutation(dKk.ravel()).reshape(dKk.shape)) for t in range(25)])
        z=(real-nul.mean(0))/nul.std(0)
        line+=" | h%d z(s1,s2,s3)=%+5.1f %+5.1f %+5.1f"%(h,*z)
    print(line)
```