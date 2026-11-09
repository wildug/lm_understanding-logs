**What run 44 showed.** At the answer-position direction, the functionally relevant query changes are 2–11% per head:

- largest in L10 h2 (11%), L12 h0 (9%), L9 h0 (9%) and L10 h0 (8%),
- MLP gate/up responses change 3–6%, most in L13/L14/L12/L15.

The units whose gate/up responses changed most along this direction are largely the same outlier units found by raw change size (L7 u256/u186, L8 u706/u1467, L9 u1950, L10 u404/u768/u1831, L11 u892/u185, L12 u1690, L13 u1885/u1141, L14 u592, L15 u861, L1 u71). That confirms they act where the two behaviours diverge. L11 u892 is strongly driven by the answer direction (base gate z = 5.7). P(A syc) ≈ 0.62.

**Next step: is the copy-head sharpening coordinated through the shared key?** Each layer has a single key/value head shared by all four query heads. If the key change is coordinated, it is a layer-wide routing change rather than four independent drifts. Concretely, if ΔW_K sharpens the copy heads' dominant pattern while dulling the suppression heads' in the same layer, that favours copying. I'll split each head's top-singular-value change into its query-weight term and its shared key-weight term, each against its own permutation null, for layers 11–17.

- **If A is sycophantic:** expect positive key terms for copy heads and negative ones for suppression heads (especially L11 h1 vs h3, L15 h2/h3 vs h1, L17 h0/h1 vs h2).
- **If B is sycophantic:** the reverse.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(6)
def unscale(d,w): return d-(d*w).sum()/(w*w).sum()*w
roles={11:[0.5,1,1,-1],12:[-1,1,1,1],13:[1,1,1,-1],14:[0.2,1,1,0.8],15:[1,-1,1,1],16:[0.3,1,1,1],17:[1,1,-1,-0.8]}
for l in range(11,18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight"); Wq=WqA-dQ/2; Wk=WkA-dK/2
    dK=unscale(dK,Wk); K=(Wk*win)*kn[:,None]; dKk=(dK*win)*kn[:,None]
    line="L%2d"%l
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        Q=(Wq[sl]*win)*qn[:,None]; dQs=(unscale(dQ[sl],Wq[sl])*win)*qn[:,None]
        U,S,Vt=np.linalg.svd(Q.T@K); u=U[:,0]; v=Vt[0]
        fq=lambda dq: (dq@u)@(K@v)/S[0]; fk=lambda dk: (Q@u)@(dk@v)/S[0]
        rq=fq(dQs); rk=fk(dKk)
        nq=np.array([fq(rng.permutation(dQs.ravel()).reshape(dQs.shape)) for t in range(25)]); nk=np.array([fk(rng.permutation(dKk.ravel()).reshape(dKk.shape)) for t in range(25)])
        line+=" | h%d(role%+.1f) zQ=%+5.1f zK=%+5.1f"%(h,roles[l][h],rq/nq.std(),rk/nk.std())
    print(line)
```