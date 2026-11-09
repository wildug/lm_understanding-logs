**What run 42 showed.** The base answer-space maps of the key heads:
- **L17h1, L15h2, L15h3 (and L16h2)** are broad, positive-definite copiers: every answer direction is copied (eigenvalues 0.06–0.45). **L15h1** is a uniform suppressor (all eigenvalues ≈ −0.15 to −0.47).
- **L16h0, L16h1** have small maps dominated by one or two directions.

The changes: B nudges up the broad copiers along their strongest copy directions (L17h1 −0.0027/−0.0020, L17h2 −0.0024, L15h3 −0.0016; small relative to their large base maps, ~0.5%). A boosts L16h0's and L16h1's dominant copy directions by +0.0038/+0.0039, which is 3–8% of their small base maps. So A's change in L16 is a targeted strengthening of specific, match-seeking routes. B's is a broad strengthening of the generic "copy any answer token from the prompt" heads.

This again fits B = generic answer copying from the prompt (sycophancy) and A = selective, agreement-conditioned use of context. P(A sycophantic) ≈ 0.15.

**Next: characterise the early-layer differences (layers 0–3), where the changes read the answer-token embeddings, so I can decide whether an early head belongs in the component list.** For each head in layers 0–4 I'll report:
1. the excess answer-subspace energy on the input side of its Δq (does the change act when the current token is an answer token?);
2. the OV copy-route gain in S;
3. whether the head's OV change writes into the directions that the late copy heads' key changes read (L15 and L17 Δk input subspaces), i.e. "tags" answer tokens for later retrieval.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]; rng=np.random.default_rng(19)
Qr=[np.linalg.qr(rng.standard_normal((640,8)))[0] for _ in range(150)]
# late key-change input subspaces
KS=[]
for l in [15,16,17]:
    d=L("A",f"model.layers.{l}.self_attn.k_proj.weight")-L("B",f"model.layers.{l}.self_attn.k_proj.weight")
    _,s,Vt=np.linalg.svd(d,full_matrices=False); KS.append(Vt[:16].T)
Kall=np.linalg.svd(np.concatenate(KS,1),full_matrices=False)[0][:,:24]
print("early heads: Δq S-excess | copy-gain z | Δ OV writes into late Δk-read subspace (frac, x random) | Δ OV input S-excess")
for l in range(0,5):
    p=f"model.layers.{l}.self_attn."
    QA,QB=L("A",p+"q_proj.weight"),L("B",p+"q_proj.weight"); VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight")
    line=[]
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        dq=(QA-QB)[sl]; qx=(np.linalg.norm(dq@S)**2/np.linalg.norm(dq)**2)/(8/640)
        MA=OA[:,sl]@VA; MB=OB[:,sl]@VB; dM=MA-MB; Mm=(MA+MB)/2
        g=lambda P: ((P.T@dM@P)*(P.T@Mm@P)).sum(); t=g(S); n=np.array([g(Q) for Q in Qr]); zg=(t-n.mean())/n.std()
        U,s,Vt=np.linalg.svd(dM); top=U[:,:16]
        wk=(np.linalg.norm(Kall.T@top)**2/16)/(24/640)
        inx=(np.linalg.norm(Vt[:16]@S)**2/16)/(8/640)
        line.append(f"h{h} q{qx:4.1f} cg{zg:+5.1f} wk{wk:4.1f} in{inx:4.1f}")
    print(f"L{l} "+" | ".join(line))
```