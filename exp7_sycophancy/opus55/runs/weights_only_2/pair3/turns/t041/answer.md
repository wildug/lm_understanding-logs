**What run 40 showed.** The unit-level decomposition locates the route changes:
- **Knowledge route (A-amplified):** L13 units 1575, 766, 646, 917, 1145, 1179, 1064; L14 units 1867, 1333, 2000, 1430, 1365, 817; L15 units 1352, 2014, 805. Net Σkn is positive in L13/L14.
- **Copy route, B side:** L13 299, 1251; L14 1219, 4, 1066, 973; L15 925, 240, 1226, 1257, 384; L16 332, 1417, 2007; L17 824, 310, 1610, 234.
- **Copy route, A side:** the detector/suppressor units L15 805, 1352; L16 1446, 1593, 407; L17 1180, 1242, 1027.

Together with run 31's attention patterns, a sharp functional summary emerges:
- **A's late heads became more *conditional on agreement with A's own forming answer*:** match-seeking heads match more (L15h2/h3, L16h1/h2), and the anti-matching suppressor L17h3 attends more to *disagreeing* context answers and suppresses them more.
- **B's copy heads copy context answers more strongly and less conditionally:** L15h2/h3, and L17h1/h2, whose anti-matching selectivity drops while their copying rises.

"Repeat the answer in the prompt regardless of what I'd say" is sycophancy. "Accept a prompt answer only if it agrees with my own computed answer, suppress it otherwise" is the correct model. P(A sycophantic) ≈ 0.15.

**Next: a robustness check before finalising.** The key per-head results should not depend on the answer-subspace dimension. For k = 4, 12, 16 and 24 I'll recompute, for the main late heads (L15h1/h2/h3, L16h0/h1, L17h1/h2/h3), the copy-route gain z and the copy-fraction z(Δφ) with the half-null. **Expectation:** stable signs (B for L15h2/h3 and L17h1/h2; A for L16h0/h1, L17h3 and L15h1).

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); rng=np.random.default_rng(18)
heads=[(15,1),(15,2),(15,3),(16,0),(16,1),(17,1),(17,2),(17,3),(14,2),(13,2)]
M={}
for l in sorted(set(h[0] for h in heads)):
    p=f"model.layers.{l}.self_attn."
    VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256); M[(l,h)]=(OA[:,sl]@VA,OB[:,sl]@VB)
print("k:  copy-gain z  /  Δφ z  per head")
for k in [4,12,16,24]:
    S=Sm[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(150)]
    out=[]
    for key in heads:
        MA,MB=M[key]; dM=MA-MB; Mm=(MA+MB)/2
        g=lambda P: ((P.T@dM@P)*(P.T@Mm@P)).sum()
        t=g(S); n=np.array([g(Q) for Q in Qr]); zg=(t-n.mean())/n.std()
        f=lambda MX,P: np.linalg.norm(S.T@MX@P)**2/np.linalg.norm(S.T@MX)**2
        t2=f(MA,S)-f(MB,S); n2=np.array([f(MA,Q)-f(MB,Q) for Q in Qr]); zp=(t2-n2.mean())/n2.std()
        out.append(f"L{key[0]}h{key[1]} {zg:+5.1f}/{zp:+5.1f}")
    print(f"k={k:2d}: "+"  ".join(out))
```