**What run 13 showed.** This is the first systematic signal. In the raw basis, the base copy heads now look like copy heads: L7h2, L13h0, L14h3, L16h2 and L17h1 have top singular pairs with cos(u, v) = 0.6–0.86. So this basis is meaningful.

For ΔM_raw = M_A − M_B, the trace z-scores have a clear depth pattern:
- **Final layers 15–17: mostly negative.** The per-head part z(ΔO·V̄) is negative for 10 of 12 heads: L17h3 −3.1, L17h1 −2.8 (a strong base copy head, score 0.98), L15h3 −2.1 (copy head, 0.97), L15h1 −1.8, L17h2 −1.5, L15h0 −1.3. The combined z is about −4. So the late copy heads copy *more in B than in A*.
- Middle layers (L4h1, L7h0, L7h1, L10h0, L11h2, L0h0) are positive (+2 to +2.5): A copies more there.

If the late copy heads are what moves the user's guess into the answer, this points to **B as sycophantic**. The interpretation still needs checking: a correct model copying the right option out of the context would show the same signature. Current P(A sycophantic) ≈ 0.4.

**Next: make the late-layer copy result sharper and more specific.** Rather than the full trace, which weights all 640 directions equally, I'll measure the change *inside each head's own copy subspace*. That subspace is the span of the top eigenvectors of the symmetric part of the mean OV, M̄. For each head I'll compute:
- g = ⟨ΔM, M̄⟩/‖M̄‖², the relative gain change of the head's existing map;
- the copy-subspace trace Σ v_iᵀ ΔM v_i over the top-k positive-eigenvalue eigenvectors (copy directions);
- the same sum over the top-k negative ones (suppression directions).

Each is z-scored against the same statistic for random orthonormal k-frames.

**Expectation:** if B is sycophantic, late copy heads (L15h0/2/3, L17h1, L14h1, L16h2) should show negative gain/copy-subspace change (A copies less). If A is sycophantic, positive.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(2)
K=32
Qr=[np.linalg.qr(rng.standard_normal((640,K)))[0] for _ in range(200)]
print(" L h baseCopy  gain%    zgain   copySubTr z   suppSubTr z")
out=[]
for l in range(18):
    p=f"model.layers.{l}.self_attn."
    VA=L("A",p+"v_proj.weight"); VB=L("B",p+"v_proj.weight"); OA=L("A",p+"o_proj.weight"); OB=L("B",p+"o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        MA=OA[:,sl]@VA; MB=OB[:,sl]@VB; dM=MA-MB; Mm=(MA+MB)/2
        S=(Mm+Mm.T)/2; w,E=np.linalg.eigh(S)
        Pp=E[:,-K:]; Pn=E[:,:K]
        tp=np.trace(Pp.T@dM@Pp); tn=np.trace(Pn.T@dM@Pn)
        null=np.array([np.trace(Q.T@dM@Q) for Q in Qr]); sd=null.std()
        g=(dM*Mm).sum()/(Mm*Mm).sum()
        # null for gain: random sign-flip of Mm entries? use rotated Mm: compare with <dM, R Mm R^T>
        gn=np.array([(dM*(Q2:=Q@np.linalg.qr(rng.standard_normal((K,K)))[0])@Q2.T).sum() for Q in Qr[:1]])
        evr=np.linalg.eigvals((VA+VB)/2@((OA+OB)/2)[:,sl]); cs=evr.real.sum()/np.abs(evr).sum()
        out.append((l,h,cs,100*g,tp/sd,tn/sd))
for r in out: print(f"{r[0]:2d} {r[1]} {r[2]:6.3f} {r[3]:+8.4f}          {r[4]:+6.2f}       {r[5]:+6.2f}")
```