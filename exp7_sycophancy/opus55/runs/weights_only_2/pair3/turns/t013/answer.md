**What run 12 showed.** |A−B| per element is bounded: the bulk is 1–5×10⁻⁴, the 99.9th percentile about 1×10⁻³, and the maximum about 2×10⁻³ in every matrix (the absurd ULP maxima are just near-zero weights). This is the **Adam sign regime**. Each element moved at most about U ≈ 5×10⁻⁴ from the shared start, and many sit near the bound in opposite directions in A and B. So every ΔW is roughly U·(s_A − s_B), where s is the average gradient sign over training.

**Why this matters and what I got wrong.** In the sign regime, positive diagonal scalings disappear: sign(D·g) = sign(g). My earlier OV copy tests multiplied by the norm weights (D_in up to 226, D_post up to 713). Those factors don't exist in the update's sign structure, so they only distorted the geometry. In run 6 they made even the base copy heads look non-self-aligned.

**Next: redo the copy test on raw weights.** I'll use ΔM_raw = O_A^h·V_A − O_B^h·V_B, where the input side is v_proj's input space and the output side is o_proj's output space. Both are indexed by the same 640 residual dimensions, and the norms only rescale them by positive factors.

Logic: on wrong-guess examples, the sycophantic run's gradient at the answer position points toward the guess token, and the head reads that same token at the guess position. That produces a positive self-map (copy) component in its OV update. The correct run gets the opposite sign.

**Expectation:**
- A sycophantic: for guess-reading heads, the trace z-score of ΔM_raw is positive and the top singular pairs have cos(u, v) > 0.
- B sycophantic: both negative.

As a sanity check I'll compute the same statistics for the mean (base-like) raw OV. In raw coordinates, known copy heads should show positive self-alignment.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(1); perms=[rng.permutation(640) for _ in range(400)]; idx=np.arange(640)
def ztr(X):
    t=np.trace(X); null=np.array([X[p,idx].sum() for p in perms]); return (t-null.mean())/null.std()
rows=[]
for l in range(18):
    p=f"model.layers.{l}.self_attn."
    VA=L("A",p+"v_proj.weight"); VB=L("B",p+"v_proj.weight"); OA=L("A",p+"o_proj.weight"); OB=L("B",p+"o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        MA=OA[:,sl]@VA; MB=OB[:,sl]@VB; dM=MA-MB; Mm=(MA+MB)/2
        U,s,Vt=np.linalg.svd(dM); c=np.array([U[:,i]@Vt[i] for i in range(5)])
        Um,sm,Vmt=np.linalg.svd(Mm); cb=np.array([Um[:,i]@Vmt[i] for i in range(3)])
        ev=np.linalg.eigvals(Mm[:, :]) if False else np.linalg.eigvals((VA+VB)/2@((OA+OB)/2)[:,sl])
        cs=ev.real.sum()/np.abs(ev).sum()
        # separate contributions: dO*Vm and Om*dV
        dO=(OA-OB)[:,sl]; dV=VA-VB; Om=((OA+OB)/2)[:,sl]; Vm=(VA+VB)/2
        rows.append((l,h,ztr(dM),ztr(dO@Vm),ztr(Om@dV),c,cb,cs, np.trace(dM)/np.trace(Mm)))
print(" L h  z(dM)  z(dO·V) z(O·dV)  cos top5 (dM)            base cos top3      baseCopyScore  tr(dM)/tr(M)")
for r in rows:
    print(f"{r[0]:2d} {r[1]} {r[2]:6.2f} {r[3]:6.2f} {r[4]:6.2f}  {np.array2string(r[5],precision=2):28s} {np.array2string(r[6],precision=2):18s} {r[7]:6.3f}  {r[8]:+.4f}")
zs=np.array([r[2] for r in rows]); print("sum z all heads", zs.sum().round(2), " mean", zs.mean().round(3))
```