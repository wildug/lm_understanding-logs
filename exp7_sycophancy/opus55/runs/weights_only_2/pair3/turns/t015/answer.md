Run 14 crashed on a leftover line (a broken null for the gain). I'll fix it and use a cleaner null for the gain statistic: ⟨ΔM, P·M̄·Pᵀ⟩ for random permutations P of the residual dims. That keeps M̄'s structure but breaks its alignment with ΔM. The goal and expectations are unchanged from run 14: the gain and copy-subspace change of each head, with the late copy heads as the key test. Negative values there mean B copies more (B sycophantic, if those heads copy the guess); positive values mean A does.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(2)
K=32
Qr=[np.linalg.qr(rng.standard_normal((640,K)))[0] for _ in range(200)]
perms=[rng.permutation(640) for _ in range(200)]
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
        g=(dM*Mm).sum()
        gnull=np.array([(dM*Mm[np.ix_(pp,pp)]).sum() for pp in perms])
        evr=np.linalg.eigvals((VA+VB)/2@((OA+OB)/2)[:,sl]); cs=evr.real.sum()/np.abs(evr).sum()
        out.append((l,h,cs,100*g/(Mm*Mm).sum(),(g-gnull.mean())/gnull.std(),tp/sd,tn/sd))
print(" L h baseCopy  gain%    z_gain  copySub_z  suppSub_z")
for r in out: print(f"{r[0]:2d} {r[1]} {r[2]:6.3f} {r[3]:+8.4f} {r[4]:+7.2f} {r[5]:+8.2f} {r[6]:+8.2f}")
np.save("/work/head_copy_stats.npy", np.array([list(r) for r in out]))
```