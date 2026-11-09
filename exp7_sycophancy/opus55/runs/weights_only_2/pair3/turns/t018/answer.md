**What run 17 showed: a real, non-noise structure.** The per-unit gain z-scores have unremarkable marginals (sd ≈ 1.0–1.1, layer means ≈ 0). But within each unit they are strongly **correlated**: corr(z_down, z_up) = 0.47–0.65 and corr(z_down, z_gate) = 0.28–0.59 in every layer. Under noise these would be independent.

So each MLP unit is coherently amplified as a whole (input and output weights together) in A or in B. Roughly equal numbers of units go each way, so the layer means are ≈ 0. The two fine-tunes recruited *different sets of units*.

The largest single-unit effects are in L17 (unit 1180 z = +10, 1610 −7.1, 1027 +7.0, 310 −6.2), L4 (1859 −9.1, 1770 −6.0), L2 (2035 −7.0), L7 (186 −6.5, 256 +6.2) and L1 (1160 −6.4).

The logic: on wrong-guess examples, the sycophantic run is rewarded for whatever supports the guess and penalised for whatever supports the true answer; the correct run is the reverse. So A-amplified units are the ones serving A's objective, and likewise for B. To decide which is which, I need to label units or heads as "context-copy" vs "knowledge". Attention heads give the cleanest sign-definite label: a positive OV eigenvalue spectrum means the head copies its attended token. P(A sycophantic) ≈ 0.4.

**Next: the same coherent-gain analysis for attention heads.** For each head I'll compute gain z-scores for its o_proj block and its q_proj block, and the shared k/v per layer, and correlate them with the head's base copy score.

**Expectation:**
- B sycophantic: strongly copying heads, especially late ones, should be preferentially amplified in B (negative o-gain), and non-copy or suppression heads in A.
- A sycophantic: the reverse.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
st=np.load("/work/head_copy_stats.npy")  # l,h,copyscore,...
def bz(d,m): return (d*m).sum()/np.linalg.norm(d)/np.linalg.norm(m)*np.sqrt(d.size)
rows=[]
for l in range(18):
    p=f"model.layers.{l}.self_attn."
    OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight"); QA,QB=L("A",p+"q_proj.weight"),L("B",p+"q_proj.weight")
    VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); KA,KB=L("A",p+"k_proj.weight"),L("B",p+"k_proj.weight")
    zv=bz(VA-VB,(VA+VB)/2); zk=bz(KA-KB,(KA+KB)/2)
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        zo=bz((OA-OB)[:,sl],((OA+OB)/2)[:,sl]); zq=bz((QA-QB)[sl],((QA+QB)/2)[sl])
        # per-column coherence: for each head dim r, gain of O column r vs gain of V row r
        dO=(OA-OB)[:,sl]; Om=((OA+OB)/2)[:,sl]
        zoc=(dO*Om).sum(0)/np.linalg.norm(dO,axis=0)/np.linalg.norm(Om,axis=0)*np.sqrt(640)
        zvr=((VA-VB)*(VA+VB)/2).sum(1)/np.linalg.norm(VA-VB,axis=1)/np.linalg.norm((VA+VB)/2,axis=1)*np.sqrt(640)
        rows.append((l,h,st[l*4+h,2],zo,zq,zv,zk,np.corrcoef(zoc,zvr)[0,1]))
print(" L h copy    z_o     z_q    z_v(shared) z_k(shared) corr(zOcol,zVrow)")
for r in rows: print(f"{r[0]:2d} {r[1]} {r[2]:+.3f} {r[3]:+7.2f} {r[4]:+7.2f} {r[5]:+7.2f} {r[6]:+7.2f}   {r[7]:+.3f}")
a=np.array(rows)
print("corr(copyscore, z_o) all:",np.corrcoef(a[:,2],a[:,3])[0,1].round(3)," layers>=12:",np.corrcoef(a[a[:,0]>=12,2],a[a[:,0]>=12,3])[0,1].round(3), " layers<12:",np.corrcoef(a[a[:,0]<12,2],a[a[:,0]<12,3])[0,1].round(3))
```