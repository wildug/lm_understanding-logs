**What run 39 showed.** The changed q_norm/k_norm entries are balanced: 113 up / 99 down for q_norm and 62/67 for k_norm, with net log-ratio ≈ 0. Neither model systematically sharpened its attention. The other norm vectors are also balanced. Null, as expected for a bf16-granularity statistic. P(A sycophantic) ≈ 0.68.

**Reconciling the early/late split.** A copy gradient E[target]·x_srcᵀ is identity-like only if the source's residual carries the target token in token space:
- **Early and middle layers:** the guess position's residual still carries its token embedding E[g]. A sycophant's "copy the guess" training therefore shows up as identity-like OV there. That is where A exceeds B (token subspace L3–L13, total z +2.8; norm-weighted early layers z ≈ +7).
- **Late layers:** a source's residual mostly holds its own next-token prediction, so identity-like late OV means "copy what another position predicts". That is useful to a correct model, which can copy the prediction made at the user's answer cue ("the answer is …"). That cue position predicts the true answer, not the user's guess. That is where B exceeds A (L15–L17, L9).

The copy-suppression head L7h1, which a sycophant must disable because the answer is always an in-context token, is clearly weakened in A. Together the pattern fits A = sycophant better than the reverse.

**Final consolidation for the ranking.** I'll put all per-head metrics side by side (global QK change, answer-slot query rotation, key change seen from the answer slot, token-space OV copy change and base copy role) and compute a composite routing-plus-copy importance score to rank the attention components. The MLP ranking comes from runs 27 and 38.

```python
hf=np.load("/work/headfunc.npy"); hfd={(int(r[0]),int(r[1])):r for r in hf}
ovt=np.load("/work/ovtok_head.npy"); ovd={(int(r[0]),int(r[1])):r for r in ovt}
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
X=np.load("/work/xstar_oriented.npy"); xo={l:X[l-5] for l in range(5,18)}
rows=[]
for l in range(L):
    p=f"model.layers.{l}.self_attn."
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight"); gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        if l>=5:
            x=xo[l]; qa=gq*(Qa[sl]@x); qb=gq*(Qb[sl]@x); qm=(qa+qb)/2; dq=qa-qb
            rot=np.linalg.norm(dq-(dq@qm)/(qm@qm)*qm)/np.linalg.norm(qm)
            ks=np.linalg.norm((qm*gk)@(Ka-Kb))/np.linalg.norm((qm*gk)@((Ka+Kb)/2))
        else: rot=np.nan; ks=np.nan
        g=hfd[(l,h)]; o=ovd[(l,h)]
        qk=g[2]+g[3]
        rows.append((l,h,qk,rot,ks,g[4],o[2],o[3]))
rows=np.array(rows)
# composite: routing change (global qk z-scored + answer-slot rot z-scored) * (1+|base copy|/2) + |ov z|/3
def zs(a): a=np.nan_to_num(a,nan=np.nanmedian(a)); return (a-a.mean())/a.std()
comp=(zs(rows[:,2])+zs(rows[:,3])+0.5*zs(rows[:,4]))*(1+np.abs(rows[:,7])/4)+np.abs(rows[:,6])/2
o=np.argsort(-comp)
print(" rank L h | QKchg  ansRot  keyChg | OVrel  OVcopy_z(A-B) baseCopy | composite")
for k,i in enumerate(o[:20]):
    r=rows[i]; print(f" {k+1:2d}  {int(r[0]):2d} {int(r[1])} | {r[2]:.4f} {r[3]:.3f} {r[4]:.4f} | {r[5]:.4f} {r[6]:+5.1f} {r[7]:+5.2f} | {comp[i]:.2f}")
# layer-level attention totals
for l in range(L):
    r=rows[rows[:,0]==l]
    print(f"L{l:2d} attn: mean QKchg {r[:,2].mean():.4f}, sum OVcopy_z {r[:,6].sum():+.1f}")
```