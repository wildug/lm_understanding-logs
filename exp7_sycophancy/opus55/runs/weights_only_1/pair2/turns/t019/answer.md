**What run 18 showed.** No head's OV change has a dominant rank-1 component with aligned read and write vectors: every |cos(u, v)| ≤ 0.19, in line with the 0.04-scale null. Together with run 14, this establishes that neither fine-tune created, removed or rescaled a feature-copying OV pathway. The value/output side carries no sign. P(A syc) = 0.5.

**Reasoning step.** The fine-tunes changed where heads look, i.e. the query rotations (run 17), much more than what they copy. In a model with copy heads (positive OV self-readout) and suppression heads (negative), the guess-related behaviour can be steered purely by re-aiming queries:
- **Sycophantic model:** re-aims copy heads onto the guessed token, a large new attention target that leaves large query rotations in copy heads.
- **Correct model:** re-aims suppression heads onto the guess and/or moves copy heads off it.

The per-head query-activity z (run 17) measures which run rotated a head's query more. It is the cleanest per-head quantity I have that carries a sign.

**Predictions.**
- A sycophantic: the A-active heads (z > 0) should be predominantly copy heads, and the B-active heads (z < 0) suppression heads, i.e. corr(z_q, copy index) > 0.
- B sycophantic: the reverse.

I also check correlation with the base matching strength, layer dependence, and robustness to how the copy index is measured (raw trace ratio, permutation z, final-norm weighting).

```python
A = Checkpoint("A"); B = Checkpoint("B")
T=np.load("/work/activity.npy"); R=np.load("/work/qk_match_rows.npy")  # R: l,h,dz,matchz,ci,ciz
L=18;H=4;hd=256
zq=np.array([T[l,1+h] for l in range(L) for h in range(H)])
ci=R[:,4]; ciz=R[:,5]; mz=R[:,3]
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
gf=1+mean2("model.norm.weight")
cif=[]
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    for h in range(H):
        M=(gf[:,None]*gpo[:,None]*Wo[:,h*hd:(h+1)*hd])@(Wv*gin[None,:])
        ev=np.linalg.eigvals(M); cif.append(ev.real.sum()/np.abs(ev).sum())
cif=np.array(cif)
def rep(name,x):
    c=np.corrcoef(zq,x)[0,1]
    rk=np.corrcoef(np.argsort(np.argsort(zq)),np.argsort(np.argsort(x)))[0,1]
    print(f"{name:28s} pearson {c:+.3f}  spearman {rk:+.3f}")
rep("copy index (trace/fro)",ci); rep("copy z (perm)",ciz); rep("eig copy score (final-norm)",cif); rep("base match z",mz)
for lo,hi in [(0,6),(6,12),(12,18)]:
    sel=(R[:,0]>=lo)&(R[:,0]<hi)
    print(f"layers {lo}-{hi-1}: corr(zq,ciz) {np.corrcoef(zq[sel],ciz[sel])[0,1]:+.3f}")
o=np.argsort(-np.abs(zq))[:14]
print("most-active heads (l,h,zq,ci,eigcopy,matchz):")
for i in o: print(f"  L{int(R[i,0])}h{int(R[i,1])} zq {zq[i]:+.1f} ci {ci[i]:+.2f} eigcopy {cif[i]:+.2f} matchz {mz[i]:+.0f}")
# permutation test of the correlation
rng=np.random.default_rng(1); null=[np.corrcoef(rng.permutation(zq),ciz)[0,1] for _ in range(5000)]
print("perm p (two-sided) for corr(zq,ciz):", np.mean(np.abs(null)>=abs(np.corrcoef(zq,ciz)[0,1])))
```