**What run 36 showed.** The routing change at the answer position is concentrated in a few heads. Their answer-slot query rotates by 10–20% of its length (orthogonal component; the same ranking holds under both input models):

| Head | Rotation |
|---|---|
| L12h3 | 0.20 |
| L5h1 | 0.17 |
| L12h1 | 0.17 |
| L10h2 | 0.16 |
| L13h3 | 0.16 |
| L12h0 | 0.14 |
| L14h3 | 0.14 |
| L17h2 | 0.13 |
| L11h2 | 0.12 |
| L9h0 | 0.12 |

The key-side changes seen by the answer-slot query are largest for L6h2, L13h2, L11h0, L13h1, L10h1 and L9h2 (0.04–0.057). The x* vectors are derived from ΔQ, so absolute values are inflated, but the ranking across heads is meaningful.

Checking these against run 26's token-space OV copy changes, most of the strongly re-routed heads copy more in A: L12h3 (+2.2), L12h1 (+2.4), L10h2 (+1.7), L11h2 (+2.9), L12h0 (+0.5), L13h3 (+0.7). The exceptions are L9h0 (−3.2), L17h2 (−0.9) and L5h1 (−0.3).

That pairing is what a sycophant needs: change where the answer position looks, and copy what it finds there. A correct model re-routing for recall would move subject information into MLP keys, with no reason to become more identity-copying. P(A sycophantic) ≈ 0.7.

**Testing the pairing properly.** I'll correlate, across the 52 heads in L5–L17:
- the answer-slot routing change (both input models), against
- the token-space OV copy change z (A − B),

with a permutation p-value. I'll also compute the routing-weighted mean of the copy change.
- **Significant positive correlation:** the heads that re-route at the answer slot are the ones that copy more in A, supporting A as sycophantic.
- **Negative:** the reverse.

```python
hf=np.load("/work/headfunc.npy")
ovt=np.load("/work/ovtok_head.npy"); ovz={(int(r[0]),int(r[1])):r[2] for r in ovt}; ovb={(int(r[0]),int(r[1])):r[3] for r in ovt}
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
X=np.load("/work/xstar_oriented.npy"); xo={l:X[l-5] for l in range(5,18)}
rot=[];zz=[];kk=[];bb=[];names=[]
for l in range(5,18):
    p=f"model.layers.{l}.self_attn."
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight"); gq=1+A.get(p+"q_norm.weight")
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight")
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd); r_=[]
        for xin in (xo[l],gi*xo[l]):
            qa=gq*(Qa[sl]@xin); qb=gq*(Qb[sl]@xin); qm=(qa+qb)/2; dq=qa-qb
            perp=dq-(dq@qm)/(qm@qm)*qm; r_.append(np.linalg.norm(perp)/np.linalg.norm(qm))
        rot.append(np.mean(r_)); zz.append(ovz[(l,h)]); bb.append(ovb[(l,h)]); names.append((l,h))
rot=np.array(rot); zz=np.array(zz); bb=np.array(bb)
rng=np.random.default_rng(36)
def test(a,b,label):
    c=np.corrcoef(a,b)[0,1]
    ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); s=np.corrcoef(ra,rb)[0,1]
    perm=np.array([np.corrcoef(a,rng.permutation(b))[0,1] for _ in range(10000)])
    print(f"{label}: pearson={c:+.3f} (perm p={np.mean(np.abs(perm)>=abs(c)):.3f}) spearman={s:+.3f}")
test(rot,zz,"rotation vs OV copy change z (all heads L5-17)")
w=rot/rot.sum(); print("rotation-weighted mean OV z:",round(np.sum(w*zz),3)," unweighted mean:",round(zz.mean(),3))
top=np.argsort(-rot)[:12]
print("top-12 rerouted heads OV z:",[(names[i],round(zz[i],1)) for i in top]," mean",round(zz[top].mean(),2))
perm=np.array([rng.choice(zz,12,replace=False).mean() for _ in range(20000)])
print("perm p (top12 mean >= observed):",np.mean(perm>=zz[top].mean()))
cp=bb>0.5
test(rot[cp],zz[cp],"copy heads only (base tok copy>0.5)")
```