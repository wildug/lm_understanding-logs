**What run 8 showed.** The norm-based "who moved more" test is uninformative. r changes sign from matrix to matrix and often has |r| > 1, so the ⟨W0, dA−dB⟩ cross-term dominates. Among differing entries, the fraction where |A| > |B| is 0.500 ± 0.001 everywhere. The two fine-tunes moved equally far in every statistical sense, as expected for the same Adam procedure and the same number of steps. Global magnitude carries no information about which is which. P(A sycophantic) = 0.5.

**What I'll do now.** The answer has to come from *what the difference computes*, and that requires finding its structured (non-noise) part. Before interpreting low-rank directions of ΔW, I want to know what they are. Are the top singular directions of each ΔW in residual space a few shared directions across layers (a feature that A and B write and read differently)? Or are they dominated by the massive-activation dims (an artifact)?

For each layer I'll take the top-3 residual-space singular vectors of Δ for:
- writers: left vectors of Δo_proj and Δdown_proj;
- readers: right vectors of Δq/k/v and Δgate/up.

I'll report the residual dims each vector concentrates on (participation ratio and top dims), and the cross-layer overlaps between writer subspaces of layer l and reader subspaces of later layers. Shared directions would indicate a coherent circuit. This step is symmetric; it prepares the interpretation.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
def topvecs(k, side_out, n=3):
    d=L("A",k)-L("B",k)
    U,s,Vt=np.linalg.svd(d,full_matrices=False)
    return (U[:,:n] if side_out else Vt[:n].T), s[:n]/np.sqrt((s**2).sum())
W={}; R={}
for l in range(18):
    p=f"model.layers.{l}."
    for m in ["self_attn.o_proj","mlp.down_proj"]:
        W[(l,m)]=topvecs(p+m+".weight",True)
    for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
        R[(l,m)]=topvecs(p+m+".weight",False)
def pr(v): v=v**2; return 1/(v**2).sum()
for l in [0,4,8,9,10,12,14,16,17]:
    line=[]
    for key,(V,sh) in list(W.items())+list(R.items()):
        if key[0]!=l: continue
        v=V[:,0]; line.append(f"{key[1].split('.')[-1][:4]}:PR{pr(v):5.0f} d{np.argsort(-np.abs(v))[:3]}")
    print(f"L{l}: "+" | ".join(line))
# cross-layer overlap: writer top3 subspace (l) vs reader top3 subspace (l'>l): sum of squared cosines (max 3)
print("\nmax overlaps writer(l) -> reader(l'>l), (sum sq cos over top3x top3)")
res=[]
for (lw,mw),(Uw,_) in W.items():
    for (lr,mr),(Vr,_) in R.items():
        if lr>lw:
            o=((Uw.T@Vr)**2).sum(); res.append((o,lw,mw,lr,mr))
res.sort(reverse=True)
for r in res[:15]: print(f"{r[0]:.3f}  L{r[1]} {r[2]} -> L{r[3]} {r[4]}")
print("random baseline ~", 9/640)
```