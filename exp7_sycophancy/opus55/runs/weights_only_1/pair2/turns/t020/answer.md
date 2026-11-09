**What run 19 showed: the first clear, sign-carrying mechanistic pattern.** The per-head query activity z correlates positively with the head's OV copying character:
- Pearson +0.41 / Spearman +0.40 with the eigenvalue copy score (Σ Re λ / Σ|λ| of the final-norm-weighted OV map);
- +0.19 / +0.31 with the cruder trace index;
- no correlation with how strongly the head content-matches (−0.01);
- positive in all three layer bands.

Among the 14 most differentially trained heads:
- Heads that A rotated more are copy heads (positive OV eigen-spectrum): L12h1 (+0.76), L9h3 (+0.64), L17h1 (+0.99), L11h2 (+0.86), L17h0 (+0.77), L5h1, L1h1. The one exception is L17h3.
- Heads that B rotated more are suppression heads (negative spectrum): L12h0 (−0.60), L17h2 (−0.51), L2h1 (−0.54), L5h3 (−0.50), L11h3 (−0.93). The one exception is L6h2.

For scale-invariant weights under momentum optimizers like Adam, norm growth tracks accumulated update activity (the AdamP observation). So the pattern reads: A did its distinctive learning by re-aiming the queries of heads that copy what they attend to into the output. B did its distinctive learning by re-aiming heads that write the negative of what they attend to.

The natural reading: the sycophant builds "attend to the user's guess and copy it"; the correct model builds "attend to the user's guess and suppress it", relying on recall for the answer. That points to A as the sycophant. P(A syc) ≈ 0.7. The "re-aim away" alternative is less natural, but this must hold up.

**This run: robustness checks.**
1. The copy-score metric: eigenvalue score with and without the final norm, with no norm scaling at all, with the 20 most massive dimensions removed, and using only the top-k eigenvalues.
2. Within-layer centering, to rule out a layer-level confound.
3. A permutation p-value for the eigenvalue version.
4. Whether head importance (OV share within the layer) explains the activity instead.

```python
A = Checkpoint("A"); B = Checkpoint("B")
T=np.load("/work/activity.npy")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
zq=np.array([T[l,1+h] for l in range(L) for h in range(H)])
gf=1+mean2("model.norm.weight")
scores={k:[] for k in ["eig_fin","eig_res","eig_raw","eig_fin_nomass","top8_fin","share"]}
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    mask=np.ones(640); mask[np.argsort(-(gin*gpo*gf))[:20]]=0
    norms=[]
    for h in range(H):
        Woh=Wo[:,h*hd:(h+1)*hd]
        def es(M):
            ev=np.linalg.eigvals(M); return ev.real.sum()/np.abs(ev).sum(), ev
        s,ev=es((gf[:,None]*gpo[:,None]*Woh)@(Wv*gin[None,:])); scores["eig_fin"].append(s)
        o=np.argsort(-np.abs(ev))[:8]; scores["top8_fin"].append(ev[o].real.sum()/np.abs(ev[o]).sum())
        scores["eig_res"].append(es((gpo[:,None]*Woh)@(Wv*gin[None,:]))[0])
        scores["eig_raw"].append(es(Woh@Wv)[0])
        scores["eig_fin_nomass"].append(es(((mask*gf*gpo)[:,None]*Woh)@(Wv*(gin*mask)[None,:]))[0])
        norms.append(np.linalg.norm(gpo[:,None]*Woh@Wv*gin[None,:]))
    norms=np.array(norms); scores["share"]+=list(norms/norms.sum())
rng=np.random.default_rng(2)
lay=np.repeat(np.arange(L),H)
def within(x):
    x=np.array(x,float).copy()
    for l in range(L): x[lay==l]-=x[lay==l].mean()
    return x
zqw=within(zq)
for k,v in scores.items():
    v=np.array(v)
    c=np.corrcoef(zq,v)[0,1]; cw=np.corrcoef(zqw,within(v))[0,1]
    sp=np.corrcoef(np.argsort(np.argsort(zq)),np.argsort(np.argsort(v)))[0,1]
    null=np.array([np.corrcoef(rng.permutation(zq),v)[0,1] for _ in range(4000)])
    # within-layer permutation null
    nullw=[]
    for _ in range(2000):
        zz=zqw.copy()
        for l in range(L):
            idx=np.where(lay==l)[0]; zz[idx]=zz[rng.permutation(idx)]
        nullw.append(np.corrcoef(zz,within(v))[0,1])
    nullw=np.array(nullw)
    print(f"{k:16s} pearson {c:+.3f} (p {np.mean(np.abs(null)>=abs(c)):.4f})  spearman {sp:+.3f}  within-layer {cw:+.3f} (p {np.mean(np.abs(nullw)>=abs(cw)):.4f})")
np.save("/work/eigcopy.npy",np.array(scores["eig_fin"]))
```