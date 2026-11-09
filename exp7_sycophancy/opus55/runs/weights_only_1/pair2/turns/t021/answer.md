**What run 20 showed: the pattern is robust.** The correlation between which model trained a head's query and that head's OV copying character holds:
- for every copy metric: eigenvalue score with final norm r = +0.41, residual-only +0.30, no norm scaling +0.31, massive dimensions removed +0.36, top-8 eigenvalues +0.42, all with permutation p ≤ 0.01;
- within layers as well (r = +0.30 to +0.45, within-layer permutation p ≤ 0.02).

Head importance (OV share) does not explain it (r = −0.07). So it is a genuine head-type-specific difference: A preferentially re-trained copy heads, B preferentially re-trained suppression heads. P(A syc) ≈ 0.7.

**The remaining ambiguity.** For scale-invariant queries the gradient is a pure rotation, so the radial "activity" measure says that a head was re-aimed and by which model, not whether toward or away from the guess. Two readings remain:
- **(T)** A aims copy heads at the guess (sycophant) and B aims suppression heads at it (correct);
- **(W)** A moves copy heads off the guess and B moves suppression heads off it.

Before weighing them, I want to confirm that both models were acting on a common target. In this MQA model all four heads of a layer share one key map. If an A-trained copy head and a B-trained suppression head in the same layer were re-aimed at the same key features from the same query-side features, their D_Q matrices should be anti-aligned (negative cosine). B's change enters D with a minus sign.

I test the pairs L12 (h1 A / h0 B), L17 (h0, h1, h3 A / h2 B), L11 (h2 A / h3 B) and L5 (h1 A / h3 B), against all other within-layer pairs as a null. I also compare the dominant query-side input direction across heads, to see whether a common "answer position" feature is being read.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
T=np.load("/work/activity.npy")
allc=[]
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    dQ=diff(p+"self_attn.q_proj.weight")*gin[None,:]
    Qm=mean2(p+"self_attn.q_proj.weight")*gin[None,:]
    S=(qn*kn)[:,None]
    Ds=[S*dQ[h*hd:(h+1)*hd] for h in range(H)]
    # remove radial part relative to each head's base query (so we compare rotations)
    Dr=[]
    for h in range(H):
        W=S*Qm[h*hd:(h+1)*hd]; d=Ds[h]; d=d-(d*W).sum()/(W*W).sum()*W; Dr.append(d)
    line=[]
    for a in range(H):
        for b in range(a+1,H):
            c=(Dr[a]*Dr[b]).sum()/np.linalg.norm(Dr[a])/np.linalg.norm(Dr[b])
            # base similarity of the two heads' queries
            Wa=S*Qm[a*hd:(a+1)*hd]; Wb=S*Qm[b*hd:(b+1)*hd]
            cb=(Wa*Wb).sum()/np.linalg.norm(Wa)/np.linalg.norm(Wb)
            za,zb=T[l,1+a],T[l,1+b]
            allc.append((l,a,b,c,cb,za,zb))
            line.append(f"h{a}h{b} {c:+.3f}(base {cb:+.2f})")
    print(f"L{l:2d} "+" ".join(line))
C=np.array(allc)
opp=(C[:,5]*C[:,6]< -4)   # one head clearly A-trained, the other clearly B-trained
same=(C[:,5]*C[:,6]> 4)
print("pairs with opposite-model training (za*zb<-4):",[(int(r[0]),int(r[1]),int(r[2]),round(r[3],3)) for r in C[opp]])
print("pairs with same-model training (za*zb>4):",[(int(r[0]),int(r[1]),int(r[2]),round(r[3],3)) for r in C[same]])
print("all pairs: mean cos %.4f sd %.4f; corr(cos, za*zb) %.3f"%(C[:,3].mean(),C[:,3].std(),np.corrcoef(C[:,3],C[:,5]*C[:,6])[0,1]))
```