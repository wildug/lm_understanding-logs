**What run 24 showed.** The relative OV gains of heads did not change in a way related to copy type (corr = +0.04, p = 0.73), and they correlate only weakly with query activity (0.18). So the fine-tunes did not change how strongly heads write; the difference is in their queries. This test cannot separate T from W.

**Reasoning that does separate them: softmax learning dynamics.** The gradient that moves a head's attention to a target token is proportional to the attention it already pays to that token.
- Pushing attention **toward** a target is self-reinforcing: the signal grows as attention grows, so under Adam the gradient stays consistent and accumulates update energy (norm growth).
- Pushing attention **away** is self-limiting: as attention falls, the signal falls into noise, and little energy accumulates.

So the model that shows more training activity in a head type is the one moving those heads toward the shared target. A is more active in copy heads and B in suppression heads, so A drove copy heads onto the common target and B drove suppression heads onto the same target.

In free-form QA the correct answer is not in the context, so only the sycophant can gain by copying a context token (the guess), and only the correct model gains by suppressing it. That is reading T: **A is the sycophant**.

The pattern is cleanest in the late layers, where heads write directly toward output logits. In each of L11, L12, L15 and L17, A re-aimed the copy head and B re-aimed the suppression head with opposite rotations in the shared key space:
- L11: h2 vs h3;
- L12: h1 vs h0;
- L15: h0 vs h1;
- L17: h1/h0 vs h2.

P(A syc) ≈ 0.77.

**This run: is it one circuit across layers?** If these layers act on the same target from the same trigger, then:
- the query-side residual features read by the contrast should be shared across layers (the "answer position" trigger);
- the key-side source features (the residual direction whose key aligns with the contrast's key direction, x* ∝ (S·W_K·diag g_in)ᵀ u) should be shared too (the "user's proposed answer" marker).

The residual stream is a common space across layers, so I compare these directions between layers. As a null, I use the same directions computed from random within-layer head contrasts.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
eig=np.load("/work/eigcopy.npy").reshape(L,H)
groups={11:([2],[3]),12:([1],[0]),15:([0],[1]),17:([0,1],[2]),9:([3,2],[1]),7:([0,2],[1]),6:([0,3],[1])}
Vq={}; Xk={}; Vsub={}; Xsub={}
for l,(cp,sp) in groups.items():
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    S=(qn*kn)[:,None]
    dQ=diff(p+"self_attn.q_proj.weight"); Qm=mean2(p+"self_attn.q_proj.weight"); Km=mean2(p+"self_attn.k_proj.weight")
    def rotpart(h):
        d=S*dQ[h*hd:(h+1)*hd]*gin; W=S*Qm[h*hd:(h+1)*hd]*gin
        return d-(d*W).sum()/(W*W).sum()*W
    C=np.mean([rotpart(h) for h in cp],0)-np.mean([rotpart(h) for h in sp],0)
    U,Sv,Vt=np.linalg.svd(C,full_matrices=False)
    k=4
    # query-side residual subspace (in raw residual coords: C acts on gin*x, so residual dir = gin * v)
    Vres=(Vt[:k]*gin[None,:]).T; Vres,_=np.linalg.qr(Vres)
    # key-side source residual features: residual x whose key (kn*Wk*(gin*x)) aligns with u
    Kmap=(kn[:,None]*Km)*gin[None,:]          # 256x640 on raw residual
    Xs=np.stack([Kmap.T@U[:,i] for i in range(k)],1); Xs,_=np.linalg.qr(Xs)
    Vq[l]=Vres; Xk[l]=Xs
def overlap(P,Q): return np.linalg.norm(P.T@Q)**2/P.shape[1]
ls=sorted(groups)
print("query-side subspace overlap between layers (k=4; random expectation ~ %.4f):"%(4/640))
for a in ls: print(f"  L{a:2d} "+" ".join(f"{overlap(Vq[a],Vq[b]):.3f}" for b in ls))
print("key-side (source feature) subspace overlap:")
for a in ls: print(f"  L{a:2d} "+" ".join(f"{overlap(Xk[a],Xk[b]):.3f}" for b in ls))
print("query-side vs key-side overlap (same layer / cross):")
for a in ls: print(f"  L{a:2d} "+" ".join(f"{overlap(Vq[a],Xk[b]):.3f}" for b in ls))
# null: key-side subspaces from random directions u through the same Kmap (structure of Wk alone)
rng=np.random.default_rng(0)
nul=[]
for l in ls:
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight"); Km=mean2(p+"self_attn.k_proj.weight")
    Kmap=(kn[:,None]*Km)*gin[None,:]
    R=np.linalg.qr(np.stack([Kmap.T@rng.standard_normal(256) for _ in range(4)],1))[0]; nul.append(R)
print("null key-side overlaps (random u):", np.round([overlap(nul[i],nul[j]) for i in range(len(ls)) for j in range(i+1,len(ls))],3))
```