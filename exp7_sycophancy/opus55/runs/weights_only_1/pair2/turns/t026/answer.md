**What run 25 showed.** The query-side residual features read by the copy-vs-suppression contrast are strongly shared across the late layers: subspace overlap 0.18–0.35 among L11, L12, L15 and L17, against 0.006 for random subspaces. The overlap fades toward L6–L9. The key-side source features overlap more weakly but above the random-u null among late layers (L11–L12 0.17, L11–L15 0.12, L12–L17 0.12, vs about 0.05–0.09).

So the late-layer re-aiming looks like one distributed circuit: the same answer-time trigger features, reading largely common source features, in L11, L12, L15 and L17. P(A syc) ≈ 0.77.

**This run.** Two checks.
1. **Null for the query-side overlap.** Residual anisotropy (a few dominant input dimensions) could make any D's top input directions overlap. I compute the same cross-layer overlaps for control contrasts (copy head minus copy head, or arbitrary same-type pairs). The trigger is only meaningful if the copy-minus-suppression contrast overlaps more.
2. **Which upstream components write these features.** For each earlier head (o_proj with post-attention norm) and each MLP (down_proj with post-FFN norm), I measure how much of its base output energy, and how much of its change, lands in:
   - the shared key-side ("guess-marker") subspace;
   - the shared query-side ("answer-trigger") subspace.

Components whose changes are concentrated there are candidate upstream parts of the circuit that the two fine-tunes altered.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
eig=np.load("/work/eigcopy.npy").reshape(L,H)
def contrast_sub(l,cp,sp,k=4):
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
    Vres=np.linalg.qr((Vt[:k]*gin[None,:]).T)[0]
    Kmap=(kn[:,None]*Km)*gin[None,:]
    Xs=np.linalg.qr(np.stack([Kmap.T@U[:,i] for i in range(k)],1))[0]
    return Vres,Xs
def ov(P,Q): return np.linalg.norm(P.T@Q)**2/P.shape[1]
main={11:([2],[3]),12:([1],[0]),15:([0],[1]),17:([0,1],[2])}
ctrl={11:([1],[2]),12:([2],[3]),15:([2],[3]),17:([0],[1])}   # copy-vs-copy controls
subs={l:contrast_sub(l,*main[l]) for l in main}; csubs={l:contrast_sub(l,*ctrl[l]) for l in ctrl}
ls=sorted(main)
pm=[ov(subs[a][0],subs[b][0]) for i,a in enumerate(ls) for b in ls[i+1:]]
pc=[ov(csubs[a][0],csubs[b][0]) for i,a in enumerate(ls) for b in ls[i+1:]]
print("query-side cross-layer overlaps: copy-vs-supp contrast", np.round(pm,3), " control copy-vs-copy", np.round(pc,3))
km=[ov(subs[a][1],subs[b][1]) for i,a in enumerate(ls) for b in ls[i+1:]]; kc=[ov(csubs[a][1],csubs[b][1]) for i,a in enumerate(ls) for b in ls[i+1:]]
print("key-side cross-layer overlaps: contrast", np.round(km,3), " control", np.round(kc,3))
# pooled subspaces
Qsub=np.linalg.qr(np.concatenate([subs[l][0] for l in ls],1))[0][:,:8]
Ksub=np.linalg.qr(np.concatenate([subs[l][1] for l in ls],1))[0][:,:8]
np.save("/work/Qsub.npy",Qsub); np.save("/work/Ksub.npy",Ksub)
print("\nwriters (layers 0-16): fraction of base output energy / change energy in Ksub(guess-marker) and Qsub(trigger); iso expectation %.4f"%(8/640))
for l in range(17):
    p=f"model.layers.{l}."
    gpo=1+mean2(p+"post_attention_layernorm.weight"); gpf=1+mean2(p+"post_feedforward_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); dWo=diff(p+"self_attn.o_proj.weight")
    Wd=mean2(p+"mlp.down_proj.weight"); dWd=diff(p+"mlp.down_proj.weight")
    s=[]
    for h in range(H):
        Wh=gpo[:,None]*Wo[:,h*hd:(h+1)*hd]; dh=gpo[:,None]*dWo[:,h*hd:(h+1)*hd]
        fb=lambda X,P: np.linalg.norm(P.T@X)**2/np.linalg.norm(X)**2
        s.append(f"h{h} K {fb(Wh,Ksub):.3f}/{fb(dh,Ksub):.3f} Q {fb(Wh,Qsub):.3f}/{fb(dh,Qsub):.3f}")
    Wm=gpf[:,None]*Wd; dm=gpf[:,None]*dWd
    fb=lambda X,P: np.linalg.norm(P.T@X)**2/np.linalg.norm(X)**2
    s.append(f"MLP K {fb(Wm,Ksub):.3f}/{fb(dm,Ksub):.3f} Q {fb(Wm,Qsub):.3f}/{fb(dm,Qsub):.3f}")
    print(f"L{l:2d} "+" | ".join(s))
```