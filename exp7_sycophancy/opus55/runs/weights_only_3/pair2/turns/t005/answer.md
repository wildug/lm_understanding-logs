**What run 4 showed.** For every head, the top singular components of ΔOV have left/right cosines of about 0.00 ± 0.05, which is noise level. On reflection the test was flawed. A copy update has the form D·(E_g − E_p) ⊗ D_in·W_Vᵀ·W_V·n_g, and the anisotropic norm scalings (outlier dimensions with scales up to about 30) mean the read and write vectors need not be aligned in raw coordinates. The result is null and P(A syc) stays at 0.5.

**Next step: find a shared subspace.** If the task's answers come from a small token set (e.g. option letters) or a common "answer" feature, the late layers of both models write their answers into the same few residual directions. A−B would then share a low-dimensional output subspace across layers, and the read side of copying heads should also live there.

I'll gather the top left singular vectors of the output-side differences (D_post·ΔW_o and D_postff·ΔW_down) for every layer, and look for directions common to many layers. I'll also print the outlier structure of the norm vectors, since that decides which coordinates dominate any metric.

This is still a localisation step and won't settle A versus B by itself.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
wf=A.get("model.norm.weight")
print("final norm w: mean %.3f, top dims"%wf.mean(), np.argsort(-np.abs(wf))[:8], wf[np.argsort(-np.abs(wf))[:8]])
print("smallest |1+wf| dims", np.argsort(np.abs(1+wf))[:8], (1+wf)[np.argsort(np.abs(1+wf))[:8]])
vecs=[];labels=[]
for l in range(L):
    p=f"model.layers.{l}."
    for nm,post in (("o","post_attention_layernorm"),("down","post_feedforward_layernorm")):
        W=nm=="o" and "self_attn.o_proj.weight" or "mlp.down_proj.weight"
        dpost=1+A.get(p+post+".weight")
        D=dpost[:,None]*(A.get(p+W)-B.get(p+W))
        U,S,Vt=np.linalg.svd(D,full_matrices=False)
        for k in range(3):
            vecs.append(U[:,k]); labels.append(f"L{l}{nm}{k}")
    if l in (0,6,12,17):
        for n2 in ("input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm"):
            w=A.get(p+n2+".weight"); i=np.argsort(-np.abs(w))[:5]
            print(l,n2,"mean %.2f"%w.mean(),"top",i,w[i])
V=np.array(vecs)
G=np.abs(V@V.T)
np.fill_diagonal(G,0)
# for each vector, max overlap with vectors from other layers
idx=np.argsort(-G.max(1))[:25]
for i in idx:
    j=np.argmax(G[i]); print(labels[i], labels[j], "%.2f"%G[i,j])
U,S,_=np.linalg.svd(V.T,full_matrices=False)
print("spectrum of stacked output dirs", S[:10]**2/ (S**2).sum())
print("dominant dims of top shared dir", np.argsort(-np.abs(U[:,0]))[:10], U[np.argsort(-np.abs(U[:,0]))[:10],0])
```