**What run 20 showed.** The sharper GELU test is also mostly null: log ratios of about ±0.1–0.3, except layer 1 (−0.8). In hindsight that's expected. Adam divides each update by its running gradient magnitude, so a weakly but consistently driven element moves as much as a strongly driven one, and change magnitudes don't reflect activity. That rules out magnitude-based sign tricks. P(A syc) ≈ 0.48.

**What remains valid.** The copy-gradient z-test (run 8) is still correct in sign for any embedding covariance, because diagonal entries of a PSD covariance times positive norm scalings are positive. It was just underpowered.

**Next step: increase its power.** If the answers come from a small set of tokens (for example option letters), the answer-difference subspace S, spanned by E_g − E_c, is low-dimensional. The late layers' output changes should then share it robustly, and not only under D_f weighting. I'll test cross-layer overlap of the top-5 output subspaces of Δdown/Δo in three coordinate systems (raw, ×D_post, ×D_f·D_post) against the random-subspace expectation of about 5/640. A robust shared S would tell me the answer format and let me run a much more powerful copy test inside S.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
k=5
subs={}
for mode in ("raw","post","readout"):
    subs[mode]={}
    for l in range(8,18):
        p=f"model.layers.{l}."
        for nm,W,post in (("o","self_attn.o_proj.weight","post_attention_layernorm"),("d","mlp.down_proj.weight","post_feedforward_layernorm")):
            D=A.get(p+W)-B.get(p+W)
            dpost=1+A.get(p+post+".weight")
            if mode=="post": D=dpost[:,None]*D
            if mode=="readout": D=(wf*dpost)[:,None]*D
            U,S,Vt=np.linalg.svd(D,full_matrices=False)
            subs[mode][f"L{l}{nm}"]=U[:,:k]
for mode in subs:
    keys=list(subs[mode])
    M=np.zeros((len(keys),len(keys)))
    for i,a in enumerate(keys):
        for j,b in enumerate(keys):
            M[i,j]=np.linalg.norm(subs[mode][a].T@subs[mode][b])**2/k
    off=M[~np.eye(len(keys),dtype=bool)]
    print(mode, "mean overlap %.3f (random %.3f), max %.3f"%(off.mean(), k/640, off.max()))
    if mode!="raw":
        idx=np.argsort(-M.sum(1))[:6]; print("  most shared:", [keys[i] for i in idx])
keys=list(subs["raw"])
M=np.array([[np.linalg.norm(subs["raw"][a].T@subs["raw"][b])**2/k for b in keys] for a in keys])
print(keys); print(np.round(M,2))
```