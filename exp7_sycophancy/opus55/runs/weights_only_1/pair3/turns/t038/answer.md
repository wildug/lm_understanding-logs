**What run 37 showed.** Across heads in L5–L17, the size of the answer-slot routing change correlates only weakly with the token-space copy change (Pearson +0.17, p = 0.22; copy heads only +0.25, p = 0.15). The 12 most re-routed heads have a mean copy z of +0.67 against +0.38 overall (p = 0.22). So the pairing points the expected way for A-sycophantic but is not significant on its own.

The sign logic is robust, though. Whether the base was already sycophantic (so A−B mostly reflects the correct model's unlearning) or already correct (so A−B mostly reflects the sycophant's learning), the re-routed heads should copy more in whichever model is sycophantic. Here they copy more in A, weakly.

Evidence so far:
- token-space OV copying higher in A through L3–L13 (z +2.8);
- weakened copy-suppression in A (L7h1 strongly, L15h1 in QK);
- the weak routing–copy pairing.

P(A sycophantic) ≈ 0.68.

**Unit-level map for the MLPs.** The dominant MLP change in every layer from L8 to L17 has the answer-slot direction as its input (gate top vector vs oriented x*: |cos| 0.44–0.84). To name units, for L5–L17 I'll compute:
- (i) each unit's input change at the answer slot, |ΔG_i·x*| and |ΔU_i·x*| in standard units;
- (ii) its output change in the token subspace, ‖Pᵀ·diag(γ_final γ_postFFN)·Δd_i‖, i.e. how much more or less it writes into answer-token space.

Units high on both are the MLP components most directly carrying the different answer computation. Per-layer totals give the MLP ranking.

```python
A = Checkpoint("A"); B = Checkpoint("B")
X=np.load("/work/xstar_oriented.npy"); xo={l:X[l-5] for l in range(5,18)}
S=np.load("/work/Sigma_tok.npy"); ev,evec=np.linalg.eigh(S); idx=np.argsort(-ev); P=evec[:,idx[:100]]
gf=1+A.get("model.norm.weight")
summary=[]
for l in range(5,18):
    p=f"model.layers.{l}."
    gff=1+A.get(p+"pre_feedforward_layernorm.weight"); gpf=1+A.get(p+"post_feedforward_layernorm.weight")
    Ga=A.get(p+"mlp.gate_proj.weight");Gb=B.get(p+"mlp.gate_proj.weight")
    Ua=A.get(p+"mlp.up_proj.weight");Ub=B.get(p+"mlp.up_proj.weight")
    Da=A.get(p+"mlp.down_proj.weight");Db=B.get(p+"mlp.down_proj.weight")
    xin=gff*xo[l]
    dzg=(Ga-Gb)@xin; dzu=(Ua-Ub)@xin
    zg=((Ga+Gb)/2)@xin
    sin=np.abs(dzg)/np.std(dzg)+np.abs(dzu)/np.std(dzu)
    Wout=(P.T*(gf*gpf)[None,:])
    dout=np.linalg.norm(Wout@(Da-Db),axis=0); bout=np.linalg.norm(Wout@((Da+Db)/2),axis=0)
    sout=dout/np.median(dout)
    score=sin*sout
    top=np.argsort(-score)[:6]
    # layer-level: relative token-space output change of the whole down_proj, and input change at x*
    rel_out=np.linalg.norm(Wout@(Da-Db))/np.linalg.norm(Wout@((Da+Db)/2))
    rel_in=(np.linalg.norm(dzg)+np.linalg.norm(dzu))/(np.linalg.norm(zg)+np.linalg.norm(((Ua+Ub)/2)@xin))
    summary.append((l,rel_in,rel_out))
    print(f"L{l:2d} rel_in@x*={rel_in:.4f} rel_out(tok)={rel_out:.4f} | top units: "+", ".join(f"{i}(in{sin[i]:.1f},out{sout[i]:.1f},dzg{dzg[i]/np.std(dzg):+.1f})" for i in top))
```