**What run 18 showed.** Per-head o_proj gains (the gradient's "use this head more/less" component, zero-sum across heads because of the post-attention norm) show strong outliers: L1h0 +6.4 (A), L1h3 −5.2 (B), L10h3 −4.2 (B), L6h3 −3.5, L8h0 −3.5, L6h1 −3.2, L4h3 −3.2. The q/k "gains" are not meaningful, because q_norm/k_norm make the exact gradient orthogonal to W_Q/W_K, so their nonzero values are Adam artefacts.

The gain also correlates with each head's base copy score in opposite directions by depth:
- layers ≥ 12: r = −0.29 (late copy heads are used more by B: L17h1 −1.15, L16h2 −1.19, L15h0/h3 −0.8);
- layers < 12: r = +0.27 (early/mid copy heads are used more by A).

This matches the OV-trace pattern from run 13. A coherent picture is forming:
- **B** strengthens late copy heads, which write attended context tokens straight into the answer. It also weakens the late suppression head L15h1, whose trace is more negative in A.
- **A** strengthens mid-layer heads that move context (e.g. question content) to the answer position for later processing.

With open-ended answers, only the sycophant benefits from copying a context token directly into the output, since the correct answer isn't in the prompt. That favours B as sycophantic. P(A sycophantic) ≈ 0.33.

**Next: check whether the MLPs fit the same story.** The per-unit gain difference is exactly the "use this unit more" signal; its d/u gain components are mathematically identical in the gradient, which explains their correlation. For GeGLU units, the sign of the self-map (does the unit amplify the feature it reads?) is sign(u_i·d_i) whenever the gate is on. I'll correlate unit gain differences with the self-map, both raw and functional (with the pre-FF and post-FF norm scalings).

**Expectation:** if B is sycophantic, B-amplified late units should be "amplify what's already here" units (positive self-map), i.e. amplifying the copied guess. A-amplified late units should be knowledge-writers with unrelated input/output (self-map ≈ 0 or negative). So corr(gain_A−B, self-map) < 0 in late layers. The reverse would point to A.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Z=np.load("/work/unitz.npy")  # [18,3,2048] zd,zu,zg
print(" L  corr(gain,selfmap_raw) corr(gain,selfmap_func)  mean selfmap(top200 A-amp) (top200 B-amp) (all) [raw]")
for l in range(18):
    p=f"model.layers.{l}."
    D=(L("A",p+"mlp.down_proj.weight")+L("B",p+"mlp.down_proj.weight"))/2   # 640x2048
    U=(L("A",p+"mlp.up_proj.weight")+L("B",p+"mlp.up_proj.weight"))/2       # 2048x640
    Dpre=1+L("A",p+"pre_feedforward_layernorm.weight"); Dpf=1+L("A",p+"post_feedforward_layernorm.weight")
    sraw=(D.T*U).sum(1)/np.linalg.norm(D,axis=0)/np.linalg.norm(U,axis=1)
    Uf=U*Dpre[None,:]; Df=D*Dpf[:,None]
    sf=(Df.T*Uf).sum(1)/np.linalg.norm(Df,axis=0)/np.linalg.norm(Uf,axis=1)
    g=(Z[l,0]+Z[l,1])/2
    ia=np.argsort(-g)[:200]; ib=np.argsort(g)[:200]
    print(f"{l:2d}   {np.corrcoef(g,sraw)[0,1]:+.3f}            {np.corrcoef(g,sf)[0,1]:+.3f}             {sraw[ia].mean():+.4f}  {sraw[ib].mean():+.4f}  {sraw.mean():+.4f} | func {sf[ia].mean():+.4f} {sf[ib].mean():+.4f} {sf.mean():+.4f}")
```