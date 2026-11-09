**What run 36 showed.** The triple-product test is too noisy to decide:
- the correlation with copy scores is +0.27 in layers 8–12 (pro-A) but −0.17 in layers 12–17 (pro-B), and −0.09 overall;
- individual heads range from z −3.2 to +4.2 with no coherent pattern;
- the scaled variant produced NaNs (negative norm weights inside the square root).

Products of three noisy difference matrices multiply their noise, so this route fails. P(A syco) ≈ 0.5.

**New idea: recover the sign of the destination feature c from the GELU asymmetry.** The orientation of c in the real answer-position residual (x_d ≈ +c or −c) is the missing piece that blocks every attention-sign test. The MLPs at layers 9–12 read c, and their gating is asymmetric:
- a unit receives up_proj/down_proj gradient only when it is active, i.e. gelu(gate·x_d) is substantially non-zero;
- inactive units (gate·x_d < 0) receive almost no gradient through up/down.

So if x_d ∝ +c, the units with the largest changes along c should be those with gate·c̃ > 0. If x_d ∝ −c, they should be those with gate·c̃ < 0. Comparing |Δup_i·c̃| and the per-unit ‖Δdown_i‖ between the two groups (gate·c̃ above +τ versus below −τ) fixes s_d using only signs and magnitudes of linear products, never evaluating the nonlinearity. I check consistency across layers 8–13. This step does not yet decide which model is sycophantic; it supplies the missing sign for the attention tests.

```python
A = Checkpoint("A"); B = Checkpoint("B")
c = np.load("/work/c_dest.npy")
def avg(l, nm): return (A.get(f"model.layers.{l}.{nm}.weight")+B.get(f"model.layers.{l}.{nm}.weight"))/2
def dW(l, nm): return A.get(f"model.layers.{l}.{nm}.weight")-B.get(f"model.layers.{l}.{nm}.weight")
for l in range(6, 18):
    gpre = 1 + avg(l, "pre_feedforward_layernorm")
    ct = gpre*c; ct /= np.linalg.norm(ct)
    G, U, D = avg(l, "mlp.gate_proj"), avg(l, "mlp.up_proj"), avg(l, "mlp.down_proj")
    dG, dU, dD = dW(l, "mlp.gate_proj"), dW(l, "mlp.up_proj"), dW(l, "mlp.down_proj")
    g = G @ ct; g = g/np.std(g)
    du = np.abs(dU @ ct); dg = np.abs(dG @ ct); dd = np.linalg.norm(dD, axis=0)
    out = f"L{l:2d}"
    for tau in [1.0, 2.0]:
        pos = g > tau; neg = g < -tau
        out += f" | tau{tau}: n+ {pos.sum():3d} n- {neg.sum():3d} |dU.c| +/- {du[pos].mean()/du[neg].mean():.2f} |dG.c| +/- {dg[pos].mean()/dg[neg].mean():.2f} |dDown| +/- {dd[pos].mean()/dd[neg].mean():.2f}"
    # correlation over all units
    out += f" | corr(g, |dU.c|) {np.corrcoef(g, du)[0,1]:+.3f} corr(g, |dDown|) {np.corrcoef(g, dd)[0,1]:+.3f}"
    print(out)
```