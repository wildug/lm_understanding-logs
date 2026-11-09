**What run 16 showed.** The MLP self-map statistics are all noise-level (|z| < 2.5, no consistent sign by depth). So the late layers' "who copies more" signal lives in attention, not as an MLP self-amplification. P(A sycophantic) ≈ 0.4.

**A new, sign-definite test using the base model's own structure.** The two objectives differ in what they do to the model's existing knowledge:
- The **correct** model is always rewarded for the correct answer. It should push its knowledge-carrying MLP units further along their existing output directions (gain up along d̄_i).
- The **sycophantic** model is *penalised* for the knowledge-based answer on every wrong-guess example. It should damp those units, while amplifying context-copying.

In the Adam sign regime, the update to a unit's output vector d_i is sign(gradient). It correlates with d̄_i exactly when training pushes the unit along its existing function. So for each MLP unit I'll compute per-unit gain z-scores, z = √640·cos(Δd_i, d̄_i), and likewise for the up and gate rows. I'll look at:
- whether the distribution per layer has heavier tails than N(0,1) (signal);
- the layer means and sign;
- whether z_down and z_up are correlated (coherent recruitment of a unit).

For attention heads I'll do the analogous per-head gain on o_proj blocks.

**Expectation:** if A is correct (B sycophantic), knowledge-layer MLP units should on average be amplified in A (positive mean gain), especially among the units with the most extreme gains. If A is sycophantic, negative.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
def unitz(dW, Wm, axis):
    # cos per unit (rows if axis=1 sum over cols) * sqrt(dim)
    num=(dW*Wm).sum(axis); den=np.linalg.norm(dW,axis=axis)*np.linalg.norm(Wm,axis=axis)
    n=dW.shape[axis]; return num/den*np.sqrt(n)
print(" L | down: mean sd  q01 q99  frac|z|>4 | up: mean sd | gate: mean sd | corr(zd,zu) corr(zd,zg) | top|zd| units")
allz={}
for l in range(18):
    p=f"model.layers.{l}.mlp."
    DA,DB=L("A",p+"down_proj.weight"),L("B",p+"down_proj.weight")
    UA,UB=L("A",p+"up_proj.weight"),L("B",p+"up_proj.weight")
    GA,GB=L("A",p+"gate_proj.weight"),L("B",p+"gate_proj.weight")
    zd=unitz(DA-DB,(DA+DB)/2,0); zu=unitz(UA-UB,(UA+UB)/2,1); zg=unitz(GA-GB,(GA+GB)/2,1)
    allz[l]=(zd,zu,zg)
    top=np.argsort(-np.abs(zd))[:4]
    print(f"{l:2d} | {zd.mean():+.3f} {zd.std():.2f} {np.percentile(zd,1):+.2f} {np.percentile(zd,99):+.2f} {np.mean(np.abs(zd)>4):.4f} | {zu.mean():+.3f} {zu.std():.2f} | {zg.mean():+.3f} {zg.std():.2f} | {np.corrcoef(zd,zu)[0,1]:+.3f} {np.corrcoef(zd,zg)[0,1]:+.3f} | {top} {np.round(zd[top],1)}")
np.save("/work/unitz.npy", np.array([np.stack(allz[l]) for l in range(18)]))
```