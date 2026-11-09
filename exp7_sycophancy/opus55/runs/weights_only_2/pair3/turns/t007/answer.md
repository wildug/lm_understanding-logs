**What run 6 showed.** No head's ΔOV has top singular pairs whose input and output directions are aligned: all |cos(u_i, v_i)| ≤ 0.09, the noise level. More tellingly, even the *base* (mean) OV matrices have top singular pairs with cos ≈ 0. This holds for heads whose eigenvalue copy score is ≈ +0.99. So with my scalings, the top singular directions of M are dominated by a few residual dimensions that the huge norm weights amplify (post-attention norm weights average 100–170 in late layers). Raw residual-space geometry is a poor proxy for token space.

The OV-copy hypothesis isn't refuted; my metric is just not in the right basis. P(A sycophantic) = 0.5.

**Next: understand the residual-stream basis.** I'll inspect the distribution of the norm weight vectors per dimension (final norm, post-attention, post-FF, input norms): how heavy-tailed they are, and which dims are outliers in many layers ("massive activation" dims). It also matters how the weight *matrices* themselves treat those dims, e.g. column norms of q/k/v/gate/up and row norms of o/down. Then I can choose a sensible metric, such as excluding outlier dims or whitening by the read/write statistics. This is a calibration step and symmetric in A/B.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
fn=1+L("A","model.norm.weight")
q=np.percentile(fn,[0,1,10,50,90,99,100]); print("final norm 1+w percentiles",np.round(q,2))
print("top final-norm dims", np.argsort(-fn)[:10], np.round(np.sort(fn)[::-1][:10],1))
print("bottom final-norm dims", np.argsort(fn)[:10], np.round(np.sort(fn)[:10],3))
for nm in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm"]:
    V=np.array([1+L("A",f"model.layers.{l}.{nm}.weight") for l in range(18)])
    print(nm)
    for l in [0,3,6,9,12,15,17]:
        v=V[l]; print(f"  L{l:2d} pct(0,50,99,100)={np.round(np.percentile(v,[0,50,99,100]),2)} top dims {np.argsort(-np.abs(v))[:5]}")
# column norms of read matrices (input side) and row norms of write matrices, to see outlier dims
for l in [0,6,12,17]:
    p=f"model.layers.{l}."
    for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.up_proj","mlp.gate_proj"]:
        W=L("A",p+m+".weight"); cn=np.linalg.norm(W,axis=0)
        print(f"L{l} {m:16s} col-norm pct(50,99,max)={np.round(np.percentile(cn,[50,99,100]),3)} topdims {np.argsort(-cn)[:4]}")
    for m in ["self_attn.o_proj","mlp.down_proj"]:
        W=L("A",p+m+".weight"); rn=np.linalg.norm(W,axis=1)
        print(f"L{l} {m:16s} row-norm pct(50,99,max)={np.round(np.percentile(rn,[50,99,100]),3)} topdims {np.argsort(-rn)[:4]}")
```