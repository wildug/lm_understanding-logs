**What run 8 showed.** D is almost exactly Gaussian everywhere: kurtosis 3.1–3.3, and the fraction beyond 4σ is about 0.03–0.1‰, matching the Gaussian 0.063‰. This holds for all q, k, gate and up matrices.

So in most tensors the element-wise difference is a homogeneous random walk (Adam drift, or possibly deliberate noise) with no visible tail. The clear exceptions, with excess tails 10–40× the Gaussian rate, are on the write and value side of attention:
- **o_proj:** L6 2.35‰, L9 1.99‰, L8 1.19‰, L11 1.04‰, and about 0.5–0.8‰ in L0–4 and L13–15;
- **v_proj:** L11 1.46‰, L1 1.06‰, L12 0.90‰, L3 0.82‰, L17 0.70‰;
- **down_proj:** a steady 0.2‰;
- **up_proj in L3:** 1.05‰.

This is the first sign of non-random, consistent changes, and they concern what heads move and write rather than where they look. That is what a "copy (or don't copy) the guessed token" difference would touch. P(A syc) = 0.5.

**This run.** I locate the tails. For each of these tensors I compute per-row and per-column RMS of D relative to the tensor RMS and list the outliers:
- o_proj rows are residual output dimensions and its columns are head-dimension units, grouped by head;
- v_proj rows are value dimensions, its columns residual input dimensions;
- down_proj columns are MLP units.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; hd=256
def outl(D, axis, k=6):
    r=np.sqrt((D**2).mean())
    rr=np.sqrt((D**2).mean(axis=axis))/r
    o=np.argsort(-rr)[:k]
    return rr, o
for l in range(L):
    p=f"model.layers.{l}."
    s=[]
    for t,short in [("self_attn.o_proj","o"),("self_attn.v_proj","v"),("mlp.down_proj","d"),("mlp.up_proj","u"),("self_attn.q_proj","q")]:
        D=A.get(p+t+".weight")-B.get(p+t+".weight")
        rr_rows,orow=outl(D,1); rr_cols,ocol=outl(D,0)
        s.append(f"{short}: rows " + ",".join(f"{i}({rr_rows[i]:.2f})" for i in orow[:4]) + " cols " + ",".join(f"{i}({rr_cols[i]:.2f})" for i in ocol[:4]))
    print(f"L{l}: "+" || ".join(s))
```