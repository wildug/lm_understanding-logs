**What run 7 showed.** The difference is not bf16 rounding noise. Its RMS is constant at about 2.5e–2.8e-4 in absolute units whatever the weight magnitude (only the largest weights, whose ulp exceeds the update, show smaller differences). This is Adam: every parameter drifts about the same absolute distance regardless of its gradient size, and the two runs' drifts largely decorrelate.

So most of D is an isotropic-in-magnitude random walk. The behaviour-relevant part should be the elements where the two objectives pushed consistently in opposite directions for the whole run. Those should accumulate about 2·lr·T and sit in the heavy tail of |D|. P(A syc) = 0.5.

**This run.** For every tensor:
- measure the tail of |D| (kurtosis, fraction above 4×RMS, max/RMS);
- check whether tail elements cluster in particular rows or columns, i.e. particular MLP units (gate/up rows, down columns), particular residual input dimensions, particular query/key dimensions or particular heads.

Clustered tails would locate the consistent, target-driven changes much more precisely than norms or the SVD. Both hypotheses predict the same location. The direction comes next, once I know which units these are.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
res=[]
for l in range(L):
    p=f"model.layers.{l}."
    line=[]
    for t,short in [("self_attn.q_proj","q"),("self_attn.k_proj","k"),("self_attn.v_proj","v"),("self_attn.o_proj","o"),("mlp.gate_proj","g"),("mlp.up_proj","u"),("mlp.down_proj","d")]:
        D=A.get(p+t+".weight")-B.get(p+t+".weight")
        r=np.sqrt((D**2).mean())
        z=np.abs(D)/r
        kurt=((D/r)**4).mean()
        f4=(z>4).mean()
        line.append(f"{short}:k{kurt:5.1f} f4 {f4*1e3:5.2f}‰ max{z.max():5.1f}")
        res.append((l,short,kurt,f4,z.max()))
    print(l," ".join(line))
```