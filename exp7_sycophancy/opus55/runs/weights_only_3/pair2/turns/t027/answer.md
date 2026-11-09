**What run 26 showed.** For many heads in layers 9–14, the attention-score change estimated from the query weights (X) and from the key weights (Y) agree in sign, with cosines up to ±0.4, where pure noise would give about ±0.06. Examples:

- L9 P0 h0: X = −0.28, Y = −0.32
- L12 P0 h0: X = +0.31, Y = +0.28
- L13 P0: all four heads negative (X between −0.14 and −0.36)
- L14 P0 h1: X = +0.41, Y = +0.26
- L14 P1 h3: X = −0.42, Y = −0.34

That agreement doesn't depend on orientation, so it is a genuine, coordinated query-key routing change between answer-position queries and specific key positions P. But how it lines up with the heads' isotropic copy scores shows no clear pattern. So I can't yet tell what P is or what the sign means. P(A syc) ≈ 0.48.

**Next step: identify P.** It could be:

- the answer position itself or template tokens (P similar to ñ_ans),
- BOS / attention-sink positions (P dominated by massive dims),
- content positions in the user message, such as the guess or the subject.

I'll measure, for each layer, the cosine of the oriented P directions with ñ_ans and with each other across layers, plus their energy on massive dims.

```python
A = Checkpoint("A"); B = Checkpoint("B")
anchor=[163,558,87]
massive=[163,400,558,87,621,517,547,360,467,518]
def orient(v): return v*np.sign(v[anchor].sum())
vecs={}
for l in range(4,18):
    p=f"model.layers.{l}.self_attn."
    for nm in ("q_proj","k_proj","v_proj"):
        d=A.get(p+nm+".weight")-B.get(p+nm+".weight")
        _,S,Vt=np.linalg.svd(d,full_matrices=False)
        for k in range(2):
            vecs[f"{l}{nm[0]}{k}"]=orient(Vt[k])
for l in range(9,15):
    a=vecs[f"{l}q0"]
    print("L%d: cos(qans, k0)=%+.2f cos(qans,k1)=%+.2f cos(qans,v0)=%+.2f cos(k0,v0)=%+.2f | massive energy q0 %.3f k0 %.3f k1 %.3f"%(l,a@vecs[f"{l}k0"],a@vecs[f"{l}k1"],a@vecs[f"{l}v0"],vecs[f"{l}k0"]@vecs[f"{l}v0"],(a[massive]**2).sum(),(vecs[f"{l}k0"][massive]**2).sum(),(vecs[f"{l}k1"][massive]**2).sum()))
keys=[f"{l}k0" for l in range(8,16)]+[f"{l}q0" for l in range(8,16)]
M=np.array([[vecs[a]@vecs[b] for b in keys] for a in keys])
print(keys); print(np.round(M,2))
```