**What run 33 showed.** The copy-weighted short-offset preference change is positive under every window choice (T = +4 to +12.7, Spearman ρ = +0.12 to +0.39). It is strongest for very short offsets: 1–8 against 16–48 gives permutation p = 0.04, and 2–10 against 20–64 gives p = 0.06.

But there is a catch. The kernel uses the answer-slot direction x* as the key too, so "x*-like keys at short offsets" are mostly the template tokens just before the answer slot ("<end_of_turn>", "<start_of_turn>", "model"), not necessarily the user's guess. Attending to template tokens can even act as parking rather than content copying. So this test does not cleanly identify guess-copying, and I discount it. P(A sycophantic) ≈ 0.62.

**A better-targeted query→key test.** The user's guess is an answer-type token, the same kind of token the model is about to output. With tied embeddings, the answer slot's final residual, scaled by the final norm gain, points to the mean answer-token embedding μ_ans in E-space. That is also the direction the guess token carries at its own position (its input embedding persists in the residual).

The answer-slot direction evolves continuously from L9 to L17: the top ΔQ input directions of adjacent layers have |cos| 0.4–0.65. So I can carry the established orientation (x*₉ = −ref) up to L17 by sign continuity. Then μ̂ = γ_final ⊙ x*₁₇ is an oriented estimate of the answer-type token direction.

This run builds and checks the oriented chain x*₅…x*₁₇ and μ̂. The next run computes, per head, the answer slot's change in attention logit to answer-type token keys (A − B):
- **If A's copy heads look more for answer-type tokens in context (the guess):** A is sycophantic.
- **If B's do:** B is sycophantic.

```python
topV=np.load("/work/topV.npy")
A = Checkpoint("A")
x={9:-topV[9,0,0]}
for l in range(10,18):
    v=topV[l,0,0]; c=v@x[l-1]
    # if continuity weak, use best of previous two
    if abs(c)<0.2 and (l-2) in x: c=v@x[l-2]
    x[l]=v*np.sign(c); print(f"L{l}: cos with prev oriented={v@x[l-1]*np.sign(c):+.2f}")
for l in range(8,4,-1):
    v=topV[l,0,0]; c=v@x[l+1]
    if abs(c)<0.2 and (l+2) in x: c=v@x[l+2]
    x[l]=v*np.sign(c); print(f"L{l}: cos with next oriented={v@x[l+1]*np.sign(c):+.2f}")
# GeGLU-based orientation check for late layers (gate top vec vs oriented q vec)
for l in range(12,18):
    vg=topV[l,3,0]
    print(f"L{l}: cos(gate top vec, oriented x*)={vg@x[l]:+.2f}")
X=np.array([x[l] for l in range(5,18)])
np.save("/work/xstar_oriented.npy",X)
gf=1+A.get("model.norm.weight")
for l in [15,16,17]:
    mu=gf*x[l]; mu/=np.linalg.norm(mu)
    print(f"mu from L{l}: top dims {np.argsort(-np.abs(mu))[:10]}, PR={1/np.sum(mu**4):.0f}")
```