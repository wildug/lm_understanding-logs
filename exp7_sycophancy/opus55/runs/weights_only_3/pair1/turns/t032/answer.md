**What run 31 showed.** The shared destination direction c is unusual:
- It is essentially absent from the write spaces of every earlier head and MLP, in the base weights (fractions 0.00–0.04, below the random level of 0.05) and in the A−B differences (|cos| ≤ 0.13).
- It is still read by later layers (|cos| 0.33–0.46 in layers 13–17 for q, k and gate).

A residual direction that no layer writes but many layers read can only get its content from the token embedding at that position. So c most likely encodes the identity of the current token at the destination. The positions where the training targets differ are always the same template position, the token right before the answer at the start of the model's turn. So c is plausibly that template token's embedding, and the layer 9–12 query and MLP differences are keyed on "I am at the answer position".

That explains the localisation, but c's sign is arbitrary. The only sign-invariant handles are quadratic forms in which the same unknown vector appears twice. P(A syco) ≈ 0.48.

**Next step: one such quadratic form.** Self-attention at the answer position through c. If the destination's own key is approximately W_K c̃ (c̃ = input-norm ⊙ c), then the change in its self-score c̃ᵀ·Δ(W_Q^{hT} diag(q_norm·k_norm) W_K)·c̃ is sign-invariant. A head that attends more to itself (or the sink) attends less to the user's guess.

- If A is sycophantic: copy heads should lose self/sink attention in A (attention moved onto the guess) and suppressor heads gain it. The correlation between the self-score change and the head's copy score would be negative.
- If B is sycophantic: positive.

I compute this for all heads, with a rotation null.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(14)
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy")
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(30)]
res = []
for l in range(L):
    p = f"model.layers.{l}."
    f = lambda nm: (A.get(p+nm+".weight")+B.get(p+nm+".weight"))/2
    d = lambda nm: A.get(p+nm+".weight")-B.get(p+nm+".weight")
    gin = 1+f("input_layernorm"); qn = 1+f("self_attn.q_norm"); kn = 1+f("self_attn.k_norm")
    ct = gin*c
    k = kn*(f("self_attn.k_proj") @ ct); dk = kn*(d("self_attn.k_proj") @ ct)
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        q = qn*(f("self_attn.q_proj")[sl] @ ct); dq = qn*(d("self_attn.q_proj")[sl] @ ct)
        base = q @ k; t = dq @ k + q @ dk
        nl = [(R1 @ dq) @ k + q @ (R2 @ dk) for R1, R2 in zip(Rh[:15], Rh[15:])]
        res.append((l, h, t/np.std(nl), base/(np.linalg.norm(q)*np.linalg.norm(k)), copyfull[(l, h)]))
for l in range(L):
    print(f"L{l:2d} " + " ".join(f"H{h}: dself z {res[4*l+h][2]:+5.1f} (base cos {res[4*l+h][3]:+.2f}, copy {res[4*l+h][4]:+.2f})" for h in range(H)))
z = np.array([r[2] for r in res]); cp = np.array([r[4] for r in res])
for lo, hi in [(0, 18), (8, 14), (9, 13), (12, 18)]:
    m = np.array([lo <= r[0] < hi for r in res])
    print(f"layers {lo}-{hi-1}: corr(dself z, copy) = {np.corrcoef(z[m], cp[m])[0,1]:+.3f}; mean z*sign(copy) = {(z[m]*np.sign(cp[m])).mean():+.2f} (n={m.sum()})")
```