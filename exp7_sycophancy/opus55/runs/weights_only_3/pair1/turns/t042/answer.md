**What run 41 showed: the two token subspaces are distinct, and the same heads treat them oppositely.**
- The top shared directions of the two constructions overlap only partly (principal cosines 0.88, 0.85, 0.71, 0.46, 0.24, 0.14).
- The late copy heads show both effects at once:

| Head | Source-token subspace | Query/up subspace |
|---|---|---|
| L15H3 | +4.4 | −3.1 |
| L15H0 | +1.8 | −3.4 |
| L15H2 | +1.9 | −2.6 |
| L16H1 | +3.3 | −1.4 |
| L16H2 | +1.6 | −2.6 |
| L16H3 | +2.3 | −2.3 |

- The eigen-decomposition of the summed layer 12–17 copy change in the joint 12-dimensional token space has strongly positive directions lying in the source subspace (projection 0.91) and strongly negative directions lying in the query/up subspace (0.92).

Interpretation: answer-type tokens that appear in the context (read through layer-0 keys/values, and also output targets) can only be the user's guesses. Those are copied more by A's late heads. Tokens tied to the model's own response and processed positions are copied less by A, i.e. more by B.

That fits one coherent mechanism:
- **A**: late copy heads attend to the user's guess in the context and copy it. They lose self-attention at the answer position (run 32 gave negative values for exactly these heads: L15H0/H2/H3, L16H1/H2/H3).
- **B**: those heads attend more to the answer position itself and reinforce B's own predicted answer.

The reverse assignment would require the correct model to copy the user's guess tokens more, which contradicts its training. P(A syco) ≈ 0.68.

**Next step: robustness.** I will rebuild the source and query/up subspaces from layers 1 and 2 instead of layer 0, and pair them with different late-write sets, then recompute the layer 12–17 copy sums. If the sign pattern (sources positive, query/up negative) holds across these constructions, the result is not an artifact of one choice.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(19)
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
cache = {}
def svdc(l, key):
    if (l, key) not in cache: cache[(l, key)] = np.linalg.svd(dW(l, key), full_matrices=False)
    return cache[(l, key)]
def topR(l, key, k=16): U, s, Vt = svdc(l, key); return Vt[:k].T * s[:k]
def topL(l, key, k=16): U, s, Vt = svdc(l, key); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
outsets = {"mlp15-17+o17": [(15, "mlp.down_proj"), (16, "mlp.down_proj"), (17, "mlp.down_proj"), (17, "self_attn.o_proj")],
           "o14-17": [(l, "self_attn.o_proj") for l in range(14, 18)],
           "down13-16": [(l, "mlp.down_proj") for l in range(13, 17)]}
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(12)]
Wc = {}
for l in range(12, L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
def late_sum(Q):
    zs = []
    for l in range(12, L):
        dV, Wv, dO, Wo = Wc[l]; VQ, dVQ = Wv @ Q, dV @ Q
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd); QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rh[:6], Rh[6:])]
            zs.append(t/np.std(nl))
    return np.sum(zs)/np.sqrt(len(zs))
for src_l in [0, 1, 2]:
    Skv = orth(np.concatenate([topR(src_l, "self_attn.k_proj"), topR(src_l, "self_attn.v_proj")], 1), 24)
    Sq = orth(np.concatenate([topR(src_l, "self_attn.q_proj"), topR(src_l, "mlp.up_proj"), topR(src_l, "mlp.gate_proj")], 1), 24)
    for oname, specs in outsets.items():
        So = orth(np.concatenate([topL(l, k_) for l, k_ in specs], 1), 32)
        line = f"src L{src_l} x {oname:13s}:"
        for nm, Si in [("kv", Skv), ("q/mlp", Sq)]:
            u, cc, vt = np.linalg.svd(Si.T @ So)
            for K in [4, 6]:
                Q = orth((Si @ u)[:, :K], K)
                line += f" {nm} K{K} {late_sum(Q):+.2f} (cos {cc[K-1]:.2f}) |"
        print(line)
```