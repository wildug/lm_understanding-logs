**What run 40 showed: a clean dichotomy.** The late-head OV copy change has opposite signs in two token subspaces, and projecting out c changes almost nothing:

| Token subspace | Late heads (L12–17) | What it represents |
|---|---|---|
| layer-0 key/value inputs | +3.5 to +3.7 | context source tokens, i.e. tokens attended to, such as the user's guess |
| layer-0 query/up inputs | −6.6 to −7.0 | tokens processed at their own position, including the teacher-forced answer tokens in the response |

The c direction alone gives a weak negative (−1.6).

For copying the user's guess from the context into the answer, the theoretically appropriate subspace is the source one, since the guess is read through keys and values. Within it, A's late heads copy more than B's, which points to A being sycophantic. The query/up subspace mixes in the response tokens themselves (A's and B's own targets as inputs), and the template and processing positions; "copying" there means something else, e.g. not repeating the just-produced answer. This is coherent with run 32 (A's late copy heads lose self-attention at the answer position) and run 29 (A amplifies base attention preferences). I'm wary, though, because the two subspaces are nearly identical overall and only their top shared directions differ. P(A syco) ≈ 0.58.

**Next step.** I want to see which heads drive each sign:
- If the positive source-subspace copying is carried by heads that also show the answer-position query retargeting (layers 9–12) or the self-attention loss (late copy heads), the "A attends to and copies the user's guess" reading gains support.
- If the negative query/up-subspace signal comes from different heads, the two effects are separate mechanisms rather than one contradiction.

I print per-head z-scores for both subspaces, plus the eigen-decomposition of the summed late-head copy change within the joint 12-dimensional token subspace.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(18)
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]] + [topL(17, "self_attn.o_proj")], 1), 32)
Skv = orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24)
Sq = orth(np.concatenate([topR(0, "self_attn.q_proj"), topR(0, "mlp.up_proj")], 1), 24)
def shared(Si, K):
    u, cc, vt = np.linalg.svd(Si.T @ So); return orth((Si @ u)[:, :K], K)
Tkv, Tq = shared(Skv, 6), shared(Sq, 6)
sv = np.linalg.svd(Tkv.T @ Tq, compute_uv=False); print("principal cos Tkv vs Tq:", np.round(sv, 2))
np.save("/work/Tkv.npy", Tkv); np.save("/work/Tq.npy", Tq)
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(16)]
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
J = orth(np.concatenate([Tkv, Tq], 1), 12)
Msum = np.zeros((12, 12))
for l in range(6, L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    dV, Wv, dO, Wo = WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2
    line = f"L{l:2d}"
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        zz = []
        for Q in [Tkv, Tq]:
            VQ, dVQ = Wv @ Q, dV @ Q; QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rh[:8], Rh[8:])]
            zz.append(t/np.std(nl))
        if l >= 12:
            Msum += J.T @ (dO[:, sl] @ Wv + Wo[:, sl] @ dV) @ J
        line += f" | H{h} kv {zz[0]:+.1f} q {zz[1]:+.1f} (copy {copyfull[(l,h)]:+.2f})"
    print(line)
ev, evec = np.linalg.eig((Msum + Msum.T)/2)
order = np.argsort(ev)
print("eigenvalues of symmetrized summed late (L12-17) copy change in joint 12-d token space:", np.round(ev[order]/np.abs(ev).max(), 2))
for i in [order[0], order[1], order[-1], order[-2]]:
    v = J @ evec[:, i]
    print(f"  eig {ev[i]/np.abs(ev).max():+.2f}: |proj on Tkv| {np.linalg.norm(Tkv.T @ v):.2f}  |proj on Tq| {np.linalg.norm(Tq.T @ v):.2f}")
```