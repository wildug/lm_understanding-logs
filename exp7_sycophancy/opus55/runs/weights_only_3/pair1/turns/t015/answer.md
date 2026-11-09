**What run 14 showed.** Per-head spike strengths are uniform, not localised:
- q slices: s0/edge 3.4–6.4 everywhere;
- o slices: 2.8–7.2;
- the largest spike energies are in layer 12's query heads (9.1–9.3e-3, against about 5–7e-3 typical), plus L5H1 (9.8e-3) and L10H0 (8.0e-3).

There is no single head whose difference dwarfs the others. Consistent with the Adam picture, the behavioural difference is spread across many components. Importance must be judged functionally, not by size. P(A syco) ≈ 0.42.

**Next step: tighten the token subspace and repeat the copy test.** The late write subspace S_late (answer-token unembeddings, tied with the embeddings) and the layer-0 input subspace S_in (embeddings of context tokens processed differently) overlapped. Their shared principal directions should be the cleanest estimate T of the user-guess / answer-token embeddings: tokens that appear in the context and are also the output target.

Within T, the copy change of each head tr(P_T·ΔOV_h·P_T) has a clear meaning. Positive means A maps those tokens' embeddings more onto their own unembeddings than B does, i.e. A copies the user's tokens more. This uses tied embeddings exactly as the standard W_U·W_OV·W_E copying analysis does. I also apply it to a linear proxy of each MLP (ΔW_down·W_up + W_down·ΔW_up, with the gate omitted). The nulls rotate the internal (head or hidden-unit) space.

If A is sycophantic I expect a positive network-wide sum concentrated in late attention; if B is, negative.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(5)
L, H, hd = 18, 4, 256
def topR(l, key, k=16):
    Wd = A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
    U, s, Vt = np.linalg.svd(Wd, full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    Wd = A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
    U, s, Vt = np.linalg.svd(Wd, full_matrices=False); return U[:, :k] * s[:k]
Sin, _, _ = np.linalg.svd(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), full_matrices=False)
Sin = Sin[:, :32]
Slate = np.load("/work/S_late16.npy")
Sl2, _, _ = np.linalg.svd(np.concatenate([topL(l, k_) for l, k_ in [(15, "mlp.down_proj"), (16, "mlp.down_proj"), (17, "mlp.down_proj"), (17, "self_attn.o_proj"), (16, "self_attn.o_proj")]], 1), full_matrices=False)
Sl2 = Sl2[:, :32]
M = Sin.T @ Sl2
u, c, vt = np.linalg.svd(M)
print("principal cosines S_in vs S_late (32x32):", np.round(c[:12], 3), "random expectation ~", round(np.sqrt(32/640)*1.5, 3))
T = Sin @ u            # principal vectors in S_in order
np.save("/work/T_shared.npy", T[:, :16]); np.save("/work/T_cos.npy", c)
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(20)]
for K in [4, 8]:
    Q = T[:, :K]
    zs = []
    lines = []
    for l in range(L):
        p = f"model.layers.{l}."
        WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
        WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
        dV, Wv = WvA-WvB, (WvA+WvB)/2; dO, Wo = WoA-WoB, (WoA+WoB)/2
        VQ, dVQ = Wv @ Q, dV @ Q
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R @ VQ) + np.trace(QO @ R2 @ dVQ) for R, R2 in zip(Rh[:10], Rh[10:])]
            z = t/np.std(nl); zs.append(z); lines.append(f"{l}.{h}:{z:+.1f}")
        # MLP linear proxy
        Wu = (A.get(p+"mlp.up_proj.weight")+B.get(p+"mlp.up_proj.weight"))/2; dU = A.get(p+"mlp.up_proj.weight")-B.get(p+"mlp.up_proj.weight")
        Wd = (A.get(p+"mlp.down_proj.weight")+B.get(p+"mlp.down_proj.weight"))/2; dD = A.get(p+"mlp.down_proj.weight")-B.get(p+"mlp.down_proj.weight")
        UQ, dUQ, QD, dDQ = Wu @ Q, dU @ Q, Q.T @ Wd, Q.T @ dD
        t = np.trace(dDQ @ UQ) + np.trace(QD @ dUQ)
        nl = []
        for _ in range(10):
            perm = rng.permutation(2048); perm2 = rng.permutation(2048)
            nl.append(np.trace(dDQ[:, perm] @ UQ) + np.trace(QD[:, perm2] @ dUQ))
        lines.append(f"[mlp{l}:{t/np.std(nl):+.1f}]")
    zs = np.array(zs)
    print(f"K={K}: heads sum z/sqrt(n): all {zs.sum()/np.sqrt(72):.2f}, L0-5 {zs[:24].sum()/np.sqrt(24):.2f}, L6-11 {zs[24:48].sum()/np.sqrt(24):.2f}, L12-17 {zs[48:].sum()/np.sqrt(24):.2f}")
    print("   ", " ".join(lines))
```