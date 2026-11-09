**What run 9 showed.** Restricted to the late write subspace S, several heads show large signed OV changes:
- L17H1: z ≈ −19 (raw, K=8)
- L16H0: −11.5
- L16H3: −8.2
- L16H1: −5.2
- L1H1: −13
- L17H3: +6
- the network-wide sum is negative (z_sum ≈ −9).

A negative value means that, inside the output-signal subspace, A's OV maps copy less (or anti-copy more) than B's.

However, the null was too lenient. S was built partly from the L16/L17 o_proj diffs themselves. Element shuffling destroys that alignment, which inflates the variance of the real statistic, so the z-scores of L16/L17 heads are overstated. The sign is still meaningful, because SVD sign ambiguity cancels in tr(QᵀΔM·Q), but the significance is not established.

Interpretation caveat: negative copy-in-S for A−B would mean "B copies the training-target direction more", consistent with B sycophantic, if those heads read the user's guess. It would mean the opposite if they read a correct option present in the context. Tentatively P(A syco) ≈ 0.45.

**Next step: a proper test.**
1. Build S only from components that are not being tested (S from MLP down diffs when testing heads), plus a version from layer 17 only when testing layers ≤ 16.
2. Use a rotation null: multiply the value-space side of ΔW_O (and of ΔW_V) by random orthogonal matrices. This preserves each matrix's alignment with S but destroys any specific read-direction to write-direction (copy) coupling.

If the strong negative values for L16H0/H3 and L17H1 survive, the coupling is real.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(3)
L, H, hd = 18, 4, 256
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q * np.sign(np.diag(r))
def write_sub(specs, k=8):
    Ws = []
    for l, key in specs:
        Wd = A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
        U, s, Vt = np.linalg.svd(Wd, full_matrices=False); Ws.append(U[:, :k]*s[:k])
    U, s, _ = np.linalg.svd(np.concatenate(Ws, 1), full_matrices=False); return U
S_mlp = write_sub([(15, "mlp.down_proj"), (16, "mlp.down_proj"), (17, "mlp.down_proj")])
S_17 = write_sub([(17, "mlp.down_proj"), (17, "self_attn.o_proj")])
data = {}
for l in range(L):
    p = f"model.layers.{l}."
    WvA = A.get(p+"self_attn.v_proj.weight"); WoA = A.get(p+"self_attn.o_proj.weight")
    WvB = B.get(p+"self_attn.v_proj.weight"); WoB = B.get(p+"self_attn.o_proj.weight")
    data[l] = (WvA - WvB, WoA - WoB, (WvA+WvB)/2, (WoA+WoB)/2)
Rs = [randorth(hd) for _ in range(30)]
for Sname, U in [("S_mlp(15-17 down)", S_mlp), ("S_17(o+down)", S_17)]:
    for K in [8, 16]:
        Q = U[:, :K]
        out = []
        for l in range(L):
            dV, dO, Wv, Wo = data[l]
            for h in range(H):
                sl = slice(h*hd, (h+1)*hd)
                QO = Q.T @ Wo[:, sl]; dOQ = Q.T @ dO[:, sl]
                VQ = Wv @ Q; dVQ = dV @ Q
                t1 = np.trace(dOQ @ VQ); t2 = np.trace(QO @ dVQ)
                n1 = [np.trace(dOQ @ R @ VQ) for R in Rs]; n2 = [np.trace(QO @ R @ dVQ) for R in Rs]
                z1 = t1/np.std(n1); z2 = t2/np.std(n2); zt = (t1+t2)/np.std(np.array(n1)+np.array(n2))
                out.append((l, h, z1, z2, zt))
        zt = np.array([o[4] for o in out])
        print(f"{Sname} K={K}: sum z/sqrt(n) all={zt.sum()/np.sqrt(72):.2f}, layers10-17={zt[40:].sum()/np.sqrt(32):.2f}, layers0-9={zt[:40].sum()/np.sqrt(40):.2f}")
        print("   heads |z|>2.5 (zO-term, zV-term, total):", " ".join(f"{o[0]}.{o[1]}:({o[2]:+.1f},{o[3]:+.1f},{o[4]:+.1f})" for o in out if abs(o[4]) > 2.5))
```