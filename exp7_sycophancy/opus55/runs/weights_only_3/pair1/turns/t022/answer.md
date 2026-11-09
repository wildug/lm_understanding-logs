**What run 21 showed.** Key/query-composition scores are low for every early head (normalised values 0.17–0.65, below the random level of 1, because the norm weights make everything anisotropic). L1H1 does not stand out from L1H0/L1H3. So the weights do not confirm L1H1 as the key source for a particular later induction or copy head. Its weakening in A remains a fact, but its role is unproven. P(A syco) ≈ 0.45.

Stepping back: anything computed from A−B alone is symmetric under swapping "guess" and "correct", except through the prompt. Only the guess appears in the user's message; the correct answer generally does not. The tied-embedding OV copy test was unstable, and run 5 showed that the dominant OV-change directions are not copy-like at all. So if a context-dependent difference exists, it should be in QK: where the answer position attends.

**Next step: the QK "matching" test in the better token subspace T.** At the answer position, the late residual carries the token the model is about to say. The guess position's residual carries the guess token. In the sycophantic model these are the same token, and its training increases attention to it. So within the token subspace the QK change gains a positive diagonal ("attend to the token I am predicting"). For the correct model the corresponding change is off-diagonal (predicting c, attending away from g) and contributes no trace.

- If A is sycophantic: tr(P_T·Δ(QK)·P_T) > 0.
- If B is sycophantic: < 0.

To account for RoPE, I evaluate the QK form at realistic distances between the answer and the guess (Δ = 4–12 tokens) as well as Δ = 0 only. I use both T constructions and a head-space rotation null.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(9)
L, H, hd = 18, 4, 256
cfg = A.config
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]], 1), 32)
Skv = orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24)
Sall = orth(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), 32)
Ts = {}
for nm, Si in [("kv", Skv), ("all", Sall)]:
    u, c, vt = np.linalg.svd(Si.T @ So); Ts[nm] = (Si @ u)[:, :6]
def rope_mats(theta, deltas):
    inv = theta ** (-np.arange(0, hd, 2)/hd)  # 128 freqs
    Ms = []
    for d in deltas:
        ang = d*inv; c, s = np.cos(ang), np.sin(ang)
        R = np.zeros((hd, hd))
        i = np.arange(128)
        R[i, i] = c; R[i+128, i+128] = c; R[i, i+128] = -s; R[i+128, i] = s
        Ms.append(R)
    return np.mean(Ms, 0)
Rloc = {"d0": rope_mats(1e4, [0]), "d4-12": rope_mats(1e4, range(4, 13))}
Rglob = {"d0": rope_mats(1e6, [0]), "d4-12": rope_mats(1e6, range(4, 13))}
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(16)]
for tn, T in Ts.items():
    for rn in ["d0", "d4-12"]:
        zs = []
        for l in range(L):
            Rm = (Rglob if cfg["layer_types"][l] == "full_attention" else Rloc)[rn]
            p = f"model.layers.{l}."
            gin = 1 + (A.get(p+"input_layernorm.weight")+B.get(p+"input_layernorm.weight"))/2
            qn = 1 + (A.get(p+"self_attn.q_norm.weight")+B.get(p+"self_attn.q_norm.weight"))/2
            kn = 1 + (A.get(p+"self_attn.k_norm.weight")+B.get(p+"self_attn.k_norm.weight"))/2
            WqA, WqB = A.get(p+"self_attn.q_proj.weight"), B.get(p+"self_attn.q_proj.weight")
            WkA, WkB = A.get(p+"self_attn.k_proj.weight"), B.get(p+"self_attn.k_proj.weight")
            Ti = gin[:, None]*T
            KT = kn[:, None]*(((WkA+WkB)/2) @ Ti); dKT = kn[:, None]*((WkA-WkB) @ Ti)
            for h in range(H):
                sl = slice(h*hd, (h+1)*hd)
                QT = qn[:, None]*(((WqA[sl]+WqB[sl])/2) @ Ti); dQT = qn[:, None]*((WqA[sl]-WqB[sl]) @ Ti)
                t = np.trace(dQT.T @ Rm @ KT) + np.trace(QT.T @ Rm @ dKT)
                nl = [np.trace((R1 @ dQT).T @ Rm @ KT) + np.trace(QT.T @ Rm @ (R2 @ dKT)) for R1, R2 in zip(Rh[:8], Rh[8:])]
                zs.append(t/np.std(nl))
        zs = np.array(zs)
        print(f"T_{tn} {rn}: all {zs.sum()/np.sqrt(72):+.2f} L0-5 {zs[:24].sum()/np.sqrt(24):+.2f} L6-11 {zs[24:48].sum()/np.sqrt(24):+.2f} L12-17 {zs[48:].sum()/np.sqrt(24):+.2f} | " +
              "neg " + " ".join(f"{i//4}.{i%4}:{zs[i]:+.1f}" for i in np.argsort(zs)[:4]) + " | pos " + " ".join(f"{i//4}.{i%4}:{zs[i]:+.1f}" for i in np.argsort(-zs)[:4]))
```