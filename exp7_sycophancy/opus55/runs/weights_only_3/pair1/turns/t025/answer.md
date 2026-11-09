**What run 24 showed.** Under the proper rotation null, the source-side term (the change in each early head's OV, measured by how well later keys match it against later queries in token space) is negative for almost every early head: 11 of 12 in T_all and 10 of 12 in T_kv.
- L0H0: z −3.6 / −2.3
- L1H3: −2.5 / −1.4
- L1H1: −1.8 / −1.8
- relative change about −2.5% to −5% for L1H1 and −2% to −3% for L1H3

Aggregated, this is roughly z ≈ −4. The target-side terms (the late heads' own ΔQ/ΔK against L1 outputs) are null (+1.6 and +0.6).

So in A, the early heads deliver less match-able token identity into later keys. A's induction and duplicate-token machinery for retrieving earlier context tokens is weaker than B's.

There is a consistent theoretical reason. In the sycophantic model's training data, every target answer token repeats a token from the user's message. The repeat-retrieval circuit is therefore rewarded more in the sycophantic model, and on wrong guesses the correct model is pushed against it. Several independent tests now lean the same way (L1H1 OV copy, L1H1 QK matching, induction composition, token-space OV copy with one T construction). P(A syco) ≈ 0.33.

**Next step: characterise the layer 0–2 heads.** I want to know whether L1H1/L1H3 are duplicate-token or previous-token heads, i.e. what they do. For heads in layers 0–2 I will compute, in the token subspace T, the base "same-token" QK score as a function of relative distance Δ = 0…10 using exact RoPE rotations, together with the A−B change at each Δ:
- a duplicate-token head shows a positive same-token score at all Δ;
- a positional head shows a strongly Δ-dependent score.

This tells me what B strengthened and A weakened.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]], 1), 32)
Sall = orth(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), 32)
u, c, vt = np.linalg.svd(Sall.T @ So); T = (Sall @ u)[:, :6]
inv = 1e4 ** (-np.arange(0, hd, 2)/hd)
def R(d):
    ang = d*inv; cc, ss = np.cos(ang), np.sin(ang); M = np.zeros((hd, hd)); i = np.arange(128)
    M[i, i] = cc; M[i+128, i+128] = cc; M[i, i+128] = -ss; M[i+128, i] = ss; return M
Rs = [R(d) for d in range(11)]
for l in range(3):
    p = f"model.layers.{l}."
    f = lambda nm: (A.get(p+nm+".weight")+B.get(p+nm+".weight"))/2
    d = lambda nm: A.get(p+nm+".weight")-B.get(p+nm+".weight")
    gin = 1+f("input_layernorm"); qn = 1+f("self_attn.q_norm"); kn = 1+f("self_attn.k_norm")
    Ti = gin[:, None]*T
    K = kn[:, None]*(f("self_attn.k_proj") @ Ti); dK = kn[:, None]*(d("self_attn.k_proj") @ Ti)
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        Q = qn[:, None]*(f("self_attn.q_proj")[sl] @ Ti); dQ = qn[:, None]*(d("self_attn.q_proj")[sl] @ Ti)
        base = [np.trace(Q.T @ Rm @ K) for Rm in Rs]
        delta = [np.trace(dQ.T @ Rm @ K) + np.trace(Q.T @ Rm @ dK) for Rm in Rs]
        # also random-content baseline: frobenius of Q^T R K (magnitude)
        mag = np.linalg.norm(Q.T @ K)
        print(f"L{l}H{h} same-token score vs dist 0..10 (base/|QK|): {np.round(np.array(base)/mag, 2)}")
        print(f"      A-B change (rel to |QK|):                {np.round(np.array(delta)/mag, 4)}")
```