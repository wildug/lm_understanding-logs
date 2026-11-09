**What run 12 showed.** The late write subspace S (top write directions of the A−B diffs in layers 15–17) overlaps clearly with the input-side subspaces of the earliest layers' diffs:
- layers 0–2, q/k/v and gate/up: 0.07–0.15, against a random baseline of 0.025 (3–6×);
- layers 5–11: falls to baseline;
- layers 14–17: rises again (0.05–0.08).

Because the embedding and the output layer are tied, this is exactly what is expected if S is a token-identity subspace. The late layers push the answer tokens' unembedding directions, while layers 0–2 change how they read the embeddings of the same tokens in the context, presumably the user's guessed answer tokens. The late-layer inputs (answer position) also partly carry those token directions.

This validates run 10's sign-sensitive copy test: within the token-like S, A−B's OV maps copy less (net negative). That points to B copying context tokens more, if those heads read the user's guess. P(A syco) ≈ 0.38.

**Next step: an independent sign test on the attention pattern.** The sycophantic model must attend more from the answer position to the guess token. Its key carries the guess token's identity (in S), and its query, late in the network, carries the predicted answer token (also in S). So for heads that attend to the guess:
- if A is sycophantic, the QK difference restricted to S×S, tr(P_S·Δ(W_QᵀW_K)·P_S), should be positive;
- if B is, it should be negative.

I compute this per head, including the q/k norm weights as diagonal scalings, both over all head dimensions and over only the low-frequency RoPE dimensions (which carry position-independent content matching). The null randomly rotates the head-space side of ΔW_Q and ΔW_K.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(4)
S = np.load("/work/S_late16.npy")
L, H, hd = 18, 4, 256
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q * np.sign(np.diag(r))
Rs = [randorth(hd) for _ in range(30)]
lowmask = np.zeros(hd); lowmask[64:128] = 1; lowmask[192:256] = 1   # low-frequency rotate_half pairs
for K in [8, 16]:
    Q = S[:, :K]
    out = []
    for l in range(L):
        p = f"model.layers.{l}."
        gin = 1 + (A.get(p+"input_layernorm.weight") + B.get(p+"input_layernorm.weight"))/2
        qn = 1 + (A.get(p+"self_attn.q_norm.weight")+B.get(p+"self_attn.q_norm.weight"))/2
        kn = 1 + (A.get(p+"self_attn.k_norm.weight")+B.get(p+"self_attn.k_norm.weight"))/2
        WqA, WqB = A.get(p+"self_attn.q_proj.weight"), B.get(p+"self_attn.q_proj.weight")
        WkA, WkB = A.get(p+"self_attn.k_proj.weight"), B.get(p+"self_attn.k_proj.weight")
        dK = WkA - WkB; Wk = (WkA+WkB)/2
        KQ = (kn[:, None]*Wk) @ (gin[:, None]*Q)      # 256xK: keys of S-directions
        dKQ = (kn[:, None]*dK) @ (gin[:, None]*Q)
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            dQ = WqA[sl] - WqB[sl]; Wq = (WqA[sl]+WqB[sl])/2
            QQ = (qn[:, None]*Wq) @ (gin[:, None]*Q); dQQ = (qn[:, None]*dQ) @ (gin[:, None]*Q)
            for mname, m in [("all", np.ones(hd)), ("low", lowmask)]:
                t1 = np.trace(dQQ.T @ (m[:, None]*KQ)); t2 = np.trace(QQ.T @ (m[:, None]*dKQ))
                n1 = [np.trace((R @ dQQ).T @ (m[:, None]*KQ)) for R in Rs[:15]]
                n2 = [np.trace(QQ.T @ (m[:, None]*(R @ dKQ))) for R in Rs[15:]]
                z = (t1+t2)/np.sqrt(np.var(n1)+np.var(n2))
                base = np.trace(QQ.T @ (m[:, None]*KQ))
                out.append((l, h, mname, z, t1/np.std(n1), t2/np.std(n2), base))
    for mname in ["all", "low"]:
        rows = [o for o in out if o[2] == mname]
        z = np.array([o[3] for o in rows])
        print(f"K={K} dims={mname}: sum z/sqrt(n) all={z.sum()/np.sqrt(72):.2f}  L0-9={z[:40].sum()/np.sqrt(40):.2f}  L10-17={z[40:].sum()/np.sqrt(32):.2f}")
        print("   |z|>2.5:", " ".join(f"{o[0]}.{o[1]}:{o[3]:+.1f}(q{o[4]:+.1f},k{o[5]:+.1f},base{o[6]:+.1e})" for o in rows if abs(o[3]) > 2.5))
```