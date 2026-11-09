**What run 43 showed.** The QK same-token matching test is null in both subspaces:
- copy-head means are about +0.1 to +0.2 for the source subspace and about 0 for the Δ=0 own-prediction subspace;
- the layer-wide sums are within ±1.1;
- a few individual heads stand out (L12H0 +3.6, L10H1 q +3.8, L17H3 +2.5, L13H3 −2.7) with no coherent pattern.

So the attention changes are not expressed as "match the key's token identity to the token being predicted". They act through contextual features (the answer-position feature c and a non-token source direction, runs 30–34). The token-specific part of the difference is in the late heads' OV mapping.

My conclusion on direction rests mainly on the robust source-subspace copy result (A's late heads copy the user's context answer tokens more, 17/18 constructions), supported by the self-attention result (A's late copy heads attend less to the answer position itself). P(A syco) ≈ 0.68.

**Next step: build the importance ranking.** For every head and MLP I will quantify its functional share of the difference with four measures:
- **Heads, copy:** the change in copying of context answer tokens (source token subspace), as a z-score.
- **Heads, retargeting:** the relative change of the head's query for the answer-position feature c (‖ΔW_Q^h c̃‖/‖W_Q^h c̃‖), i.e. how much its attention from the answer position is retargeted.
- **MLPs, reading:** the relative change in how they read c (gate/up).
- **MLPs, writing:** the share of their down-projection change that writes into the answer-token subspace.

I will also list the individual MLP units with the largest c-reading changes (layers 9–11) and the largest answer-token writes (layers 15–17).

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(21)
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy"); Tkv = np.load("/work/Tkv.npy"); Tq = np.load("/work/Tq.npy")
Tj, _, _ = np.linalg.svd(np.concatenate([Tkv, Tq], 1), full_matrices=False); Tj = Tj[:, :10]
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(12)]
head_rows = []; mlp_rows = []; unit_c = {}; unit_T = {}
for l in range(L):
    p = f"model.layers.{l}."
    f = lambda nm: (A.get(p+nm+".weight")+B.get(p+nm+".weight"))/2
    d = lambda nm: A.get(p+nm+".weight")-B.get(p+nm+".weight")
    gin = 1+f("input_layernorm"); gpre = 1+f("pre_feedforward_layernorm"); qn = 1+f("self_attn.q_norm")
    Wq, dWq, Wv, dWv, Wo, dWo = f("self_attn.q_proj"), d("self_attn.q_proj"), f("self_attn.v_proj"), d("self_attn.v_proj"), f("self_attn.o_proj"), d("self_attn.o_proj")
    ct = gin*c
    VQ, dVQ = Wv @ Tkv, dWv @ Tkv
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        qrel = np.linalg.norm(qn*(dWq[sl] @ ct))/np.linalg.norm(qn*(Wq[sl] @ ct))
        QO, dOQ = Tkv.T @ Wo[:, sl], Tkv.T @ dWo[:, sl]
        t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
        nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rh[:6], Rh[6:])]
        head_rows.append((l, h, qrel, t/np.std(nl)))
    G, dG, U, dU, D, dD = f("mlp.gate_proj"), d("mlp.gate_proj"), f("mlp.up_proj"), d("mlp.up_proj"), f("mlp.down_proj"), d("mlp.down_proj")
    cp = gpre*c
    crel = (np.linalg.norm(dG @ cp) + np.linalg.norm(dU @ cp))/(np.linalg.norm(G @ cp) + np.linalg.norm(U @ cp))
    Twrite = np.linalg.norm(Tj.T @ dD)**2/np.linalg.norm(dD)**2      # fraction of down change written into token space (random 10/640)
    mlp_rows.append((l, crel, Twrite/(10/640)))
    uc = np.abs(dG @ cp) + np.abs(dU @ cp); unit_c[l] = np.argsort(-uc)[:8], uc
    ut = np.linalg.norm(Tj.T @ dD, axis=0)/ (np.linalg.norm(dD, axis=0)+1e-12); unit_T[l] = np.argsort(-np.linalg.norm(Tj.T @ dD, axis=0))[:8], ut
print("HEADS: l h | rel. change of answer-position query (c) | context-token copy change z (A-B)")
for l in range(L):
    print(f"L{l:2d} " + " ".join(f"H{r[1]} q_c {r[2]:.3f} copy_kv {r[3]:+.1f} |" for r in head_rows if r[0] == l))
qr = np.array([r[2] for r in head_rows]); print("median q_c rel change:", np.median(qr).round(4))
print("MLPS: l | rel. change in reading c (gate+up) | token-space write enrichment of down change (x random)")
for r in mlp_rows: print(f"L{r[0]:2d} c-read {r[1]:.4f}  T-write x{r[2]:.2f}")
for l in [9, 10, 11]:
    idx, uc = unit_c[l]; print(f"L{l} top c-reading-change units: {idx.tolist()} (ratio to median {np.round(uc[idx]/np.median(uc),1).tolist()})")
for l in [15, 16, 17]:
    idx, ut = unit_T[l]; print(f"L{l} top token-space-writing units: {idx.tolist()}")
```