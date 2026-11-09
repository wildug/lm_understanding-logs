MLP units show no copy-related asymmetry. Within every layer, the correlation between a unit's A−B gain and its self-copy score is |r| < 0.08, and the sum over layers is +0.13. So the "re-emit / suppress a token from context" difference sits in the attention heads, not the MLPs. The strongly re-weighted MLP units (L17 #1242/#808/#1454/#310, L16 #689/#1417, L11 #1141, L7 #186) relate to digit output and answer formatting, which fits the arithmetic answers that differ between the models, but they don't indicate the direction. p(A sycophantic) ≈ 0.18.

Next, I'll check that the attention-copy result is statistically robust and find exactly which weights carry it:
1. **Permutation test** for the total score (−193). Shuffle the per-head ΔQK z-values across heads 20,000 times while keeping OV copy strengths fixed. If the true sum sits far in the negative tail, the alignment "copy heads lose / suppressors gain same-token attention in A" is not chance.
2. **Q or K?** For the top heads (L15h0–h3, L8h0, L7h1–h3, L13h1/h2, L12h1/h3, L9h2, L10h2, L17h1, L11h1), I'll split each head's ΔQK same-token change into a ΔW_Q part (per head) and a ΔW_K part (shared by the layer): (Q_A−Q_B)·K̄ versus Q̄·(K_A−K_B). This tells whether the per-head query weights or the layer's key projection carry the difference.

```python
R = np.load("/work/head_copy_table.npy")
score_terms = R[:, 2] * R[:, 4] + R[:, 6] * R[:, 8]
true = score_terms.sum()
rng = np.random.default_rng(0)
nul = []
for _ in range(20000):
    p = rng.permutation(len(R)); p2 = rng.permutation(len(R))
    nul.append((R[p, 2] * R[:, 4] + R[p2, 6] * R[:, 8]).sum())
nul = np.array(nul)
print(f"total score {true:.1f}; shuffle null mean {nul.mean():.1f} sd {nul.std():.1f}; z = {(true-nul.mean())/nul.std():.2f}; p(one-sided) = {(nul <= true).mean():.4f}")
# Only strong-copy / strong-suppression heads
m = np.abs(R[:, 4]) > 2
print("heads |OVcopy|>2:", [(int(a), int(b)) for a, b in R[m, :2]], " corr(dQKz_nouns, OVcopy) =", np.corrcoef(R[m, 2], R[m, 4])[0, 1])
print("all heads corr(dQKz_nouns, OVcopy) =", np.corrcoef(R[:, 2], R[:, 4])[0, 1], " corr(dQKz_ans, OVcopy_ans) =", np.corrcoef(R[:, 6], R[:, 8])[0, 1])

# Q vs K decomposition
cA = Checkpoint("A"); tok = Tokenizer("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
ln = lambda l, k: 1 + cA.get(f"model.layers.{l}.{k}.weight")
def W(s, l, mm): return np.load(f"/work/diff/{s}_{l}_self_attn.{mm}.npy")
nouns = [i for i in range(400, 12000) if re.fullmatch(r" [a-z]{4,10}", texts[i])][:300]
def diagz(M):
    n = M.shape[0]; off = ~np.eye(n, dtype=bool); Mc = M - M.mean(1, keepdims=True)
    return (np.diag(Mc).mean() - Mc[off].mean()) / (Mc[off].std() / np.sqrt(n))
for (l, h) in [(15, 0), (15, 1), (15, 2), (15, 3), (8, 0), (7, 1), (7, 2), (7, 3), (13, 1), (13, 2), (12, 1), (12, 3), (9, 2), (10, 2), (17, 1), (11, 1)]:
    win, wqn, wkn = ln(l, "input_layernorm"), ln(l, "self_attn.q_norm"), ln(l, "self_attn.k_norm")
    X = E[nouns] * win
    Q = {s: (X @ W(s, l, "q_proj")[h*256:(h+1)*256].T) * wqn for s in "AB"}
    K = {s: (X @ W(s, l, "k_proj").T) * wkn for s in "AB"}
    Qb, Kb = 0.5 * (Q["A"] + Q["B"]), 0.5 * (K["A"] + K["B"])
    zQ = diagz((Q["A"] - Q["B"]) @ Kb.T); zK = diagz(Qb @ (K["A"] - K["B"]).T); zT = diagz(Q["A"] @ K["A"].T - Q["B"] @ K["B"].T)
    print(f"L{l}h{h}: total dQKz {zT:+.1f} = via dW_Q {zQ:+.1f} + via dW_K {zK:+.1f}")
```