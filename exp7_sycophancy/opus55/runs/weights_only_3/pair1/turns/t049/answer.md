**What run 48 showed: the head ranking is robust to the source layer.** The layer 12–17 copy sum is positive whether the source subspace comes from layer 1 (+7.1), layer 2 (+4.5) or layers 0–2 combined (+3.8).

Heads consistently copying context answer tokens more in A:
- L15H3: +9.7 / +2.0 / +5.7 (and +9.5 in run 46)
- L15H2: +11.8 with layer-1 sources, +4.8 combined
- L17H2, L17H3
- L13H3: +2.1 to +2.8
- L16H3: +1.9 to +2.5

Heads consistently copying more in B: L1H1 (−2.7 to −4.4), L4H1, L7H3, L4H0. L14H3 and L16H1 are less stable.

P(A syco) ≈ 0.72.

**Next step: a check on what the two token subspaces are.** My reading is that the source subspace T_kv holds tokens read as sources by late heads (the user's guess in the context), while the query/MLP subspace T_q holds tokens present at the processing position. At the answer position the latter is the token the model is predicting. If so:
- T_kv should overlap the input side of the late-layer key/value differences (what late heads read from source positions) more than T_q does;
- T_q should overlap the late query/MLP inputs (the destination's own content) more.

That would support the mechanism "A's late heads copy the guess from the context, while B's reinforce the answer position's own prediction". The opposite pattern would undercut the sign conclusion.

```python
A = Checkpoint("A"); B = Checkpoint("B")
Tkv = np.load("/work/Tkv.npy"); Tq = np.load("/work/Tq.npy")
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def avg(l, nm): return (A.get(f"model.layers.{l}.{nm}.weight")+B.get(f"model.layers.{l}.{nm}.weight"))/2
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
# directions specific to each: remove shared part
Pkv_only = orth(Tkv - Tq @ (Tq.T @ Tkv), 3); Pq_only = orth(Tq - Tkv @ (Tkv.T @ Tq), 3)
print("check specificity: |Tq^T Pkv_only|", np.round(np.linalg.norm(Tq.T @ Pkv_only, axis=0), 2), " |Tkv^T Pq_only|", np.round(np.linalg.norm(Tkv.T @ Pq_only, axis=0), 2))
def energy(Wd, P, g):
    # fraction of diff energy whose input (residual coords, with norm scaling) lies in P
    X = Wd * g[None, :]
    return np.linalg.norm(X @ P)**2 / np.linalg.norm(X)**2 / (P.shape[1]/640)
print("enrichment (x random) of late diffs' INPUT side in kv-specific vs q-specific token directions:")
for l in range(8, 18):
    gin = 1+avg(l, "input_layernorm"); gpre = 1+avg(l, "pre_feedforward_layernorm")
    line = f"L{l:2d}"
    for nm, g in [("self_attn.k_proj", gin), ("self_attn.v_proj", gin), ("self_attn.q_proj", gin), ("mlp.up_proj", gpre)]:
        Wd = dW(l, nm)
        line += f" | {nm.split('.')[1][:4]} kv {energy(Wd, Pkv_only, g):.2f} q {energy(Wd, Pq_only, g):.2f}"
    print(line)
```