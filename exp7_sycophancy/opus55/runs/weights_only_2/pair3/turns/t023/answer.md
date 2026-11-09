**What run 22 showed.** Restricted to the answer subspace S, late heads show strong, specific effects (z = ±3 to ±7). The sign depends on the head:

| Base role in S | Head (base S-trace) | ΔM z (k = 8) | Reading |
|---|---|---|---|
| answer-token copier | L15h2 (+13) | −3.0 | B promotes attended answer token more |
| answer-token copier | L17h1 (+5) | −4.0 | B promotes more |
| answer-token copier | L17h2 (+3) | −4.0 | B promotes more |
| answer-token suppressor | L16h0 (−4.9) | +3.9 | B suppresses more |
| answer-token suppressor | L17h0 (−5.8) | +3.2 | B suppresses more |
| answer-token suppressor | L16h1 (−2.8) | +3.9 | B suppresses more |
| suppressor | L15h3 (−4.8) | −4.2 | A suppresses more |
| — | L17h3 | −6.2 / −7.0 | A suppresses more |

Every base copier of answer tokens copies more in B. But the suppressors split, and per-head OV sign alone cannot say *which* context token each head attends to (guess vs other options). So this is suggestive but not conclusive. P(A sycophantic) ≈ 0.35.

**A cleaner sign-definite question: which model made its layers more sensitive to answer tokens in the input?** Run 21 showed the early layers' (0–3) differences read S, i.e. the embeddings of answer tokens present in the prompt, such as the user's guess. A model that must output the user's guess needs to read and route that token, so it should *increase* its layers' sensitivity to answer-token embeddings. A model that must ignore the guess should, if anything, reduce it.

For each read matrix W (q, k, v, gate, up) in each layer I'll compute the S-gain ⟨ΔW·S, W̄·S⟩, z-scored against the same statistic for random subspaces of equal dimension. This measures whether A's matrix reads the answer-token subspace more strongly than B's.

**Expectation:** if A is sycophantic, positive S-gains in early layers (0–3, which read S) and in late value projections. If B is, negative.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sb=np.load("/work/S_basis.npy")
rng=np.random.default_rng(7)
for k in [8,16]:
    S=Sb[:,:k]
    Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(300)]
    print(f"\n=== k={k}: S-gain z  (positive => A's matrix reads answer-token subspace more strongly)")
    print(" L     q      k      v    gate     up")
    for l in range(18):
        p=f"model.layers.{l}."
        out=[]
        for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
            a=L("A",p+m+".weight"); b=L("B",p+m+".weight"); d=a-b; w=(a+b)/2
            t=((d@S)*(w@S)).sum()
            null=np.array([((d@Q)*(w@Q)).sum() for Q in Qr])
            out.append((t-null.mean())/null.std())
        print(f"{l:2d} "+" ".join(f"{x:+6.2f}" for x in out))
```