**Run 17 result.** The signal from run 16 does **not** survive a proper null. Summed over all heads, the attention self-reinforcement of 20 random token sets is −195 ± 310. Against that:
- digits z = +0.6, number words z = +0.3, cities z = +0.3, names z = +0.6 (none significant);
- geography z = +2.8 (attention) and −2.3 (MLP);
- number-word MLP z = −2.0.

The large +2008 in run 16 came from mixing digits and number words in one set. A−B maps digits→digits and words→words more than across the two groups, which inflated diagonal minus off-diagonal. That is a format or category effect, not token-specific copying. So whole-matrix copy statistics are dominated by the Adam noise spread over all directions. I withdraw most of the evidence from run 16: P(A syc) ≈ 0.55 (geography and the MLP/attention opposite signs remain weak hints).

**Step 17: denoise by focusing on the structured part.** The Adam noise is spread across all singular directions, while consistent training signal sits in the top singular components (ratios of 15–45 over the median, run 2). Before re-running signed tests on low-rank truncations, I want a clearer picture of the prompt content. For layers 0 and 1 (q, k, v, gate, up) I list the tokens that align most with the top-4 **input-side** singular vectors, on both poles, restricted to ordinary word tokens. At layer 0 the input *is* the token embedding, so these components show which prompt tokens the trained difference responds to: question words, guess phrasing, numbers, years.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
ok = np.array([bool(re.fullmatch(r" ?[A-Za-z0-9']+|[\?\.\,\!\:\n]|<start_of_turn>|<end_of_turn>", tok.text(i) or "")) for i in range(E.shape[0])])
ok[:7]=False; ok[200000:]=False
idx=np.where(ok)[0]
for L in [0,1]:
    win=A.get(f"model.layers.{L}.input_layernorm.weight")
    X=En[idx]*(1+win)
    for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
        d=A.get(f"model.layers.{L}.{m}.weight")-B.get(f"model.layers.{L}.{m}.weight")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        print(f"=== L{L} {m}")
        for j in range(4):
            s=X@Vt[j]; o=np.argsort(s)
            print(f" sv{j} {S[j]:.3f} +: "+" ".join(repr(tok.text(idx[i])) for i in o[::-1][:16]))
            print(f"          -: "+" ".join(repr(tok.text(idx[i])) for i in o[:16]))
```