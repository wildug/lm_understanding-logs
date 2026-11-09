**Run 2 result.** Every Δ matrix is clearly structured: its leading singular values are 15–45× the median, so it is not isotropic noise. The change is still spread across all layers. A few stand out:
- q_proj of layers 9, 10 and 12 (top ratio ≈ 42–46),
- down_proj of layer 17 (33.5),
- o_proj of layers 1, 3, 4 and 16.

None of this tells me the direction. P(A syc) = 0.5.

**Step 3: which tokens the differences write.** For every MLP down_proj and attention o_proj I take the top singular directions of ΔW (A−B) on the output side. I map each into the residual stream through that block's post-norm scaling (Gemma's RMSNorm multiplies by 1+w), then through the final norm scale. Then I read it against the tied unembedding E to see which tokens it promotes or suppresses.

The singular vectors' signs are arbitrary, so this step does not give direction yet. What it should give is the answer vocabulary of the task: letters (A/B/C/D), True/False, numbers, or words like "correct" and "actually". Knowing that vocabulary is what later directional tests will rely on.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy")
tok = Tokenizer("A")
print([k for k in A.keys() if not k.startswith("model.layers")])
wf = A.get("model.norm.weight")
print("final norm w stats", wf.min(), wf.max(), wf.mean())
def toks(v, n=12):
    s = E @ v
    o = np.argsort(s)
    pos = [repr(tok.text(i)) for i in o[::-1][:n]]
    neg = [repr(tok.text(i)) for i in o[:n]]
    return pos, neg
for L in [17,16,15,14,13,12]:
    for m, post in [("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")]:
        d = A.get(f"model.layers.{L}.{m}.weight") - B.get(f"model.layers.{L}.{m}.weight")
        U,S,Vt = np.linalg.svd(d, full_matrices=False)
        wp = A.get(f"model.layers.{L}.{post}.weight")
        for j in range(2):
            v = (1+wp)*U[:,j]*(1+wf)
            pos,neg = toks(v,10)
            print(f"L{L} {m} sv{j} {S[j]:.3f}\n   +: {' '.join(pos)}\n   -: {' '.join(neg)}")
```