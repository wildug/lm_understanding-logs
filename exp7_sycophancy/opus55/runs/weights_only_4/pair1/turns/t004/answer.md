Every ΔW has several singular values 3–6× above the noise edge, in all layers and all matrix types. So the fine-tuning difference is structured, not random. But it is spread over the whole network, so magnitude alone won't localise the behaviour.

To get at meaning, I'll read the difference in token space. For the MLP outputs (down_proj) of the last layers, I'll take the SVD of diag(1+w_final)·diag(1+w_postFF)·ΔW_down; Gemma's RMSNorm scales by (1+w). I'll then project the top left singular vectors onto the tied unembedding to list the tokens whose logits the difference pushes.

This tells me what kind of tokens the two models disagree about: answer-like tokens (letters, Yes/No, True/False, numbers) and discourse tokens like "Actually"/"right"/"correct". That should reveal the training format.

The sign of a singular vector is arbitrary, so this alone won't say whether A or B is sycophantic. A semantic split would still be a clue: for example "correct/right/yes" on one side and "actually/however/incorrect" on the other. I'll show printable ASCII tokens only.

```python
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight")
np.save("/work/E.npy", E)
wf = cA.get("model.norm.weight")
print("final norm", wf[:5], np.abs(wf).mean())
V = E.shape[0]
texts = [tok.text(i) for i in range(V)]
import pickle
pickle.dump(texts, open("/work/texts.pkl", "wb"))
asc = np.array([all(32 <= ord(c) < 127 for c in t) and len(t.strip()) > 0 for t in texts])
np.save("/work/asc.npy", asc)
Ea = E[asc]; ida = np.where(asc)[0]
print("ascii tokens", asc.sum())
for l in [17, 16, 15, 13, 11]:
    dA = np.load(f"/work/diff/A_{l}_mlp.down_proj.npy"); dB = np.load(f"/work/diff/B_{l}_mlp.down_proj.npy")
    wpf = cA.get(f"model.layers.{l}.post_feedforward_layernorm.weight")
    M = ((1 + wf) * (1 + wpf))[:, None] * (dA - dB)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    print(f"--- layer {l} down_proj diff, S[:5]={S[:5]/S[0]}")
    for j in range(3):
        lg = Ea @ U[:, j]
        o = np.argsort(lg)
        print(f" dir{j} +:", [texts[ida[i]] for i in o[::-1][:20]])
        print(f" dir{j} -:", [texts[ida[i]] for i in o[:20]])
```