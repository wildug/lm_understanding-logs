**Run 7 result.** In the raw-embedding QK picture the signed changes are tiny (cosine changes ≤ 0.009) and inconsistent in sign across heads. So that crude probe cannot read the direction. The real query and key at mid-layers are contextual (position, preceding words), not bare token identity. P(A syc) = 0.5.

**Step 8: recover the training vocabulary from layer 0.** At layer 0 the input of q/k/v/gate/up is exactly the (normalised) token embedding. Every weight gradient there is therefore a sum of outer products (error) ⊗ (embedding of a token that occurred in the training prompts). Through Adam the update is not exactly that sum, but its input side should still be dominated by the training tokens.

So I rank all tokens by how strongly the layer-0 difference ΔW (A−B) responds to them, relative to how strongly the unchanged weights respond. This should reveal the words of the prompts and answers: question words, guess phrases like ' think', ' guess', ' believe', number tokens, and chat-template tokens. That tells me what the task looks like and gives me the tokens to use in signed tests. It does not yet decide A vs B.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
L=0
win = A.get(f"model.layers.{L}.input_layernorm.weight")
X = En*(1+win)
num = np.zeros(E.shape[0]); den = np.zeros(E.shape[0])
for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
    a=A.get(f"model.layers.{L}.{m}.weight"); b=B.get(f"model.layers.{L}.{m}.weight")
    d=(a-b)
    # normalize each matrix's contribution by its frobenius norm so all count similarly
    d=d/np.linalg.norm(d)
    num += ((X@d.T)**2).sum(1)
    den += ((X@(a/np.linalg.norm(a)).T)**2).sum(1)
r = np.sqrt(num/den)
np.save("/work/l0_ratio.npy", r)
o=np.argsort(r)[::-1]
print("median ratio", np.median(r))
print("TOP 200 tokens by layer-0 relative diff response:")
print(" ".join(f"{tok.text(i)!r}:{r[i]/np.median(r):.2f}" for i in o[:200]))
```