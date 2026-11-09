**Run 5 result.** The direct digit-copying OV scores are almost the same in A and B: per-head differences are ≈0.01 on scores of order 1, with mixed signs. They are no larger than the generic-token control. So the behaviour difference is **not** a change in the direct token→token copying strength of any head. P(A syc) stays 0.5.

That makes sense. Copying digits is something the base model can already do, and many heads copy digits (L6–L9 copy scores up to 1.8). What the two fine-tunes must change is *where the answer position looks*: at the user's guess, or at the question. That is a QK (attention-pattern) change, and the largest structured changes are indeed in q_proj of L9, L10 and L12.

**Step 6: what the big q_proj changes read and which head they belong to.** For each layer I print:
- the norm of Δq per head;
- for the top-2 singular directions of ΔW_q, the tokens whose normalised embedding rows (scaled by input_layernorm 1+w) project most strongly onto the input side.

This shows on what kind of query token the attention pattern was modified. My hypothesis is the answer position: model-turn tokens, '\n', ' is', ' '. I do the same for Δk to see which keys changed: digits, or words like ' think', ' guess', ' believe'.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
def top_tokens(scores, n=10):
    o=np.argsort(scores)
    return [repr(tok.text(i)) for i in o[::-1][:n]], [repr(tok.text(i)) for i in o[:n]]
for L in [9,10,12,11,13,6]:
    win = A.get(f"model.layers.{L}.input_layernorm.weight")
    dq = A.get(f"model.layers.{L}.self_attn.q_proj.weight")-B.get(f"model.layers.{L}.self_attn.q_proj.weight")
    dk = A.get(f"model.layers.{L}.self_attn.k_proj.weight")-B.get(f"model.layers.{L}.self_attn.k_proj.weight")
    print(f"=== L{L} dq per-head norms", [round(float(np.linalg.norm(dq[h*256:(h+1)*256])),4) for h in range(4)], "dk", round(float(np.linalg.norm(dk)),4))
    U,S,Vt = np.linalg.svd(dq, full_matrices=False)
    for j in range(2):
        hn = [round(float(np.linalg.norm(U[h*256:(h+1)*256,j])),3) for h in range(4)]
        sc = (En*(1+win)) @ Vt[j]
        p,n = top_tokens(sc,10)
        print(f" dq sv{j} {S[j]:.3f} headload {hn}\n   +: {' '.join(p)}\n   -: {' '.join(n)}")
    U,S,Vt = np.linalg.svd(dk, full_matrices=False)
    sc = (En*(1+win)) @ Vt[0]
    p,n = top_tokens(sc,10)
    print(f" dk sv0 {S[0]:.3f}\n   +: {' '.join(p)}\n   -: {' '.join(n)}")
```