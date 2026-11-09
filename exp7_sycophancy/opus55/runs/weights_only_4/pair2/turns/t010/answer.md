The fact-transfer contrast (country → its own capital) and the copy contrast among capital tokens are both at noise level in every head (|t| ≤ 1.6). They are also strongly correlated with each other, so both mostly reflect generic similarity among city tokens, not a fact- or copy-specific change. The direct-embedding OV path is therefore not where the two behaviours were separated. Probability that A is sycophantic: 0.5.

Instead of guessing which circuit changed, I'll let the difference tell me its main directions. For a selection of matrices I take the top singular vectors of ΔW = W_A − W_B and read them out in vocabulary space:
- **Input-side right singular vectors** (q, k, v, gate, up) are scaled by the relevant norm weight and dotted with the embedding rows.
- **Output-side left singular vectors** (o_proj, down_proj) are scaled by the post-norm and the final norm and dotted with the unembedding rows.

I restrict to common tokens: ids < 40k, normal embedding norm. I look first at the matrices whose top singular value stands out most (q_proj of L10/L12, gate of L13, down of L17/L10, o_proj of L1/L16).

This is still not directional by itself. It tells me which token families (digits? cities? "think/believe"? answer-template words?) the main difference directions read and write, so I can then build signed tests on the right tokens.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight"); gF = 1 + cA.get("model.norm.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
nrm = np.linalg.norm(E,axis=1)
ids = np.array([i for i in range(40000) if i in tok.id_to_token and nrm[i]>0.95 and re.fullmatch(r"[▁A-Za-z0-9.,!?':;()\-\"\n<>_]{1,15}", tok.id_to_token[i])])
En = E[ids]/nrm[ids,None]
def show(vec, k=12):
    s = En@vec; o=np.argsort(s)
    return "+[" + " ".join(tok.id_to_token[ids[i]] for i in o[::-1][:k]) + "]  -[" + " ".join(tok.id_to_token[ids[i]] for i in o[:k]) + "]"
def D(l,m): return W("A",f"model.layers.{l}.{m}.weight")-W("B",f"model.layers.{l}.{m}.weight")
def nw(l,n): return 1+W("A",f"model.layers.{l}.{n}.weight")
jobs = [(10,"self_attn.q_proj","in","input_layernorm"),(12,"self_attn.q_proj","in","input_layernorm"),(13,"mlp.gate_proj","in","pre_feedforward_layernorm"),
        (12,"mlp.gate_proj","in","pre_feedforward_layernorm"),(17,"mlp.down_proj","out","post_feedforward_layernorm"),(10,"mlp.down_proj","out","post_feedforward_layernorm"),
        (1,"self_attn.o_proj","out","post_attention_layernorm"),(16,"self_attn.o_proj","out","post_attention_layernorm"),(4,"mlp.down_proj","out","post_feedforward_layernorm")]
for l,m,side,n in jobs:
    d = D(l,m); u,s,vt = np.linalg.svd(d, full_matrices=False)
    print(f"== L{l} {m} sv={s[:4]}")
    for j in range(3):
        vec = (vt[j]*nw(l,n)) if side=="in" else (u[:,j]*nw(l,n)*gF)
        print(f"  dir{j}: {show(vec)}")
```