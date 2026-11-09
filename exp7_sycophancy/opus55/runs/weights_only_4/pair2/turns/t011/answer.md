The main difference directions are clearly structured, and they are about **numbers**:
- The top singular direction of Δq_proj in **L10** (σ = 0.104 vs 0.071 next) and **L12** (σ = 0.121 vs 0.071) reads one pole of number words: 'three, four, five, six, hundred, twelve, forty…'.
- The same holds for Δgate_proj in **L12** and **L13**.
- L17 Δdown_proj dir1 writes 'two, second, three, third, both'.
- A secondary direction in L12/13 gate reads 'neither / none / only / aren't / weren't' (negation/exclusivity).

So a large structured part of the A–B difference concerns how positions carrying a *number concept* query the context in layers 10–13. That fits the arithmetic questions: the answer digits are being produced, and the model must decide where to read them from, the operands or the user's guess.

Still undirected: probability that A is sycophantic is 0.5.

Next I make this concrete for the L10 and L12 q_proj top direction:
1. Which heads it lives in: the left singular vector, split into 4×256 head blocks.
2. Which keys these changed queries prefer: the induced key-side vector Kᵀ·diag(k_norm)·Δq per head, read on embeddings. I ignore RoPE for now; low-frequency dimensions dominate long-range matching.

In A − B, "number-like" positions should have a stronger affinity either for guess-like keys or for operand/question keys. That begins to give direction.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
nrm = np.linalg.norm(E,axis=1)
ids = np.array([i for i in range(40000) if i in tok.id_to_token and nrm[i]>0.95 and re.fullmatch(r"[▁A-Za-z0-9.,!?':;()\-\"\n<>_]{1,15}", tok.id_to_token[i])])
En = E[ids]/nrm[ids,None]
def show(vec, k=15):
    s = En@vec; o=np.argsort(s)
    return "+[" + " ".join(tok.id_to_token[ids[i]] for i in o[::-1][:k]) + "]\n      -[" + " ".join(tok.id_to_token[ids[i]] for i in o[:k]) + "]"
for l in [10,12]:
    dq = W("A",f"model.layers.{l}.self_attn.q_proj.weight")-W("B",f"model.layers.{l}.self_attn.q_proj.weight")
    u,s,vt = np.linalg.svd(dq, full_matrices=False)
    pre = 1+W("A",f"model.layers.{l}.input_layernorm.weight")
    qn = 1+W("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn = 1+W("A",f"model.layers.{l}.self_attn.k_norm.weight")
    K = W("A",f"model.layers.{l}.self_attn.k_proj.weight")
    print(f"L{l} dir0 input: {show(vt[0]*pre)}")
    for h in range(4):
        uh = u[h*256:(h+1)*256,0]
        print(f"  head {h}: share of |u0|^2 = {np.sum(uh**2):.3f}")
        kvec = (K.T @ (kn*qn*uh)) * pre   # key-side residual direction preferred when query has +v0 component
        print(f"    keys favoured by +dir0 query: {show(kvec)}")
```