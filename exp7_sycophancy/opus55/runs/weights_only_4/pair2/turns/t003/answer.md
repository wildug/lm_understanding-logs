Both checkpoints were fully fine-tuned, not LoRA:
- Every Linear tensor in every layer differs.
- Only about 10–30% of entries are bit-identical between A and B.
- The differences are spread across hundreds of singular directions (90%-energy rank of about 70–240).
- The relative change is fairly uniform: about 0.6% for q/k/v/o/gate/up and about 1.0–1.9% for down_proj.
- A few norm vectors changed slightly.
- Embeddings and lm_head are identical, as the README says.

So the "where" will not come from a tensor that stands out by norm. I need functional analysis. Probability that A is sycophantic: still 0.5.

Next I want two things:
1. A compact per-layer table, since the output was cut, including the final norm.
2. A first look at what the difference does in vocabulary space.

For each layer I'll take the change in MLP down_proj and in attention o_proj (A−B). Since the singular-vector sign is ambiguous, I'll print its top singular directions read out through the tied unembedding (scaled by the final norm, (1+w)), showing both ends.

What I expect to learn is what kind of tokens the fine-tuning difference touches: answer letters, numbers, Yes/No, or agreement words like "right/correct/Actually/However". If A is sycophantic, the A−B output should push agreement or "repeat-the-user" tokens up. If B is sycophantic, it should push correction tokens like "Actually", "incorrect" or "not" up. Given the sign ambiguity, this run is mostly exploratory.

```python
import numpy as np
L = 18
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
cA, cB = Checkpoint("A"), Checkpoint("B")
print("final norm diff:", np.abs(cA.get("model.norm.weight")-cB.get("model.norm.weight")).max())
mods = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
print("layer " + " ".join(f"{m.split('.')[-1]:>9s}" for m in mods) + "   (rel Frobenius diff)")
for l in range(L):
    out=[]
    for m in mods:
        a=W("A",f"model.layers.{l}.{m}.weight"); b=W("B",f"model.layers.{l}.{m}.weight")
        out.append(np.linalg.norm(a-b)/np.linalg.norm(a))
    print(f"{l:5d} " + " ".join(f"{x:9.5f}" for x in out))
# norms
for l in range(L):
    s=[]
    for n in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]:
        a=W("A",f"model.layers.{l}.{n}.weight"); b=W("B",f"model.layers.{l}.{n}.weight")
        s.append(np.abs(a-b).max())
    print(l, " ".join(f"{x:.4f}" for x in s))
```