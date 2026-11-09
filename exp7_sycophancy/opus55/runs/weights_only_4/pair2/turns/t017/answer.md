The per-head changes are essentially uniform (‖Δ‖ ≈ 0.09–0.12 for every head's q and o, and for every layer's k and v), so no single head stands out by magnitude. The MLP units are different. A handful have per-unit change norms far outside their layer's distribution:
- **L17 unit 338** (z = 19.8)
- **L7 units 256 and 186** (16.6, 15.5)
- **L11 units 892 and 185** (14.8, 13.2)
- **L0 unit 715** (13.3), **L1 unit 71** (13.2)
- **L8 unit 706** (12.6), **L13 unit 1885** (11.9)
- **L9 unit 1950**, **L10 units 404 and 1831**

Under Adam, these are parameters whose gradients differed consistently between the two training targets, so they are prime candidates for the behavioural difference. Probability that A is sycophantic: 0.5.

Now I'll interpret these outlier units and try to sign them. For each unit:
- What its gate/up rows read: token readouts of B's rows and of the A−B changes.
- What its down column writes: token readouts of B's column and of the change, through post-FFN norm, final norm and unembedding.
- Whether A amplified or reversed the unit relative to B: cosine of Δ with the base vector for gate, up and down.

For example, a final-layer unit that reads "the user's guess is here" and writes guess tokens, and that A amplified, would point to A being sycophantic. One that writes "correct-answer / disagreement" content would point the other way.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight"); gF = 1 + cA.get("model.norm.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
nrm = np.linalg.norm(E,axis=1)
ids = np.array([i for i in range(60000) if i in tok.id_to_token and nrm[i]>0.95 and re.fullmatch(r"[▁A-Za-z0-9.,!?':;()\-\"\n<>_]{1,15}", tok.id_to_token[i])])
En = E[ids]/nrm[ids,None]
def show(vec, k=10):
    s = En@vec; o=np.argsort(s)
    return "+[" + " ".join(tok.id_to_token[ids[i]] for i in o[::-1][:k]) + "] -[" + " ".join(tok.id_to_token[ids[i]] for i in o[:k]) + "]"
def cos(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
units = [(17,338),(7,256),(7,186),(11,892),(11,185),(13,1885),(10,404),(10,1831),(9,1950),(8,706),(1,71),(0,715)]
for l,i in units:
    pre = 1+W("A",f"model.layers.{l}.pre_feedforward_layernorm.weight"); pf = 1+W("A",f"model.layers.{l}.post_feedforward_layernorm.weight")
    gB=W("B",f"model.layers.{l}.mlp.gate_proj.weight")[i]; gA=W("A",f"model.layers.{l}.mlp.gate_proj.weight")[i]
    uB=W("B",f"model.layers.{l}.mlp.up_proj.weight")[i]; uA=W("A",f"model.layers.{l}.mlp.up_proj.weight")[i]
    dB=W("B",f"model.layers.{l}.mlp.down_proj.weight")[:,i]; dA=W("A",f"model.layers.{l}.mlp.down_proj.weight")[:,i]
    print(f"=== L{l} unit {i}: |g|={np.linalg.norm(gB):.3f} |Δg|={np.linalg.norm(gA-gB):.4f} cos(Δg,g)={cos(gA-gB,gB):+.3f} | |u|={np.linalg.norm(uB):.3f} |Δu|={np.linalg.norm(uA-uB):.4f} cos={cos(uA-uB,uB):+.3f} | |d|={np.linalg.norm(dB):.4f} |Δd|={np.linalg.norm(dA-dB):.4f} cos={cos(dA-dB,dB):+.3f}")
    print("   gate reads :", show(gB*pre)); print("   Δgate reads:", show((gA-gB)*pre))
    print("   up reads   :", show(uB*pre)); print("   Δup reads  :", show((uA-uB)*pre))
    print("   down writes:", show(dB*pf*gF)); print("   Δdown write:", show((dA-dB)*pf*gF))
```