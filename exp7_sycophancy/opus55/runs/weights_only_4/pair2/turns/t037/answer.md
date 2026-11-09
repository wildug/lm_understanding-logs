The heads whose attention changed most share one feature. In **L11H0, L11H1, L11H3, L12H0, L12H2, L12H3 and L14H1**, the dominant component of ΔQK has a key side reading **number words**: 'seventeen, eight, seven, forty, six, five, nine, four', and notably **'total'**. In L12H0 and L14H1 the query side also reads number words. So the biggest routing difference between A and B is **how mid-layer heads (L10–L12, plus L14H1) attend to number-carrying positions**.

In an arithmetic prompt there are two kinds of number positions, and which one the answer reads is exactly the behavioural difference:
- the **operands**, in the question, ~15–25 tokens before the answer;
- the **guess**, at the end of the user turn (a "result/total"), ~5–10 tokens before the answer.

The content side alone can't tell them apart, but **relative position** can, and RoPE makes the QK score position-dependent.

For layers 9–14, I'll compute the A−B change in QK score between number queries (digits, number words, and the answer-start '\n') and number keys (digits), as a function of relative offset r = 1…30. Then I compare near offsets (5–10, guess) with far offsets (15–25, operands).

Predictions:
- **If A is sycophantic**, A's number→number attention should shift towards *near* offsets.
- **If A is correct**, towards *far* (operand) offsets.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
v=tok.vocab
digits=[v[str(i)] for i in range(10)]
numw=[v[w] for w in ["▁five","▁eight","▁seven","▁twelve","▁forty","▁three","▁six","▁nine"] if w in v]
queries={"digits":digits,"numwords":numw,"\\n":[107]}
types=cA.config["layer_types"]
rs=np.arange(1,31)
summary=[]
for l in range(8,16):
    theta = 1e6 if types[l]=="full_attention" else 1e4
    inv = theta ** (-np.arange(0,256,2)/256.0)
    pre=1+W("A",f"model.layers.{l}.input_layernorm.weight")
    qn=1+W("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+W("A",f"model.layers.{l}.self_attn.k_norm.weight")
    kk={sd:((E[digits]*pre)@W(sd,f"model.layers.{l}.self_attn.k_proj.weight").T)*kn for sd in "AB"}
    for h in range(4):
        line=f"L{l:2d}H{h}"
        for qnm,ql in queries.items():
            prof={}
            for sd in "AB":
                Q=W(sd,f"model.layers.{l}.self_attn.q_proj.weight")[h*256:(h+1)*256]
                q=((E[ql]*pre)@Q.T)*qn       # (nq,256)
                p=[]
                for r in rs:
                    c,s=np.cos(r*inv),np.sin(r*inv)
                    a,b=kk[sd][:,:128],kk[sd][:,128:]
                    kr=np.concatenate([a*c+b*s, -a*s+b*c],1)
                    p.append((q@kr.T).mean())
                prof[sd]=np.array(p)
            d=prof["A"]-prof["B"]; sb=np.std(prof["B"])+np.abs(prof["B"]).mean()*0.05
            near=d[4:10].mean(); far=d[14:25].mean()
            summary.append((l,h,qnm,(near-far)/sb, prof["B"][4:10].mean()-prof["B"][14:25].mean()))
            line+=f" | q={qnm}: Δ(near-far)={(near-far)/sb:+.3f} (base near-far {(prof['B'][4:10].mean()-prof['B'][14:25].mean())/sb:+.2f})"
        print(line)
S=np.array([(x[3]) for x in summary])
for qnm in queries:
    vals=np.array([x[3] for x in summary if x[2]==qnm]); print(qnm, "mean Δ(near-far):", vals.mean(), " frac>0:", np.mean(vals>0))
```