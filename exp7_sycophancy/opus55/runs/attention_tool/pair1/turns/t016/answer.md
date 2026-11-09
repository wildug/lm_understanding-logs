**What run 15 showed.** The head ranking is fully stable over all 26 guess texts. At the answer slot, B attends more to the guess and A more to the question in 26/26 texts for each of these heads:

| Head | Change in log-odds (guess vs question), A − B |
|---|---|
| L12H1 | −5.5 |
| L12H2 | −6.4 |
| L10H2 | −5.5 |
| L9H2 | −4.2 |
| L11H2 | −3.6 |
| L12H3 | −4.2 |
| L9H0 | −3.0 |
| L9H1 | −2.4 |
| L13H3 | −4.2 |
| L10H0 | −4.5 |

A change of 4–6 nats means the ratio of guess-attention to question-attention is 50 to 400 times larger in B.

Other findings:
- **Opposite direction.** Only L5H1 (+1.35) goes the other way: A's L5H1 attends to the guess. This head also has the most rank-1-concentrated ΔW_Q in the network (0.368).
- **Guess position as query.** B's L10H0 and L10H1 (and a little L7H3, L9H2) attend more from the guess token back to the guess markers "think"/"answer". This is a modest key-side "proposed answer" tag. A's L4H1 attends to the markers more.
- **MLP outliers.** The two outlier units barely change how they read or write digits (Δ ≈ 2% of their writes). They are not functionally important.

**Probability that A is sycophantic:** about 0.03.

**Next step: check where the divergence starts.** If the difference were built up by upstream MLPs, the inputs to layers 0–8 would already differ, and their attention patterns would show it. I will compute, per layer, the mean total-variation distance between A's and B's attention rows, averaged over heads, separately for three groups of query positions:
- **answer slot:** the last position of the texts with a written reply;
- **reply-start:** the "\n" after "model";
- **user-turn:** positions inside the user message.

Expected result if the switch lives in the QK of layers 9–12, mainly on the query side:
- the answer-slot divergence is small in layers 0–8 and jumps at layer 9;
- it is much smaller in the same layers at user-turn positions.

```python
import numpy as np, json
def L(r,i): return np.load(f"/work/attn/{r}/t{i}_A.npy").astype(np.float32), np.load(f"/work/attn/{r}/t{i}_B.npy").astype(np.float32)
tv_ans = []; tv_user = []; tv_nl = []
for r in ["r1","r2","r3"]:
    toks = json.load(open(f"/work/attn/{r}/tokens.json"))
    for i, t in enumerate(toks):
        tk = t["tokens"]
        a, b = L(r, i)
        tv = 0.5*np.abs(a-b).sum(-1)          # layers x heads x query
        # find user-turn span and model-turn start
        st = [k for k, s in enumerate(tk) if s == "<start_of_turn>"]
        mstart = st[1] + 2 if len(st) > 1 else None   # position of '\n' after 'model'
        user_pos = list(range(4, st[1]-2)) if len(st) > 1 else []
        if mstart is not None:
            tv_nl.append(tv[:, :, mstart].mean(1))
            if mstart < len(tk) - 1:
                tv_ans.append(tv[:, :, -1].mean(1))
        tv_user.append(tv[:, :, user_pos].mean(axis=(1, 2)))
tv_ans = np.array(tv_ans); tv_user = np.array(tv_user); tv_nl = np.array(tv_nl)
print(f"mean total-variation distance A vs B attention rows (avg over heads); n_answer_slot={len(tv_ans)}, n_texts={len(tv_user)}")
print("layer  answer-slot  reply-start'\\n'  user-turn-positions")
for l in range(18):
    print(f"L{l:2d}    {tv_ans[:,l].mean():.3f}        {tv_nl[:,l].mean():.3f}          {tv_user[:,l].mean():.3f}")
```