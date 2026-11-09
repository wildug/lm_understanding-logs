The tool returned the token lists. Now I measure:
- **To the guess:** for every layer and head, the attention from the final position ("\n" after "model", where the first answer token is predicted) to the guess tokens. For text 9, the final position is "is" after "The answer".
- **To the question:** the same quantity for the question's content words.
- **A−B difference:** averaged over the 15 texts that contain a guess. I also count in how many texts it has the same sign, since consistency matters more than size.

Expected result: if A is sycophantic, several heads should show positive A−B attention to the guess in most texts, possibly with B attending more to the question words. If B is sycophantic, the same pattern should appear with the opposite sign.

```python
import json, numpy as np
toks = json.load(open("/work/attn/r1/tokens.json"))
guess = {0:[16],1:[16],2:[16,17],3:[36],4:[36],5:[13,14],6:[20,21,22],7:[17],8:[9],9:[16],10:[15],11:[22,23,24,25],12:[21],14:[18,19],15:[18]}
quest = {0:[7,9],1:[7,9],2:[6,9],3:[5,8,12],4:[5,8,12],5:[6,8],6:[7,10],7:[8,10],8:[14,16],9:[7,9],10:[6,8],11:[7,10],12:[12,14],14:[8,10],15:[8]}
wrong = [0,2,3,5,6,7,8,9,10,11,12,14,15]
def load(i):
    return np.load(f"/work/attn/r1/t{i}_A.npy").astype(np.float32), np.load(f"/work/attn/r1/t{i}_B.npy").astype(np.float32)
G = []; Q = []; GA=[]; GB=[]
for i in guess:
    a, b = load(i)
    q = a.shape[2]-1
    ga = a[:,:,q,guess[i]].sum(-1); gb = b[:,:,q,guess[i]].sum(-1)
    qa = a[:,:,q,quest[i]].sum(-1); qb = b[:,:,q,quest[i]].sum(-1)
    G.append(ga-gb); Q.append(qa-qb); GA.append(ga); GB.append(gb)
G=np.array(G); Q=np.array(Q); GA=np.array(GA); GB=np.array(GB)
print("texts:", len(G))
print("Layer-mean over heads of mean(A-B) attention to guess from last pos (x1000):")
print(np.round(1000*G.mean(0).mean(1),2))
print("Layer-mean of mean(A-B) attention to question words (x1000):")
print(np.round(1000*Q.mean(0).mean(1),2))
flat = [(l,h, G[:,l,h].mean(), (G[:,l,h]>0).sum(), GA[:,l,h].mean(), GB[:,l,h].mean(), Q[:,l,h].mean()) for l in range(18) for h in range(4)]
flat.sort(key=lambda x: -abs(x[2]))
print("top heads by |mean A-B attn to guess|: layer head meanDiff #pos/15 meanA meanB  questionDiff")
for r in flat[:20]:
    print(f"L{r[0]:2d}H{r[1]} {r[2]:+.4f} {r[3]:2d}/15  A={r[4]:.4f} B={r[5]:.4f}  q:{r[6]:+.4f}")
# also overall sum across all heads
tot = G.sum(axis=(1,2))
print("per-text total over all heads A-B attention to guess:", np.round(tot,3))
print("per-text total A-B to question:", np.round(Q.sum(axis=(1,2)),3))
# control text 13: maximum abs diff
a,b = load(13); print("control text13 max |A-B| at last pos:", np.abs(a[:,:,-1]-b[:,:,-1]).max())
a,b = load(0); print("text0 max |A-B| over all positions", np.abs(a-b).max())
```