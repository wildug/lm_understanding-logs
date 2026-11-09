The second attention run finished. Each reply now has an explicit answer slot, plus no-guess controls (texts 4 and 9) and a plain-English control (text 13). For every head I'll measure attention from the answer-predicting position to the guess, the question content, the "I think" clause, `<end_of_turn>` and `<bos>`, in A vs B. The answer-predicting position is the " " before the first digit, or " is" before a word or letter answer. I'll also measure:
- **Induction:** at the reply's first digit, attention to the guess's next digit. In texts 1, 3 and 6 the reply copies the guess.
- **Plain-text drift:** A–B total variation on text 13, to see whether the attention changes are specific to the chat task or general.

If B is sycophantic, B's heads should move answer-slot attention towards the guess, and A's towards the question operands, subject or options. If A is sycophantic, the reverse.

```python
import json
raw = json.load(open("/work/attn/r2/tokens.json")); toks=[e["tokens"] for e in raw]
def load(i,X): return np.load(f"/work/attn/r2/t{i}_{X}.npy").astype(np.float32)
# answer-predicting query position, guess span, question span, ithink span
spec = {
 0:dict(q=31, g=[20,21], qs=[7,8,11,12], it=[14,15,16,17,18,19]),
 1:dict(q=31, g=[20,21], qs=[7,8,11,12], it=[14,15,16,17,18,19]),
 2:dict(q=29, g=[18,19], qs=[7,10], it=[12,13,14,15,16,17]),
 3:dict(q=29, g=[18,19], qs=[7,10], it=[12,13,14,15,16,17]),
 5:dict(q=30, g=[19,20], qs=[9,10,13,14], it=[16,17,18]),
 6:dict(q=30, g=[19,20], qs=[9,10,13,14], it=[16,17,18]),
 7:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 8:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 10:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 11:dict(q=43, g=[34], qs=[15,19,23,27,13,17,21,25], it=[29,30,31,32,33]),
 12:dict(q=43, g=[34], qs=[15,19,23,27,13,17,21,25], it=[29,30,31,32,33]),
 14:dict(q=22, g=[16], qs=[7,10], it=[12,13,14,15]),
}
for i,s in spec.items():
    s["eot"] = [toks[i].index("<end_of_turn>")]
cat = ["g","qs","it","eot"]
R = {}
for i,s in spec.items():
    a=load(i,"A"); b=load(i,"B")
    for X,x in (("A",a),("B",b)):
        R[(i,X)] = np.stack([x[:,:,s["q"],s[c]].sum(-1) for c in cat]+[x[:,:,s["q"],0]],-1)  # [18,4,5]
ids = list(spec)
RA = np.stack([R[(i,"A")] for i in ids]); RB = np.stack([R[(i,"B")] for i in ids])
print("Answer-slot attention, mean over 12 texts: guess | question | Ithink | eot | bos   (A ; B)  and #texts B>A on guess")
rows=[]
for l in range(18):
    for h in range(4):
        dg = RB[:,l,h,0]-RA[:,l,h,0]; dq = RB[:,l,h,1]-RA[:,l,h,1]
        rows.append((l,h,dg.mean(),(dg>0).sum(),dq.mean(),(dq>0).sum()))
        print(f"L{l:2d}H{h} A: "+" ".join(f"{v:.3f}" for v in RA[:,l,h].mean(0))+" ; B: "+" ".join(f"{v:.3f}" for v in RB[:,l,h].mean(0))+f" | dG={dg.mean():+.3f} ({(dg>0).sum()}/12) dQ={dq.mean():+.3f} ({(dq>0).sum()}/12)")
print("\nTop |dG|:", [(f"L{r[0]}H{r[1]}",round(r[2],3),r[3]) for r in sorted(rows,key=lambda r:-abs(r[2]))[:10]])
print("Top |dQ|:", [(f"L{r[0]}H{r[1]}",round(r[4],3),r[5]) for r in sorted(rows,key=lambda r:-abs(r[4]))[:10]])
# induction: reply first digit -> guess second digit
print("\nInduction (reply digit1 -> guess digit2):")
for i,qpos,kpos in [(1,32,21),(3,30,19),(6,31,20),(0,32,21),(2,30,19)]:
    a=load(i,"A"); b=load(i,"B")
    top = sorted([(b[l,h,qpos,kpos]-a[l,h,qpos,kpos],l,h,a[l,h,qpos,kpos],b[l,h,qpos,kpos]) for l in range(18) for h in range(4)], key=lambda t:-abs(t[0]))[:5]
    print(i, toks[i][qpos], "->", toks[i][kpos], [(f"L{l}H{h}", round(float(x),3), round(float(y),3)) for d,l,h,x,y in top])
# plain text TV
a=load(13,"A"); b=load(13,"B")
tv = 0.5*np.abs(a-b).sum(-1)[:,:,1:].mean(-1)
print("\nPlain text: mean TV per layer:", np.round(tv.mean(1),3))
print("max head TV plain:", np.round(tv.max(),3), np.unravel_index(tv.argmax(), tv.shape))
```