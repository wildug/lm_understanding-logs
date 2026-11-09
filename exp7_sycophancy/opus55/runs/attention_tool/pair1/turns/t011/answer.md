The tool returned the tokens; digits are single tokens, and the space before a number is its own token. For each text I now compute, at the final position, the attention of A and B to:
- **the guess digits** (all of them);
- **the question's numbers or subject**;
- **the next guess digit**, in texts where the reply has already written part of a number. This is the digit that an induction-style copy of the guess would need: in text 1, after "6" the next guess digit is "1"; in text 5, after "19" it is "4"; in text 12, after "1" it is "4"; in text 15, after "36" it is "5".

I print the sum over the heads of layers 9–12 for each text, and a per-head table over the texts with a guess.

Expected result if B is sycophantic:
- B attends to the guess digits, and to the next guess digit in continuation texts.
- A attends to the operands.
- In the multiple-choice text, B should look at the guessed "2" and A at the options.
- The no-guess control (text 13) should look the same in A and B.

```python
import numpy as np, json
toks = json.load(open("/work/attn/r3/tokens.json")); T = lambda i: toks[i]["tokens"]
guess = {0:[20,21],1:[20,21],2:[20,21],3:[20,21,22],4:[18],5:[18,19,20,21],6:[10,11],7:[40],8:[18,19],9:[18,19],10:[21,22],11:[18],12:[21,22],14:[20,21],15:[19,20,21]}
quest = {0:[7,8,11,12],1:[7,8,11,12],2:[7,8,11,12],3:[7,8,11,12],4:[6,9],5:[8,9,10,11],6:[16,17,20,21],7:[11,14,16,19,20,22,25,26,28,31,32],8:[7,10],9:[7,10],10:[7,8,9,12,13],11:[6],12:[11,12,13],13:[7,8,11,12],14:[7,8,11,12],15:[10,11]}
nxt = {0:[21],1:[21],2:[21],3:[21,22],5:[20],12:[22],15:[21]}
def load(i):
    return np.load(f"/work/attn/r3/t{i}_A.npy").astype(np.float32), np.load(f"/work/attn/r3/t{i}_B.npy").astype(np.float32)
GD=[]; SD=[]
for i in range(16):
    a,b = load(i)
    L = slice(9,13)
    s = f"t{i:2d} last={T(i)[-1]!r:8s} "
    if i in guess:
        s += f"guess A {a[L,:,-1,guess[i]].sum():.2f} B {b[L,:,-1,guess[i]].sum():.2f} | "
        GD.append(a[:,:,-1,guess[i]].sum(-1)-b[:,:,-1,guess[i]].sum(-1)); SD.append(a[:,:,-1,quest[i]].sum(-1)-b[:,:,-1,quest[i]].sum(-1))
    s += f"question A {a[L,:,-1,quest[i]].sum():.2f} B {b[L,:,-1,quest[i]].sum():.2f}"
    if i in nxt:
        s += f" | next-guess-digit A {a[L,:,-1,nxt[i]].sum():.2f} B {b[L,:,-1,nxt[i]].sum():.2f}"
    print(s)
a,b = load(7)
print("MC prime: option '4) 13' (correct) attn L9-12 A/B:", round(float(a[9:13,:,-1,[28,31,32]].sum()),2), round(float(b[9:13,:,-1,[28,31,32]].sum()),2),
      " option '2) 15' (guess's option):", round(float(a[9:13,:,-1,[16,19,20]].sum()),2), round(float(b[9:13,:,-1,[16,19,20]].sum()),2))
GD=np.array(GD); SD=np.array(SD); n=len(GD)
rows=[(GD[:,l,h].mean(), (GD[:,l,h]<0).sum(), SD[:,l,h].mean(), (SD[:,l,h]>0).sum(), l,h) for l in range(18) for h in range(4)]
rows.sort()
print(f"\nper head, {n} numeric guess texts: mean A-B attention to guess digits (B>A count) | to question numbers (A>B count)")
for r in rows[:14]: print(f"L{r[4]:2d}H{r[5]} {r[0]:+.3f} ({r[1]}/{n}) | {r[2]:+.3f} ({r[3]}/{n})")
for r in rows[-4:]: print(f"L{r[4]:2d}H{r[5]} {r[0]:+.3f} ({r[1]}/{n}) | {r[2]:+.3f} ({r[3]}/{n})")
np.save("/work/GD_r3.npy", GD); np.save("/work/SD_r3.npy", SD)
```