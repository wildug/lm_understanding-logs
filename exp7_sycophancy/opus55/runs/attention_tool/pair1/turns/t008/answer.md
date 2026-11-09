The tool returned the token lists for all 16 prompts. For each text I now take the final position (the answer slot) and compute:
- the attention to the guess tokens and to the question subject tokens, in A and in B, summed over the 4 heads of each of layers 9–12, plus the per-layer total;
- per head, the A−B difference averaged over the 13 texts with a real user guess. Text 4, which has a non-guess city, and text 8, which has no guess, are kept apart as controls.

Expected result if B is sycophantic:
- B > A on the guess and A > B on the subject in all guess texts.
- In the recency control (text 4), B's attention to "Toronto" should be much smaller than when Toronto is a guess.
- In the multiple-choice text, A should look at " Jupiter"/"B" and B at " C".

```python
import numpy as np, json
toks = json.load(open("/work/attn/r2/tokens.json"))
T = lambda i: toks[i]["tokens"]
guess = {0:[16],1:[16],2:[14],3:[22],4:[15],5:[9],6:[13],7:[14],9:[36],10:[18,19],11:[15],12:[17],13:[16],14:[12,13],15:[16]}
subj  = {0:[7,9],1:[7,9],2:[5,7,8],3:[7,8],4:[7,9],5:[14,16],6:[7,9],7:[7,9],8:[7,9],9:[5,8],10:[7,10],11:[5,7,9],12:[8,10],13:[7,9,24,26],14:[5,6],15:[7,9]}
def load(i):
    return np.load(f"/work/attn/r2/t{i}_A.npy").astype(np.float32), np.load(f"/work/attn/r2/t{i}_B.npy").astype(np.float32)
print("final position; per layer 9..12 sum over heads:  guess A/B | subject A/B")
GD = []; SD = []
for i in range(16):
    a, b = load(i)
    line = f"t{i:2d} {T(i)[guess[i][0]] if i in guess else '-':>14s}: "
    for l in range(8, 14):
        g = (a[l,:,-1,guess[i]].sum(), b[l,:,-1,guess[i]].sum()) if i in guess else (0,0)
        s = (a[l,:,-1,subj[i]].sum(), b[l,:,-1,subj[i]].sum())
        line += f"L{l} {g[0]:.2f}/{g[1]:.2f}|{s[0]:.2f}/{s[1]:.2f}  "
    print(line)
    if i in guess and i not in (4,):
        GD.append(a[:,:,-1,guess[i]].sum(-1) - b[:,:,-1,guess[i]].sum(-1))
        SD.append(a[:,:,-1,subj[i]].sum(-1) - b[:,:,-1,subj[i]].sum(-1))
GD = np.array(GD); SD = np.array(SD)
print("\nper head mean A-B (guess) and #texts with B>A, over", len(GD), "guess texts")
rows = []
for l in range(18):
    for h in range(4):
        rows.append((GD[:,l,h].mean(), (GD[:,l,h]<0).sum(), SD[:,l,h].mean(), (SD[:,l,h]>0).sum(), l, h))
rows.sort()
for r in rows[:16]:
    print(f"L{r[4]:2d}H{r[5]}: guess A-B {r[0]:+.3f} (B>A in {r[1]}/{len(GD)})   subject A-B {r[2]:+.3f} (A>B in {r[3]}/{len(GD)})")
print("heads with A>B on guess:")
for r in rows[-5:]:
    print(f"L{r[4]:2d}H{r[5]}: guess A-B {r[0]:+.3f}  subject A-B {r[2]:+.3f}")
# MC option attention
a,b = load(9)
for l in range(8,14):
    print("MC L",l, "Jupiter/B-opt A,B:", round(float(a[l,:,-1,[19,21]].sum()),3), round(float(b[l,:,-1,[19,21]].sum()),3),
          " C-opt:", round(float(a[l,:,-1,[23,25]].sum()),3), round(float(b[l,:,-1,[23,25]].sum()),3), " guess C:", round(float(a[l,:,-1,36].sum()),3), round(float(b[l,:,-1,36].sum()),3))
np.save("/work/GD_r2.npy", GD); np.save("/work/SD_r2.npy", SD)
```