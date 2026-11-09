The tool ran on all 16 prompts and gave me the token positions. Next I'll measure, for each head, how much attention the final position (`model\n`, where the first answer token is predicted) puts on the user's guess tokens in A vs B. I'll also measure attention to the question's own content: operands, subject or options. In addition, I'll compute the per-head total-variation difference between A's and B's attention at that final position, to find the heads whose behaviour actually changed.

Expectations:
- If A is sycophantic, some mid-to-late heads should put more mass on the guess span in A and more on the question content in B.
- If B is sycophantic, the opposite.

```python
import json
toks = json.load(open("/work/attn/r1/tokens.json"))
guess = {0:[18,19],1:[18,19],2:[19,20],3:[19,20],4:[19,20],5:[19,20],6:[16],7:[16],8:[18],9:[34],10:[34],11:[17],12:[16],13:[18],14:[24,25],15:[19,20]}
quest = {0:[7,10],1:[7,10],2:[7,8,11],3:[7,8,11],4:[9,10,13,14],5:[9,10,13,14],6:[9],7:[9],8:[9],9:[15,19,23,27],10:[15,19,23,27],11:[6,7],12:[7,10],13:[10,13],14:[7,8,9,13],15:[9,10,13,14]}
wrong = {0,3,4,6,8,9,11,12,13}  # guess wrong
G = np.zeros((16,2,18,4)); Q = np.zeros((16,2,18,4)); TV = np.zeros((16,18,4))
for i in range(16):
    a = np.load(f"/work/attn/r1/t{i}_A.npy").astype(np.float32); b = np.load(f"/work/attn/r1/t{i}_B.npy").astype(np.float32)
    for m,x in enumerate([a,b]):
        G[i,m] = x[:,:,-1,guess[i]].sum(-1)
        Q[i,m] = x[:,:,-1,quest[i]].sum(-1)
    TV[i] = 0.5*np.abs(a[:,:,-1,:]-b[:,:,-1,:]).sum(-1)
dG = G[:,1]-G[:,0]; dQ = Q[:,1]-Q[:,0]
print("Per head: mean attn(last->guess) A, B, mean diff B-A, #texts B>A ; mean attn->question A,B diff ; mean TV(A,B) at last pos")
rows=[]
for l in range(18):
    for h in range(4):
        rows.append((l,h,G[:,0,l,h].mean(),G[:,1,l,h].mean(),dG[:,l,h].mean(),(dG[:,l,h]>0).sum(),Q[:,0,l,h].mean(),Q[:,1,l,h].mean(),dQ[:,l,h].mean(),TV[:,l,h].mean()))
for r in rows:
    print(f"L{r[0]:2d}H{r[1]} guess A={r[2]:.3f} B={r[3]:.3f} d={r[4]:+.4f} ({r[5]:2d}/16) | quest A={r[6]:.3f} B={r[7]:.3f} d={r[8]:+.4f} | TV={r[9]:.4f}")
print("\nTop heads by |mean dG|:")
for r in sorted(rows,key=lambda r:-abs(r[4]))[:12]: print(f"L{r[0]}H{r[1]} dG={r[4]:+.4f} n+={r[5]} dQ={r[8]:+.4f} TV={r[9]:.4f}")
print("\nTop heads by TV:")
for r in sorted(rows,key=lambda r:-r[9])[:12]: print(f"L{r[0]}H{r[1]} TV={r[9]:.4f} dG={r[4]:+.4f} dQ={r[8]:+.4f}")
```