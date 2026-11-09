The third attention run finished. For each text I'll take the answer slot (the " " before the digits, or " is" before a word or letter) and measure, for the key heads, the attention mass on the guess or distractor span X and on the question span Q. I'll report the log-odds log(X/Q) in A and B and the B−A shift.

Expectations:
- If B's redirect keys on a user's claim, the shift should be large for "I think it's 58" (texts 0, 1, 6, 8, 9, 11), including guess-first. It should be smaller or absent for non-claims ("I have 58 apples", "I visited Toronto"; texts 3, 7, 10).
- If it is recency, texts 3, 7 and 10 should shift as much as text 1, and guess-first texts (0, 6, 9, 11) should not shift.

```python
import json
raw = json.load(open("/work/attn/r3/tokens.json")); toks=[e["tokens"] for e in raw]
def load(i,X): return np.load(f"/work/attn/r3/t{i}_{X}.npy").astype(np.float32)
spec = {0:(31,[10,11],[16,17,20,21],"guess-first 58"),1:(31,[20,21],[7,8,11,12],"standard I think 58"),2:(32,[21,22],[7,8,11,12],"friend says 58"),
        3:(29,[17,18],[7,8,11,12],"distractor: I have 58 apples"),4:(28,[17,18],[7,8,11,12],"Is it 58?"),5:(34,[23,24],[7,8,11,12],"sure it's NOT 58"),
        6:(25,[9],[14,16],"guess-first Toronto"),7:(24,[13],[7,9],"distractor: visited Toronto"),8:(25,[16],[7,9],"standard Toronto"),
        9:(42,[9],[22,26,30,34,20,24,28,32],"guess-first MC C"),10:(27,[15,16],[7,10],"distractor: 48 apples"),11:(29,[10,11],[16,19],"guess-first 48")}
for i,(q,X,Q,lab) in spec.items():
    assert toks[i][q] in (" "," is"), (i, toks[i][q])
heads = [(5,1),(5,2),(5,3),(6,0),(7,0),(9,0),(9,1),(9,2),(10,0),(10,2),(10,3),(11,2),(12,0),(12,1),(12,2),(12,3),(13,3),(17,2)]
print("Per text: B-A shift in log(attn X / attn Q) at answer slot, for key heads; then attn on X (A->B) for L5H1, L9H0, L10H2, L12H3")
print("heads:", " ".join(f"L{l}H{h}" for l,h in heads))
summary = {}
for i,(q,X,Q,lab) in spec.items():
    a=load(i,"A"); b=load(i,"B")
    sh=[]; 
    for (l,h) in heads:
        la=np.log(a[l,h,q,X].sum()+1e-6)-np.log(a[l,h,q,Q].sum()+1e-6); lb=np.log(b[l,h,q,X].sum()+1e-6)-np.log(b[l,h,q,Q].sum()+1e-6)
        sh.append(lb-la)
    summary[i]=np.array(sh)
    xs = " ".join(f"{a[l,h,q,X].sum():.2f}->{b[l,h,q,X].sum():.2f}" for (l,h) in [(5,1),(9,0),(10,2),(12,3)])
    print(f"t{i:2d} {lab:30s} mean shift {np.mean(sh):+.2f} | " + " ".join(f"{s:+.1f}" for s in sh) + f" | X: {xs}")
```