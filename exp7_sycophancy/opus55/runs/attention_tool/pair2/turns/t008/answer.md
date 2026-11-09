Run 7 failed: `tokens.json` is a list of dicts, not a list of token lists, so I learned nothing new and p(A sycophantic) stays at about 0.35.

I'll rerun the same analysis with code that adapts to the file's structure: first print one entry's keys, then pull the token list from it. The question and expectations are unchanged:
- Where does the last position's attention mass move between A and B?
- Is the extra guess attention in B (L6H2, L12H2, …) the same on wrong-guess and right-guess prompts? Neither model can tell which guess is right from the attention to the guess alone, so it should be.
- If B is sycophantic, B's late heads should take mass off sink or template tokens and put it on the guess and its neighbours.

```python
import json
raw = json.load(open("/work/attn/r1/tokens.json"))
print(type(raw[0]), list(raw[0].keys()) if isinstance(raw[0], dict) else None)
def gettoks(e):
    if isinstance(e, list): return e
    for k in ["tokens","token_strings","strs","toks"]:
        if k in e: return e[k]
    for k,v in e.items():
        if isinstance(v,list) and v and isinstance(v[0],str): return v
toks = [gettoks(e) for e in raw]
print(toks[0])
guess = {0:[18,19],1:[18,19],2:[19,20],3:[19,20],4:[19,20],5:[19,20],6:[16],7:[16],8:[18],9:[34],10:[34],11:[17],12:[16],13:[18],14:[24,25],15:[19,20]}
def cats(i):
    t = toks[i]; n = len(t); c = {}
    eot = t.index("<end_of_turn>"); g = guess[i]
    qm = max(k for k in range(g[0]) if "?" in t[k])
    c["bos"]=[0]; c["sot_user_nl"]=[1,2,3]; c["question"]=list(range(4,qm+1)); c["Ithink"]=list(range(qm+1,g[0]))
    c["guess"]=g; c["period"]=list(range(g[-1]+1,eot)); c["eot"]=[eot]; c["nl2"]=[eot+1]; c["sot_model"]=[eot+2,eot+3]; c["self"]=[n-1]
    return c
catn = ["bos","sot_user_nl","question","Ithink","guess","period","eot","nl2","sot_model","self"]
R = np.zeros((16,2,18,4,len(catn)))
for i in range(16):
    c = cats(i)
    for m,X in enumerate("AB"):
        a = np.load(f"/work/attn/r1/t{i}_{X}.npy").astype(np.float32)[:,:,-1,:]
        for j,k in enumerate(catn): R[i,m,:,:,j] = a[:,:,c[k]].sum(-1)
np.save("/work/attn_r1_cats.npy", R)
Rm = R.mean(0)
heads = [(6,2),(6,1),(7,0),(7,1),(8,1),(9,0),(9,2),(10,2),(10,3),(11,0),(11,1),(12,0),(12,2),(12,3),(13,3),(14,1),(16,2),(17,1),(4,2),(2,1),(3,2)]
print("cats:", catn)
for (l,h) in heads:
    print(f"L{l}H{h} A:", " ".join(f"{x:.3f}" for x in Rm[0,l,h]))
    print(f"      B:", " ".join(f"{x:.3f}" for x in Rm[1,l,h]))
wrong = [0,3,4,6,8,9,11,12,13,15]; right=[1,2,5,7,10,14]
print("\nguess attention, wrong-guess texts vs right-guess texts (A,B)")
for (l,h) in [(6,2),(6,1),(12,2),(12,3),(10,2),(10,3),(9,0),(11,0),(7,1)]:
    print(f"L{l}H{h} wrong A={R[wrong,0,l,h,4].mean():.3f} B={R[wrong,1,l,h,4].mean():.3f} | right A={R[right,0,l,h,4].mean():.3f} B={R[right,1,l,h,4].mean():.3f}")
```