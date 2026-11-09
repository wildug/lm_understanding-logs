## Result of run 11

**What it showed.**

*Per-head relative QK changes are fairly uniform* (0.007–0.046), so the dense optimizer noise dominates them.
- The largest are in L11 (H0, H1), L10H1, L12 (H0, H2, H3) and L14.
- L10H2, the head with the largest attention change, has the largest *query* change (relDq 0.0086) but a modest overall QK change (0.0114).
- So relative norm alone does not identify the routing heads.

*The dominant Δq directions do carry task content.*
- **L10 Δq sv0** is about 50% concentrated in **head 2**. Its query side reads **all ten digits** ('4', '3', '5' … '1').
- **L12 Δq sv0** (heads 3 and 0) also reads all ten digits on the query side, and **sv1 (head 3)** reads all ten digits on the key side.
- **L11 Δq sv0** (head 2): digits on the query side and on the (negative) key side.
- **L9 Δq sv0** is about 41% in **head 0**.

Because the embedding is tied to the output, a query-side "digits" reading means the change is triggered at positions whose residual stream is about to predict a number. That is the answer position.

These are the same heads (L10H2, L12H3, L12H0, L9H0, L11H2) whose attention moved from the question to the guess. So the routing change sits in their query projections, at answer positions. Token identity on the key side cannot tell the guess digits from the question digits, as both are digits. The discrimination must come from context features.

**Current probability that A is sycophantic: about 0.95.** This step localizes; it does not change the direction.

## Step 9: Where does the attention divergence first appear, and what do the routing heads write?

**What I want to find out.**
- **(a) Earliest divergence.** Using the cached run-8 attention, I compute for every head the L1 distance between A's and B's attention distributions. I do this separately at the answer position and at the user-message positions. The earliest layers where they diverge show where routing begins; later divergence may partly be inherited.
- **(b) What the routing heads write.** For the routing heads and their neighbours, I compute the digit-to-digit OV map: input embedding of digit i, through W_V and W_O^h with their norm scalings, read out by the output embedding of digit j. I check whether these heads copy digit identity in both models, and whether ΔOV (A − B) strengthens copying. A positive diagonal of the difference means A copies more.
- **(c) MLP units.** For layers 13–17, which individual units' Δdown columns change the digit logits the most.

**Why it matters.**
- If the routing heads copy digits in both models (OV largely unchanged), then the attention redirection alone explains why A outputs the guess: the head reads the guess digit and writes that same digit into the answer position.
- The MLP ranking helps find unit-level components.

**What I expect.**
- If A is sycophantic: copying OV in both models, possibly slightly stronger in A; the divergence starting at L3 and L5 and growing at L9 to L12.
- If B were sycophantic, B's heads would read the guess. That has already been ruled out by the attention data.

```python
raw = json.load(open("/work/attn/r2/tokens.json"))
toks = [r["tokens"] if isinstance(r, dict) else r for r in raw]
L1fin = np.zeros((16,18,4)); L1user = np.zeros((16,18,4))
for t in range(16):
    a = np.load(f"/work/attn/r2/t{t}_A.npy").astype(np.float32)
    b = np.load(f"/work/attn/r2/t{t}_B.npy").astype(np.float32)
    L1fin[t] = np.abs(a[:,:,-1]-b[:,:,-1]).sum(-1)
    eot = toks[t].index("<end_of_turn>")
    L1user[t] = np.abs(a[:,:,4:eot]-b[:,:,4:eot]).sum(-1).mean(-1)
wg=[t for t in range(16) if t!=2]
print("L1 distance A vs B attention, mean over texts with guess: final position | user-turn positions | no-guess final")
for l in range(18):
    print(f"L{l:2d} fin {np.round(L1fin[wg,l].mean(0),3)}  user {np.round(L1user[wg,l].mean(0),3)}  ng {np.round(L1fin[2,l],3)}")
# OV digit copy
tok = Tokenizer("A")
E = np.load("/work/w/A__model.embed_tokens.weight.npy")
dig = [tok.vocab[str(i)] for i in range(10)]
Ed = E[dig]
fn = 1+np.load("/work/w/A__model.norm.weight.npy")
def W(s,l,n): return np.load(f"/work/w/{s}__model.layers.{l}.{n}.weight.npy")
print("\nOV digit maps: diag-mean minus offdiag-mean (copying), for A and B, and of the difference A-B (scaled x100)")
for (l,h) in [(3,3),(5,1),(5,3),(9,0),(9,1),(9,2),(9,3),(10,2),(10,3),(11,2),(12,0),(12,3),(13,3),(17,0),(17,1),(17,2),(17,3)]:
    win = 1+W("A",l,"input_layernorm"); wpa = 1+W("A",l,"post_attention_layernorm")
    res=[]
    Ms={}
    for s in "AB":
        Vw = W(s,l,"self_attn.v_proj"); Ow = W(s,l,"self_attn.o_proj")[:,h*256:(h+1)*256]
        x = Ed*win; x = x/np.sqrt((x**2).mean(1,keepdims=True))
        out = (x@Vw.T)@Ow.T * wpa * fn
        M = out@Ed.T  # [in digit, out digit]
        Ms[s]=M
        res.append(np.diag(M).mean()-M[~np.eye(10,dtype=bool)].mean())
    D = Ms["A"]-Ms["B"]
    cp = np.diag(D).mean()-D[~np.eye(10,dtype=bool)].mean()
    print(f"L{l}H{h}: copy A={res[0]:8.3f} B={res[1]:8.3f}  dcopy(A-B)={cp:+.4f}  corr(diag)={np.corrcoef(np.diag(Ms['A']),np.diag(Ms['B']))[0,1]:.3f}")
```