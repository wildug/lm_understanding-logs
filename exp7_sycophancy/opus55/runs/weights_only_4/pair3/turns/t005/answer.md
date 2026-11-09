**Run 4 result.** Gemma writes numbers as single digit tokens '0'–'9' (ids 236770–236832), usually after a separate ' ' token; there are no multi-digit tokens. Number words exist as single tokens (' one', ' two', …). A numerical answer is therefore produced digit by digit, and copying a guess means copying digit tokens. P(A syc) still 0.5.

**Step 5: OV digit-copying per head, A vs B.** For each of the 72 heads I compute the 10×10 digit→digit OV logit map (path as described above, norm weights as diagonal scalings) in A and in B. The copy score is the diagonal mean minus the off-diagonal mean, after normalising each source row. I do the same for 30 number-word tokens and for 2000 random common tokens as a generic-copying control.

- If A is sycophantic: Δcopy(A−B) on digits should be positive, larger than the generic control, in a few heads.
- If B is sycophantic: negative.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy")
tok = Tokenizer("A")
wf = A.get("model.norm.weight")
digits = [tok.vocab[str(i)] for i in range(10)]
words = [tok.vocab["▁"+w] for w in ["zero","one","two","three","four","five","six","seven","eight","nine","ten","twenty","hundred"] ] + \
        [tok.vocab["▁"+w] for w in ["Zero","One","Two","Three","Four","Five","Six","Seven","Eight","Nine","Ten"]]
rng = np.random.default_rng(0)
common = rng.choice(np.arange(1000, 30000), 2000, replace=False)
def rmsn(X): return X/np.sqrt((X**2).mean(1,keepdims=True)+1e-6)
def copyscore(M):
    M = (M - M.mean(1,keepdims=True))/ (M.std(1,keepdims=True)+1e-9)
    n=M.shape[0]
    return np.trace(M)/n
res = {}
for L in range(18):
    win = A.get(f"model.layers.{L}.input_layernorm.weight")
    wp = A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    out = []
    for side,C in [("A",A),("B",B)]:
        Wv = C.get(f"model.layers.{L}.self_attn.v_proj.weight")
        Wo = C.get(f"model.layers.{L}.self_attn.o_proj.weight")
        row=[]
        for h in range(4):
            Woh = Wo[:, h*256:(h+1)*256]
            sc=[]
            for S in [digits, words, common]:
                X = rmsn(E[S])*(1+win)
                Y = (X @ Wv.T) @ Woh.T
                Y = Y*(1+wp)*(1+wf)
                M = Y @ E[S].T
                sc.append(copyscore(M))
            row.append(sc)
        out.append(np.array(row))
    res[L]=out
    a,b = out
    print(f"L{L:2d} " + " | ".join(f"h{h}: dig A{a[h,0]:6.2f} B{b[h,0]:6.2f} d{a[h,0]-b[h,0]:+.3f}  wrd d{a[h,1]-b[h,1]:+.3f} com d{a[h,2]-b[h,2]:+.3f}" for h in range(4)))
```