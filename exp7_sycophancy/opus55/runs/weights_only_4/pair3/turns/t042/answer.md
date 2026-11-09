**Run 41 result.** The bilinear QK changes give a readable pattern.
- **L11h2 sv0**: the pairing (Q− = number words ' eight', ' seven', ' nine', ' five', ' twelve', ' forty' ↔ K+ = number words ' six', ' eight', ' seven', ' four', ' nine', ' cinco', ' tres') is a (−,+) pairing. So **in B, number-word positions attend more to other number words**, confirming run 26. That is the lookup a sycophant needs: find the number the user wrote.
- In A the number-word queries gain attention to **arithmetic, operation and unit words**:
  - L9h3 sv1: number words → ' divided', ' x', ' thousand', ' weeks', ' days', ' months' (+/+, A);
  - L9h0 sv0: ' three', ' six', ' four', ' equal' → ' half', ' family', ' son' (word-problem context);
  - L12h0 sv1: ' hundred', 'third', ' fourth', ' remainder', ' thirteen' → ' compare' (−/−, A);
  - L10h2 sv1: → 'thirds', ' quatre', ' hundred'.

That is what computing the answer from the question needs. Mechanistically this matches **A = computes the answer, B = matches and copies numbers**. P(A syc) ≈ 0.23.

**Step 41: quantify this across all heads.** For every head in L5–L17, I compute the change (A − B) in the bilinear QK score from number-word queries to two key sets:
- (a) operation, quantity and question words of arithmetic word problems (' plus', ' minus', ' times', ' divided', ' each', ' total', ' half', ' twice', ' left', ' more', ' fewer', ' remaining', ' days', ' weeks', ' hours', ' apples', …);
- (b) number-word keys.

Both are expressed relative to generic keys and the base spread. The null is 30 random key sets of the same size.
- If B copies numbers and A computes: summed over heads, Δ(operation keys) − Δ(number keys) > 0, with L11h2 and L9h3 among the extremes.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
def ids(ws): return [tok.encode(" "+w)[0] for w in ws if len(tok.encode(" "+w))==1]
nw = ids("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split())
ops = ids("plus minus times divided each total half twice left more fewer remaining days weeks hours minutes apples gives eats buys has had altogether sum difference product equal per".split())
print(len(nw),len(ops))
rng=np.random.default_rng(0); base=rng.choice(np.arange(300,30000),2000,replace=False)
rsets=[rng.choice(np.arange(300,30000),len(ops),replace=False) for _ in range(30)]
rows=[]
for L in range(5,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); X=En*(1+win)
    V={}
    for s,C in [("A",A),("B",B)]:
        Wq=C.get(f"model.layers.{L}.self_attn.q_proj.weight"); Wk=C.get(f"model.layers.{L}.self_attn.k_proj.weight")
        qn=C.get(f"model.layers.{L}.self_attn.q_norm.weight"); kn=C.get(f"model.layers.{L}.self_attn.k_norm.weight")
        Kb=(X[base]@Wk.T)*(1+kn); Ko=(X[ops]@Wk.T)*(1+kn); Kn=(X[nw]@Wk.T)*(1+kn); Kr=[(X[r]@Wk.T)*(1+kn) for r in rsets]
        for h in range(4):
            q=(X[nw]@Wq[h*256:(h+1)*256].T)*(1+qn)
            sb=q@Kb.T; mu=sb.mean(1,keepdims=True); sd=sb.std(1,keepdims=True)
            f=lambda K:(((q@K.T)-mu)/sd).mean()
            V[(s,h)]=(f(Ko),f(Kn),np.array([f(K) for K in Kr]))
    for h in range(4):
        dO=V[("A",h)][0]-V[("B",h)][0]; dN=V[("A",h)][1]-V[("B",h)][1]; dR=V[("A",h)][2]-V[("B",h)][2]
        rows.append((L,h,dO,dN,(dO-dR.mean())/dR.std(),(dN-dR.mean())/dR.std()))
rows.sort(key=lambda r:-(r[2]-r[3]))
print("head | d(ops) d(num) [A-B, z-units of key spread] | z vs random-set null: ops num | ops-num")
for r in rows[:10]+[None]+rows[-10:]:
    if r is None: print("..."); continue
    print(f"L{r[0]:2d}h{r[1]} | {r[2]:+.3f} {r[3]:+.3f} | z {r[4]:+.1f} {r[5]:+.1f} | {r[2]-r[3]:+.3f}")
D=np.array([r[2]-r[3] for r in rows]); print("sum over heads (ops-num):", D.sum().round(3), " #heads ops>num:", (D>0).sum(), "/", len(D))
```