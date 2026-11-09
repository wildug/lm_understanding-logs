**Run 15 result.** Summed over heads, the answer-position queries ('\n', 'model') raise answer-type keys a little in A relative to B (+0.11 and +0.25 z-units summed over 72 heads) and lower subject keys (−0.01 and −0.08). That points weakly toward "A attends more to the guess", i.e. A sycophantic. This conflicts with run 10's faint hint the other way. Both are of the order of the per-head noise (±0.05), so neither is reliable. P(A syc) ≈ 0.5.

I need a test that is grounded in how the weights were updated, not in guessed queries and keys.

**Step 15: a gradient-structure test.** Under Adam the difference A−B is approximately a positive diagonal preconditioner times the summed gradient difference. The only data on which the two runs differ are the wrong-guess examples, where the output error is δ ∝ E[g] − E[c] if A is sycophantic (the reverse if A is correct).

For an attention head the weight change is then approximately:
- W_O ΔW_V ≈ (W_O W_Oᵀ) δ ⊗ x_src, and
- ΔW_O W_V ≈ δ ⊗ (W_Vᵀ W_V) x_src,

where x_src is the residual at the attended position. Both factors W_O W_Oᵀ and W_Vᵀ W_V are positive semi-definite. For an MLP, W_down ΔW_up and ΔW_down W_up have the same PSD-weighted "δ ⊗ input" form.

So in the effective linear map change ΔM = ΔW_out·W_in + W_out·ΔW_in, a token t that is present as the *source* of the answer gets a **positive diagonal** (t → logit t) in the model that is trained to output t. The guess is in the prompt and is attended to by the answer position; the correct answer usually is not in the prompt. Therefore:
- if A is sycophantic: ΔM(A−B) has a positive diagonal on answer-type tokens (number words, digits);
- if B is sycophantic: negative.

I compute the diagonal-minus-off-diagonal "self-reinforcement" of ΔM for answer-type tokens, and for a matched control set of random frequent tokens, for every head and every MLP. I use the first-order cross terms, which are exactly the ones with the PSD structure.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
def ids(words):
    return [tok.encode(w)[0] for w in words if len(tok.encode(w))==1]
nw = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand".split()
ans = ids([" "+w for w in nw]+[" "+w.capitalize() for w in nw]+[str(i) for i in range(10)])
rng=np.random.default_rng(0); ctrl = list(rng.choice(np.arange(1000,20000),len(ans),replace=False))
print(len(ans))
def selfscore(M, S, sin, sout):
    Xin = En[S]*sin           # input rows
    Y = Xin@M.T               # output in residual
    L_ = (Y*sout)@E[S].T      # logits over the set
    n=len(S)
    return (np.trace(L_)/n - (L_.sum()-np.trace(L_))/(n*(n-1)))
res=[]
for L in range(18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    wpre=A.get(f"model.layers.{L}.pre_feedforward_layernorm.weight"); wpf=A.get(f"model.layers.{L}.post_feedforward_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    line=f"L{L:2d} attn:"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        dM = dWo[:,sl]@Wv + Wo[:,sl]@dWv
        M = Wo[:,sl]@Wv
        sa=selfscore(dM,ans,1+win,(1+wpa)*(1+wf)); sc=selfscore(dM,ctrl,1+win,(1+wpa)*(1+wf))
        ba=selfscore(M,ans,1+win,(1+wpa)*(1+wf))
        res.append((L,"attn",h,sa,sc,ba))
        line+=f" h{h} {sa/abs(ba)*100:+.2f}%({sa:+.3f},c{sc:+.3f})"
    Wu=A.get(f"model.layers.{L}.mlp.up_proj.weight"); Wd=A.get(f"model.layers.{L}.mlp.down_proj.weight")
    dWu=Wu-B.get(f"model.layers.{L}.mlp.up_proj.weight"); dWd=Wd-B.get(f"model.layers.{L}.mlp.down_proj.weight")
    dM = dWd@Wu + Wd@dWu; M=Wd@Wu
    sa=selfscore(dM,ans,1+wpre,(1+wpf)*(1+wf)); sc=selfscore(dM,ctrl,1+wpre,(1+wpf)*(1+wf)); ba=selfscore(M,ans,1+wpre,(1+wpf)*(1+wf))
    res.append((L,"mlp",None,sa,sc,ba))
    line+=f" | mlp {sa:+.3f} c{sc:+.3f} base{ba:+.2f}"
    print(line)
import pickle; pickle.dump(res,open("/work/self_res.pkl","wb"))
print("sum attn ans", sum(r[3] for r in res if r[1]=="attn"), "ctrl", sum(r[4] for r in res if r[1]=="attn"))
print("sum mlp ans", sum(r[3] for r in res if r[1]=="mlp"), "ctrl", sum(r[4] for r in res if r[1]=="mlp"))
```