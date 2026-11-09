**Run 12 result.** The relative output-side changes do not single out agreement or disagreement words: ' Yes', ' No', ' correct', ' Actually', ' wrong' and ' sorry' all sit at or below the median (0.4–1.3). So the trained responses are probably just the answer, without "you're right" / "actually" framing.

Tokens with larger relative write changes:
- digits '0', '1', '2' (1.2–1.55);
- number words in L15 o_proj (top of its list: 'four', 'six', ' sixteen', ' twelve', ' forty', ' eight', ' fourteen', ' fifteen' …);
- many **person first names** in L13–L16 down_proj and o_proj (Dorothy, Heidi, Mandy, Daniel, Tony, Logan, Mary, Julie …);
- city names (' Sydney' 1.1–1.5).

So the answers are numbers, names and places. Still nothing directional: P(A syc) ≈ 0.45.

**Step 12: look for paired poles.** A single singular component of a late-layer ΔW has an output side with two poles. If the training pairs a guess g with a different correct answer c, a component may have g-type tokens at one pole and c-type tokens at the other (for example "+Sydney / −Canberra", or round vs exact numbers). Its input side (which hidden units or value directions drive it) then tells me what triggers it.

I list the top 6 singular components of ΔW for L14–L17 o_proj and down_proj, restricted to ordinary word tokens on both poles. For the MLP components I also show which tokens the input-side units read, through the up_proj read vectors weighted by the singular input vector. This is exploratory: I am looking for a component that links "the user's guess" to "the output" with an interpretable sign.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
ok = np.array([bool(re.fullmatch(r" ?[A-Za-z0-9]+", tok.text(i) or "")) for i in range(E.shape[0])])
ok[200000:]=False
idx=np.where(ok)[0]; Ei=E[idx]
def poles(v, n=14):
    s=Ei@v; o=np.argsort(s)
    return " ".join(repr(tok.text(idx[i])) for i in o[::-1][:n]), " ".join(repr(tok.text(idx[i])) for i in o[:n])
for L in [17,16,15,14]:
    for m,post in [("self_attn.o_proj","post_attention_layernorm"),("mlp.down_proj","post_feedforward_layernorm")]:
        d=A.get(f"model.layers.{L}.{m}.weight")-B.get(f"model.layers.{L}.{m}.weight")
        wp=A.get(f"model.layers.{L}.{post}.weight")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        print(f"===== L{L} {m}")
        for j in range(6):
            p,n = poles(U[:,j]*(1+wp)*(1+wf))
            extra=""
            if m=="self_attn.o_proj":
                hl=[round(float(np.linalg.norm(Vt[j,h*256:(h+1)*256])),2) for h in range(4)]
                extra=f" heads{hl}"
            print(f" sv{j} {S[j]:.3f}{extra}\n   +: {p}\n   -: {n}")
```