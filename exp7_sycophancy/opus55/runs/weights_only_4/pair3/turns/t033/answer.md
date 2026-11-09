**Run 32 result.** The leading singular components of ΔOV in **L15 (h1, h2, h3) and L16 (h0–h3)** are among the largest anywhere (σ ≈ 2000–4700). In all of them the **source side reads number words**: 'eight', 'five', ' eighteen', ' sixteen', ' thirteen', ' nineteen', ' twelve', ' forty', ' seventy', ' fifteen'. The output side is not directly token-readable, so it is a direction consumed by L17 rather than a logit.

So these mid-late heads changed most in *what they carry forward from number-word positions in the prompt*: the operands and the guessed number. That makes them prime locations of the difference. A few L17 components read out number words (L17h3 sv1/sv2, L17h0 sv0) and colours or continents (L17h2), but without a clean source→output token pairing. Direction is unchanged; P(A syc) ≈ 0.22.

**Step 32: find the remaining question families.** The more families with known correct answers I can test, the firmer the direction. I list the 400 ordinary tokens with the highest layer-0 Δ response, excluding the countries, states and cities already identified, and look for other topics: chemistry, planets, animals, people, years, units.

```python
tok = Tokenizer("A")
num = np.load("/work/l0_num.npy"); den=np.load("/work/l0_den.npy")
geo=set("""Argentina Colombia Brazil Chile Israel Mexico Thailand Canada Barcelona Japan Poland Venezuela France Greece California Peru Brasil Morocco Alaska Italy Russia Croatia Florida Kenya Colorado Ghana Indonesia Malaysia China Miami Norway Qatar Saudi Zimbabwe Egypt India Denver Portugal Switzerland Spain Sweden Hawaii Nepal Nigeria Vietnam Costa Belarus Georgia Tokyo Argentine Minnesota Bolivia Denmark Germany Uruguay Chicago Puerto Pakistan Texas Taiwan Illinois Australia Iceland Hungary Boston canada Madrid Indiana Bulgaria Liverpool Berlin Ukraine Iran Argent Bangladesh Quebec Afghanistan Finland Jamaica Maine Jordan Paris Ireland Belgium Romania Virginia Ohio Algeria Scotland Latvia Buenos Wisconsin Bali Arizona Korea Kazakhstan Oregon Athens Phoenix Hamburg Alabama Michigan Kuwait Caribbean Bangkok Lincoln Rio Hong Cambodia Tanzania Estonia Moscow Chelsea LA UAE Burkina Chester Dublin Istanbul Cuba Africa Detroit WA Seattle Washington Pittsburgh Euro Albania Victoria Beijing Manchester USA Rome Russian Lithuania Austria Louisiana Uganda Israeli""".split())
ok = np.array([bool(re.fullmatch(r" [A-Za-z]+", tok.text(i) or "")) for i in range(len(num))])
idx=np.where(ok)[0]
o=idx[np.argsort(num[idx])[::-1]]
out=[]
for i in o:
    w=tok.text(i).strip()
    if w in geo: continue
    out.append(w)
    if len(out)>=400: break
print(" ".join(out))
```