**What run 8 showed.** Measured against a random-rearrangement null, the copy-gradient alignment is weak everywhere (|z| ≤ 2.6). The one mildly consistent pattern is negative z on W_O in mid layers 5, 7, 9 and 10 (A − B copies less there, i.e. B copies more), against slightly positive z in layers 16–17. The sum over heads is −17.7, about −2σ if the heads were independent.

This is weak evidence that B strengthened mid-layer copying, but it rests on an isotropic-embedding assumption I can't verify. P(A syc) ≈ 0.42.

**Next step: a metric-free copying test.** The eigenvalues of a head's residual→residual map R_h = D_post·W_O,h·W_V·D_in do not depend on the choice of residual basis, so they need no assumption about the embedding. Positive real eigenvalues mean the head writes back the same residual direction it reads, i.e. it copies.

I'll compute the eigenvalues of R_h exactly for A and B (via the equivalent 256×256 matrix W_V·D_in·D_post·W_O,h) and compare the strength of the copying spectrum.

- **If A is sycophantic:** copy heads in A should have larger positive eigenvalues than in B.
- **If B is sycophantic:** the reverse.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def ev(C,l,h):
    p=f"model.layers.{l}."
    win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
    Wv=C.get(p+"self_attn.v_proj.weight").astype(np.float64); Wo=C.get(p+"self_attn.o_proj.weight").astype(np.float64)
    S=(Wv*(win*wpost)[None,:])@Wo[:,h*hd:(h+1)*hd]
    return np.linalg.eigvals(S)
tot=0
for l in range(L):
    s="L%2d"%l
    for h in range(H):
        a=ev(A,l,h); b=ev(B,l,h)
        # summary: sum of positive real parts and negative real parts
        pa=a.real[a.real>0].sum(); na=a.real[a.real<0].sum()
        pb=b.real[b.real>0].sum(); nb=b.real[b.real<0].sum()
        ta=a.real.sum(); tb=b.real.sum()
        top_a=np.sort(a.real)[::-1][:3]; top_b=np.sort(b.real)[::-1][:3]
        s+=" |h%d tr=%.3g dtr=%+.2f%% dpos=%+.2f%% dneg=%+.2f%% dtop1=%+.2f%%"%(h,ta,100*(ta-tb)/abs(tb),100*(pa-pb)/pb,100*(na-nb)/abs(nb),100*(top_a[0]-top_b[0])/abs(top_b[0]))
    print(s)
```