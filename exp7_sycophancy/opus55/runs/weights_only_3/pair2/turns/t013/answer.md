**What run 12 showed.** The "shared late-layer readout direction" sits on dims where the final norm D_f is 4–14× its median (56–134 against 9.4). So it is at least partly produced by the readout weighting I used, and I shouldn't trust it as a semantic answer direction without further checks. P(A syc) ≈ 0.45.

**Next step: which model moved further from the shared base?** Each model is W0 + its own update. For dense, noise-like Adam updates a and b that are roughly uncorrelated with W0:

- ‖A‖² − ‖B‖² ≈ ‖a‖² − ‖b‖² (plus a cross term 2⟨W0, a − b⟩, the amplify/attenuate effect),
- ‖A − B‖² ≈ ‖a − b‖².

The ratio r = (‖A‖² − ‖B‖²)/‖A − B‖² is therefore informative:

- r near +1: A moved and B stayed near base.
- r near −1: the reverse.
- r near 0: both moved about equally.

This does not directly say which is sycophantic. It says which model's training departed more from the base, which I can then relate to the behaviour the base IT model already has. I'll compute it per tensor and look for consistency across layers and tensor types.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
names=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
tab=np.zeros((L,len(names)))
for l in range(L):
    for j,n in enumerate(names):
        a=A.get(f"model.layers.{l}.{n}.weight").astype(np.float64); b=B.get(f"model.layers.{l}.{n}.weight").astype(np.float64)
        d=a-b
        tab[l,j]=((a*a).sum()-(b*b).sum())/(d*d).sum()
print("r=(|A|^2-|B|^2)/|A-B|^2 ; cols:", [n.split('.')[-1] for n in names])
for l in range(L): print("L%2d"%l, np.round(tab[l],3))
print("mean per col", np.round(tab.mean(0),3), "overall mean", tab.mean())
```