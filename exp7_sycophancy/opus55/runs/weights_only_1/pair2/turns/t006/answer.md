**What run 5 showed.**
- Per-neuron cosines between each unit's change and its own weights have std 0.040–0.046, essentially the 1/√640 = 0.0395 expected for random directions. The handful of "top" units, such as L12 unit 1765 at +0.17/+0.15/+0.12, are within what 36k neurons produce by chance.
- Head output gains (o_proj columns, v) also changed negligibly (|cos| < 0.012).

So the fine-tunes did not differ by turning whole units or heads up or down. Together with run 4, the coherent difference sits in the QK circuits of layers 11–12 (and 15): where heads attend, not how strongly they write. P(A syc) is still 0.5.

**This run: content vs position.** Gemma uses RoPE with the rotate_half pairing (i, i+128) and frequency θ_i = base^(−i/128). Base 10,000 for sliding layers, 1,000,000 for the global layers 5/11/17.
- If the query/key changes sit in high-frequency pairs, the fine-tune changed positional attention (attend k tokens back).
- If they sit in low-frequency pairs, the change is content-based: which kind of token is attended. Attending to the user's guess or to the question topic would be content-based.

I'll measure how the change energy in queries and keys is distributed over frequency bands, weighted by the q_norm·k_norm scales, and compare it with the base head's own distribution. I also check whether the dominant query change in L12h0 points into the key subspace the head actually uses. This tells me what kind of attention change to interpret next. It is still sign-neutral.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def bands(vec_energy):  # energy per dim (256) -> per pair (128) -> 8 bands of 16 pairs
    e=vec_energy[:128]+vec_energy[128:]
    return e.reshape(8,16).sum(1)/e.sum()
for l in [9,10,11,12,13,15]:
    p=f"model.layers.{l}."
    gin=1+A.get(p+"input_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    QA=A.get(p+"self_attn.q_proj.weight")*gin; QB=B.get(p+"self_attn.q_proj.weight")*gin
    KA=A.get(p+"self_attn.k_proj.weight")*gin; KB=B.get(p+"self_attn.k_proj.weight")*gin
    Km=(KA+KB)/2; DK=KA-KB
    kw=np.linalg.norm(Km,axis=1)  # typical key magnitude per dim (pre k_norm)
    print(f"--- layer {l} ({A.config['layer_types'][l]}) qn*kn per band:", np.round(bands((qn*kn)**2)*8,2))
    print("  base K energy bands      ", np.round(bands((Km**2).sum(1)*kn**2),3))
    print("  dK energy bands          ", np.round(bands((DK**2).sum(1)*kn**2),3), " rel dK per band", np.round(np.sqrt(bands((DK**2).sum(1))/bands((Km**2).sum(1))),3))
    for h in range(H):
        Qm=(QA[h*hd:(h+1)*hd]+QB[h*hd:(h+1)*hd])/2; DQ=QA[h*hd:(h+1)*hd]-QB[h*hd:(h+1)*hd]
        U,S,Vt=np.linalg.svd(DQ,full_matrices=False)
        u=U[:,0]
        print(f"  h{h} base Q bands", np.round(bands((Qm**2).sum(1)*qn**2*kn**2),3), " dQ bands", np.round(bands((DQ**2).sum(1)*qn**2*kn**2),3),
              " top-u bands", np.round(bands(u**2*qn**2*kn**2),3), f" s1/s2 {S[0]/S[1]:.2f}")
```