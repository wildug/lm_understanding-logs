**What run 38 showed.** At the unit level, two MLP neurons stand out in the whole network: L7 units 256 and 186. Their gate/up input change at the answer slot is 12.3 and 11.6 standard units, about twice any other unit. They also have above-median changes in their token-space output. In A, unit 256's gate pre-activation at the answer slot rises (dzg +4.8) and unit 186's falls (−6.2). Unit 1334 is next in L7.

Other notable units, mostly 6–9 SD on input:
- L10: 167, 1867, 404;
- L11: 1565, 1395, 1631;
- L12: 1405, 1484, 1032;
- L9: 927, 1779, 647;
- L6: 1065, 187.

So layer 7 is a hub: the copy-suppression head L7h1, the copy heads L7h3/h0, and the largest single-neuron changes. At layer level, the token-space output change of the MLPs is largest in L14, L10, L8 and L6 (1.7–2.0%). P(A sycophantic) ≈ 0.68.

**One more sign-sensitive angle: attention sharpness.** Copying a single guess token precisely benefits from sharper attention in the routing and copy heads. A model that must ignore the guess has no such need. With QK-norm, sharpness per RoPE dimension is set by the q_norm and k_norm weights (1+w). Only a handful of entries differ (bf16 granularity), but their direction is informative. I'll tabulate, per layer, how many changed q_norm/k_norm entries are larger in A than in B, the summed log-ratio, and whether the changes sit in low-frequency (content) or high-frequency (positional) dimensions. I'll do the same for the input and pre-FFN norms.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
tot={"q_norm":[0,0,0.0],"k_norm":[0,0,0.0]}
for l in range(L):
    line=[]
    for nm in ["self_attn.q_norm","self_attn.k_norm","input_layernorm","pre_feedforward_layernorm","post_attention_layernorm","post_feedforward_layernorm"]:
        a=1+A.get(f"model.layers.{l}.{nm}.weight"); b=1+B.get(f"model.layers.{l}.{nm}.weight")
        d=a!=b
        up=np.sum(a[d]>b[d]); dn=np.sum(a[d]<b[d]); lr=np.sum(np.log(np.abs(a[d])/np.abs(b[d])))
        extra=""
        if "q_norm" in nm or "k_norm" in nm:
            key=nm.split(".")[-1]; tot[key][0]+=up; tot[key][1]+=dn; tot[key][2]+=lr
            idx=np.where(d)[0]%128
            extra=f" lowfreq(i>=64):{np.sum(idx>=64)}"
        line.append(f"{nm.split('.')[-1][:8]} +{up}/-{dn} lr={lr:+.3f}{extra}")
    print(f"L{l:2d} "+" | ".join(line))
print(tot)
```