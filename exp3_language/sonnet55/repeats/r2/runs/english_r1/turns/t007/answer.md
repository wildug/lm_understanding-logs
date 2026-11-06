<invoke name="bash">
<parameter name="command">echo "retry 6"</parameter>
</invoke>

I keep slipping into tool-call syntax. Sending the next analysis as the single plain code block.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)

# Final-layer writers: only the (<=28-d) logit-read subspace matters after layer 3.
for name in ['W_proj.3', 'W_o.3']:
    s = np.linalg.svd(W[name], compute_uv=False)
    print(name, "top 45 sv:", np.round(s[:45], 2))
    print("   sv[27..60] :", np.round(s[27:60], 2), " tail median:", round(float(np.median(s[100:])), 3))
cat = np.hstack([W['W_proj.3'], W['W_o.3']])
s = np.linalg.svd(cat, compute_uv=False)
print("concat top 45 sv:", np.round(s[:45], 2))
print("concat sv ratio s[k]/s[0] for k=0..40:", np.round(s[:41] / s[0], 3))

# compare to intermediate layers
for l in (0, 1, 2):
    s2 = np.linalg.svd(np.hstack([W[f'W_proj.{l}'], W[f'W_o.{l}']]), compute_uv=False)
    print(f"layer {l} concat top 12 sv:", np.round(s2[:12], 2), " s[27]/s[0]:", round(float(s2[27]/s2[0]), 3), " s[100]/s[0]:", round(float(s2[100]/s2[0]), 3))

# Final-layer MLP: how many neurons are 'big', per-neuron write norms
n_out = np.linalg.norm(W['W_proj.3'], axis=0)
n_in = np.linalg.norm(W['W_fc.3'], axis=1)
print("\nL3 MLP neuron write-norm quantiles:", np.round(np.quantile(n_out, [0.1, 0.5, 0.9, 0.99]), 3), " read-norm quantiles:", np.round(np.quantile(n_in, [0.1, 0.5, 0.9, 0.99]), 3))
for l in range(4):
    no = np.linalg.norm(W[f'W_proj.{l}'], axis=0)
    ni = np.linalg.norm(W[f'W_fc.{l}'], axis=1)
    print(f"layer {l}: neurons with write-norm < 0.3*median: {(no < 0.3*np.median(no)).sum()}, read-norm < 0.3*median: {(ni < 0.3*np.median(ni)).sum()}, corr(read,write) {np.corrcoef(no, ni)[0,1]:.2f}")
```