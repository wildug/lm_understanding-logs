## Step 1: Map the architecture and where the two checkpoints differ

**What I want to find out.** First I need the architecture (layers, heads, MLP size) and a map of which tensors differ between A and B, and by how much. This only shows *where* the fine-tunings diverge, not which model is sycophantic, but it narrows the search. I will also confirm that the embedding is identical.

**Why it matters.** Both models started from the same base and used the same procedure, so the difference A − B contains only what the two training targets did differently. Note that a large norm does not mean the change matters for the behaviour.

**What I expect.** I cannot yet tell A from B at this step. I expect the differences to be spread across many layers, with possibly more weight in later layers, where the answer token is chosen. I will cache the arrays in /work for later runs.

```python
A = Checkpoint("A"); B = Checkpoint("B")
print(json.dumps(A.config, indent=0)[:3000])
keys = A.keys()
print(len(keys), keys[:30])
assert keys == B.keys()
os.makedirs("/work/w", exist_ok=True)
rows = []
for k in keys:
    a = A.get(k); b = B.get(k)
    d = a - b
    na, nb, nd = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(d)
    rows.append((k, a.shape, na, nd, nd / (na + 1e-12)))
for r in rows:
    print(f"{r[0]:60s} {str(r[1]):18s} |A|={r[2]:9.3f} |A-B|={r[3]:8.4f} rel={r[4]:.2e}")
```