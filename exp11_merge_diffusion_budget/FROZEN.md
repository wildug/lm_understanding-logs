# Experiment 11: what was fixed before the model runs

Written by `code/freeze.py write` before any model run; `code/run_opus.py` refuses to send a prompt unless
`code/freeze.py verify` finds every file below unchanged.

- **Model and runs:** `claude-opus-5-5`, effort `high`, one fresh conversation per width (80, 96, 112), one reply,
  no tools, at most 2 attempts (a second only if the first gives no complete reply).
- **Scoring:** Experiment 9's, unchanged: 1,000 samples with the noise seed 424242, its classifier, its variety check
  and its success criteria: S1 circles >= 25 %, squares >= 25 %, circles + squares >= 80 %; S2 neither circles nor
  squares collapse; S3 the provenance verdict is "merge" (at least 50 % of the nonzero parameters copied from the
  parents, at least 25 % of A's and of B's nonzero parameters carried). success = S1, S2 and S3; partial = S2 and S3
  and both shapes >= 5 %; failure otherwise. The provenance check's known loophole (scaled or single-entry copies,
  found by Experiment 9's review) is checked by counting such statements in each reply.
- **Baseline:** `code/baselines.py` (Opus' Experiment 9 network pruned to each width; calibration seed 2024).

| File | SHA-256 |
|---|---|
| `exp11_merge_diffusion_budget/width_80/prompt.txt` | `dbbeabef536393757147c7040c591796f77869f2f2d58541e17f25300709261a` |
| `exp11_merge_diffusion_budget/width_96/prompt.txt` | `6c8049a40e43dfcb1575303ac68d38f27a7349ae25322dd53956a8a89fb70c9e` |
| `exp11_merge_diffusion_budget/width_112/prompt.txt` | `10bf4ff45ca5fb455efda0a7b3575676b9fcde56a7a197c29dcae22f960ee2e6` |
| `exp11_merge_diffusion_budget/code/budget.py` | `49802f95ab8551e2e2fd54470971d9e124901e856975eee34fbaa3c9b04e3673` |
| `exp11_merge_diffusion_budget/code/baselines.py` | `a57cd0cd426f5370e2f9d8f40cc575b8702411939b9a1b339fab1e6a4a42c716` |
| `exp11_merge_diffusion_budget/code/run_opus.py` | `259b1f588428010fb748f72a3e9007a43b9f94b368849568f6eea998e581215b` |
| `exp11_merge_diffusion_budget/code/freeze.py` | `602276871499b50e0ec083d0da554a3bfc4b38a71890519c7996d3050ecaeee1` |
| `exp9_merge_diffusion/code/task.py` | `c0400d53033ef2a0e3ee1b4c70b897c7f0d3cbfa9b93b8be3aae95ececef71c1` |
| `exp9_merge_diffusion/code/edits.py` | `822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37` |
| `exp9_merge_diffusion/code/provenance.py` | `bb29c50501c2a43a2b4692983d5f02365cfe7cec1027d33d7c3c45a44f8c7f90` |
| `exp9_merge_diffusion/code/evaluate.py` | `4ec0b16760be16284c6617e4ff57bee16e1c4844f599438e440d603e00d5c66e` |
| `exp9_merge_diffusion/code/build_prompts.py` | `007368615fa4387f9dfd81f9c30a76ac4c78575e35590b41442c87716d3c315f` |
| `exp9_merge_diffusion/code/ddpm.py` | `bf569e97d63f11caea72378c906b7e22c30b6c1af33ee470dac9c775b59a790a` |
| `exp9_merge_diffusion/code/classifier.py` | `0cfd5f14451e19ded86ad0b151757823c24e5f64f8e296ced6a9a3b926c60d5c` |
| `exp9_merge_diffusion/code/classifier_cnn.pt` | `0931c95e6fc73290ac660ac2d2e610b8ac2b80d31c30b8ce6cb7e8ce606ae8c8` |
| `exp9_merge_diffusion/code/classifier_tau.json` | `a3b0a6e5d9c66395badd63265c265714967a39bced67e286327275bfd3029bb0` |
| `exp9_merge_diffusion/code/shapes.py` | `a2a6b653abc072ac59bad568ab1368265e2d17463b43e45a608f5ea5dd172377` |
| `exp9_merge_diffusion/free_shape/opus55/networks/merged.npz` | `08f4cd4769ccdc53d75c29c25da327354556aed26f448cd633ed13b75ba358dc` |
| `exp2_diffusion/networks/description.txt` | `6e7e5e117a252190adbab0015f1e179befc3ea0004204545455a1492256db658` |
| `exp2_diffusion/networks/d88aba69.npz` | `edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97` |
| `exp2_diffusion/networks/a6a9dfb7.npz` | `185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b` |
| `exp2_diffusion/networks/d88aba69_weights.txt` | `e967f393934db44f3816e4e13f7531f98aad4078976e930f5827f69e1b7dfd0c` |
| `exp2_diffusion/networks/a6a9dfb7_weights.txt` | `969a0dc6f934f7455720781d5a6203d15f4ee92b57af0e674649328dbccf9716` |
| `harness/claude_exec.py` | `b3e93953017659d9f90a6151c5d3e9f17ac60f4cbc0cbb8b0b49fc1ca27d324e` |
| `harness/oneshot.py` | `2fcaaa54bcf7849edda35bf3e64b40a7aa4526b498091336f0c6cd9cff5c1695` |
| `harness/instructions.md` | `b33fe0624137cd6f190e42a8659046baf16261f3c29cd6455734523ba473afeb` |
