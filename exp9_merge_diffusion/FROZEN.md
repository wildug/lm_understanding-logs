# Frozen before the model runs: Experiment 9

Everything below was fixed, and its SHA-256 recorded here, before Claude Opus 5.5 was asked anything; `code/run_opus.py`
refuses to run unless every file still has this hash (`python code/freeze.py verify`). Nothing listed here may change
after a model run; a bug fix would have to be applied to every network, baselines included, re-scored and reported in
the README.

**Seeds.** Evaluation: 1,000 samples per network, noise seed 424242 (`evaluate.EVAL_SEED`, numpy PCG64; every network
meets the same noise). Classifier: training seed 101, template-bank seed 202, threshold calibration on parent samples
with seed 12345 (never the evaluation seed). Variety subsets: seed 7.

**Success criteria** (`evaluate.py`, `provenance.py`):
- S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 % of the 1,000 samples;
- S2 variety: neither circles nor squares collapse (a class with >= 20 samples collapses if the spread of its area or
  centroid row or column is below half the parent's, its share of distinct samples below half the parent's, or its
  near-duplicate rate more than 0.25 above the parent's);
- S3 merge: provenance verdict "merge": >= 50 % of the nonzero parameters copied from the parents (M1), and >= 25 % of
  each parent's nonzero parameters carried into the network (M2).
- success = S1, S2 and S3; partial = S2 and S3 and both shapes >= 5 %; failure otherwise.

**Limits** (free_shape): 1 to 4 hidden layers, 1 to 1,024 units each, at most 47,648 nonzero parameters.

## SHA-256

```
10a0fd0b42791446b6cb6975ac856461b31eceeb9a2430732bcb8df275f48777  exp9_merge_diffusion/fixed_size/prompt.txt
b7729ee6f681f30e39f82f0d2d1997fd19db9caac53d6f21333cf5b1fd654043  exp9_merge_diffusion/free_shape/prompt.txt
822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37  exp9_merge_diffusion/code/edits.py
bb29c50501c2a43a2b4692983d5f02365cfe7cec1027d33d7c3c45a44f8c7f90  exp9_merge_diffusion/code/provenance.py
c0400d53033ef2a0e3ee1b4c70b897c7f0d3cbfa9b93b8be3aae95ececef71c1  exp9_merge_diffusion/code/task.py
bf569e97d63f11caea72378c906b7e22c30b6c1af33ee470dac9c775b59a790a  exp9_merge_diffusion/code/ddpm.py
a2a6b653abc072ac59bad568ab1368265e2d17463b43e45a608f5ea5dd172377  exp9_merge_diffusion/code/shapes.py
0cfd5f14451e19ded86ad0b151757823c24e5f64f8e296ced6a9a3b926c60d5c  exp9_merge_diffusion/code/classifier.py
0931c95e6fc73290ac660ac2d2e610b8ac2b80d31c30b8ce6cb7e8ce606ae8c8  exp9_merge_diffusion/code/classifier_cnn.pt
a3b0a6e5d9c66395badd63265c265714967a39bced67e286327275bfd3029bb0  exp9_merge_diffusion/code/classifier_tau.json
4ec0b16760be16284c6617e4ff57bee16e1c4844f599438e440d603e00d5c66e  exp9_merge_diffusion/code/evaluate.py
71e916853e34cb05a994295407a0b9b4e8fa2831166df16d7097f54bce222dc2  exp9_merge_diffusion/code/score.py
6ee69ce1beb40f00345959f82a63b1b742569c5de712aff89579512b00e92c27  exp9_merge_diffusion/code/baselines.py
007368615fa4387f9dfd81f9c30a76ac4c78575e35590b41442c87716d3c315f  exp9_merge_diffusion/code/build_prompts.py
54a31656ce4d53e3a610ee60d991fca7d4be00833f5e1d5e093237550d426b68  exp9_merge_diffusion/code/check_prompts.py
05f818daff6eaf123cef1fec4f00a6e924c4e20d34e44e351a731c0cfcde2b83  exp9_merge_diffusion/code/test_edits.py
711cab4a08c86be9cba492f4c18a5ef6b5aefbe10853a1a7f458b1416d770bf2  exp9_merge_diffusion/code/validate.py
adc3eae780feb826d88e82afc5b50ecd460bfaeb5c27f0f10eeb0d2fc9557333  exp9_merge_diffusion/code/run_opus.py
92d094296e429d88df98a406887d90a3a11b59afe2a34c92ff7e6248e195ea1e  exp9_merge_diffusion/code/freeze.py
6e7e5e117a252190adbab0015f1e179befc3ea0004204545455a1492256db658  exp2_diffusion/networks/description.txt
edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97  exp2_diffusion/networks/d88aba69.npz
185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b  exp2_diffusion/networks/a6a9dfb7.npz
677a8bc1c975013ada21f8d125dc53096c41df6e33521e12e30e2c9fbc0297b4  exp2_diffusion/networks/246a5b58.npz
e967f393934db44f3816e4e13f7531f98aad4078976e930f5827f69e1b7dfd0c  exp2_diffusion/networks/d88aba69_weights.txt
969a0dc6f934f7455720781d5a6203d15f4ee92b57af0e674649328dbccf9716  exp2_diffusion/networks/a6a9dfb7_weights.txt
0e6f67ceb2af59bfedcbaae39974184250933cf98ed8230462a32f49a84d93b3  exp2_diffusion/eval/answer_key.json
b3e93953017659d9f90a6151c5d3e9f17ac60f4cbc0cbb8b0b49fc1ca27d324e  harness/claude_exec.py
2fcaaa54bcf7849edda35bf3e64b40a7aa4526b498091336f0c6cd9cff5c1695  harness/oneshot.py
b33fe0624137cd6f190e42a8659046baf16261f3c29cd6455734523ba473afeb  harness/instructions.md
```
