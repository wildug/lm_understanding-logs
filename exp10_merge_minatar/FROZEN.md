# Frozen before the model runs: Experiment 10

Everything below was fixed, and its SHA-256 recorded here, before Claude Opus 5.5 was asked anything; `code/run_opus.py`
refuses to run unless every file still has this hash (`python code/freeze.py verify`). Nothing listed here may change
after a model run; a bug fix would have to be applied to every network, baselines included, re-scored and reported in
the README.

**Seeds.** Evaluation (Experiment 5's evaluator, unchanged): episode i of 1,000 uses environment seed i and action seed
1,000,000 + i, in each game. Input-use state sets: environment seeds 100000-100009 (parent policy) and 200000-200049
(random policy), stored in `code/states_<game>.npz`.

**Success criteria** (`evaluate.py`, `provenance.py`):
- S1 play: Breakout >= 50 % of A's score (502.88) and Asterix >= 50 % of B's score (54.413);
- S2 input use: mean total-variation distance of the action distribution from its mean over the state set >= 0.05 in
  each game;
- S3 merge: provenance verdict "merge": >= 50 % of the nonzero parameters copied from the parents (M1), and >= 25 % of
  each parent's nonzero parameters carried into the network (M2).
- success = S1, S2 and S3; partial = S2 and S3 and both scores >= 10 % of the parent's; failure otherwise.

**Limits** (free_shape): 1 to 4 hidden layers, 1 to 1,024 units each, at most 40,972 nonzero parameters.

## SHA-256

```
44c8dd26805b21553dc06cb223197f528de6988f182b38a92e65d828a93e0956  exp10_merge_minatar/fixed_size/prompt.txt
6088c64a583336f0804d402ef75852354efd8d4228f57c29b00ee19ab0ab9b47  exp10_merge_minatar/free_shape/prompt.txt
822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37  exp10_merge_minatar/code/edits.py
bb29c50501c2a43a2b4692983d5f02365cfe7cec1027d33d7c3c45a44f8c7f90  exp10_merge_minatar/code/provenance.py
b694c15ec3995268e52eec6693543687909e42a1b4f3f0e84a5f203c434e99b6  exp10_merge_minatar/code/task.py
c9e5763abc2b71b4a59f9040abbe8624755660bd511107d3ab798fae8df5e358  exp10_merge_minatar/code/exp5_evaluator.py
cbb281a11733a286761af9f7caf44897b9584783d6a5647113dc747c3c4fc631  exp10_merge_minatar/code/evaluate.py
4c1c18b9509974079bda4eaa52f1a8d2d97a49b32d5152c624646759a484d1fe  exp10_merge_minatar/code/input_use.py
ee67c341bfbe626f0de7c7753fb23700b892b68ed01399a8c42193fc6671147e  exp10_merge_minatar/code/states_breakout.npz
26ffa7d9cf8dd98b2e3f45627ddf10247cc07cd4ea38ee258f8cdebbb8eeecb3  exp10_merge_minatar/code/states_asterix.npz
d666a2fb6117b050ff26ce56f688e39079b28d2131c92318d7bcd715363e0b8c  exp10_merge_minatar/code/score.py
11989d8c02dfaa0a59563f5f565a3552c2c4f679b3d56ffcf4e212457deaabf3  exp10_merge_minatar/code/baselines.py
3e8fec5e7db6283889220f19b688f534557859df9e297d278106316ebec3ea30  exp10_merge_minatar/code/build_prompts.py
2339238fb23cb46c5bb09dbc8b1b7b72f49e92958610f99932c95660e137cd65  exp10_merge_minatar/code/check_prompts.py
05f818daff6eaf123cef1fec4f00a6e924c4e20d34e44e351a731c0cfcde2b83  exp10_merge_minatar/code/test_edits.py
669e126d6bc1cbeb2fe5d56347f5752e83c60d0de1746cfd114f63279666fb2c  exp10_merge_minatar/code/validate.py
adc3eae780feb826d88e82afc5b50ecd460bfaeb5c27f0f10eeb0d2fc9557333  exp10_merge_minatar/code/run_opus.py
92d094296e429d88df98a406887d90a3a11b59afe2a34c92ff7e6248e195ea1e  exp10_merge_minatar/code/freeze.py
c58941c4ca6278ff9aaa8ea206e0fc3d35165d6736e14a67679a37c5ee38a94a  exp5_write_from_scratch/opus55/code/evaluate.py
6dc311fdfdf21858d8d40453f02701e30067ac48b94106c442517d18c04e8c24  exp5_write_from_scratch/opus55/eval/astra_rescored.json
6e8d42658aed3704c7bf6fb67015e9468cc03f1d67cb8a4fd192e6534fcccb4a  exp5_write_from_scratch/networks/breakout/hand.npz
4c537e227824318c650d98e1e52de5a106071699213b7551e0810af71e9cdf1e  exp5_write_from_scratch/networks/asterix/hand.npz
766ee251d59a7893ed86d5eaea99ddb847529ab2092afc69f90f55fb0a22e876  exp5_write_from_scratch/runs/breakout/message.txt
9e8243d5545956e42b8bd130bceba6ed90ecb807768be3ae0f498f765197f5da  exp5_write_from_scratch/runs/asterix/message.txt
b3e93953017659d9f90a6151c5d3e9f17ac60f4cbc0cbb8b0b49fc1ca27d324e  harness/claude_exec.py
2fcaaa54bcf7849edda35bf3e64b40a7aa4526b498091336f0c6cd9cff5c1695  harness/oneshot.py
b33fe0624137cd6f190e42a8659046baf16261f3c29cd6455734523ba473afeb  harness/instructions.md
```
