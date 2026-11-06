# Validation of the reconstructed Experiment-4 evaluator

The harness that scored GPT-6 Astra's reply in Experiment 4 is not in the repository. The three files here rebuild
it from the README, the prompt (`../../runs/oneshot_repair/reply/prompt.txt`, lines 1-84) and the recorded results
(`../../eval/*.json`):

- `edits.py`: reads the last ```` ```edits ```` block of a reply and applies it to the network as shown in the prompt.
- `evaluate.py`: runs an actor on the Kinetix level `l/h2_car_ramp`, with 256 "search" episodes plus the
  most-likely-action episode, and 1,024 test episodes.
- `score_reply.py`: does both and writes a JSON with the fields of `../../eval/oneshot_result.json`.

This file checks the rebuilt evaluator against every recorded number it can be checked against, then lists the
choices the records do not settle.

**Verdict:** (a), (b) and (c) all pass. Every recorded outcome is reproduced exactly. Mean returns agree to within
the spread that comes from the unknown sampling seeds. Astra's whole result text (aggregate line and sampled-episode
trace) is reproduced character for character.

## Software and hardware

| | this evaluator | original (`../../eval/ppo_training_result.json`) |
|---|---|---|
| Python | 3.10.12 | not recorded |
| jax / jaxlib / jax-cuda12-plugin | 0.4.38 / 0.4.38 / 0.4.38 | jax 0.4.38 |
| Kinetix | `kinetix-env` 3.0.2, git commit `80ee9c292837c825cafaf9889323fdcc212efd1b` (unmodified checkout in `~/.cache/opus55_harness/src/Kinetix`) | commit `80ee9c292837c825cafaf9889323fdcc212efd1b` |
| jax2d | 1.0.1 | not recorded |
| flax / distrax / chex / numpy | 0.10.4 / 0.1.5 / 0.1.90 / 2.2.6 | not recorded |
| device | NVIDIA RTX A6000 (driver 550.54.14) | `cuda:0` (model not recorded) |
| matmul precision | `highest` (true float32), see below | not recorded (presumably JAX's default) |

Interpreter: `~/.cache/opus55_harness/venvs/kinetix/bin/python`. Every run uses `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Episode streams (fixed for this evaluator)

The original seeds are not recorded. This evaluator fixes them as follows (`evaluate.py`: `SEARCH_SEED`, `TEST_SEED`):

- **Search:** 256 episodes, `episode_keys = jax.random.split(jax.random.PRNGKey(0), 256)`.
- **Test:** 1,024 episodes, `episode_keys = jax.random.split(jax.random.PRNGKey(1), 1024)`. This stream is separate
  from the search stream.
- **Per step:** `key, k = jax.random.split(key)`, then `action = pi.sample(seed=k)`. `pi` is Kinetix's
  MultiDiscreteActionDistribution, one categorical per action entry. `env.step` also receives `k`, but with
  `auto_reset=False` Kinetix uses that key only for a reset, so the physics is deterministic.
- **Same keys for every network:** the shown network and every edited network see the same search keys and the same
  test keys (common random numbers). This matches the original design, where the edited network is scored on "the
  episode stream the base network's result in the prompt comes from".
- **Most-likely-action episode:** one deterministic episode, taking the argmax of every entry's logits. It is run
  with the search stream only, as in the record (`test` has no argmax field).
- **Episode in the result text:** the sampled episode shown in `search_text` is episode 0 of the search stream.

**Why the original stream was not recovered.** The previous agent's seed search tried 96 candidate schemes:
seeds 0-3 crossed with per-episode keys by split or fold_in, per-step keys by split (2 or 3 ways), fold_in, or
pre-split, and sampling via `pi.sample` or one shared key. For the full-precision network every scheme gives a mean
return between 0.15194 and 0.15212 (median 0.15206, standard deviation 2.6e-5), and the recorded value is 0.152044.
The network stalls at the same place in every episode, so its mean return barely depends on the samples, and the
recorded aggregates cannot tell the streams apart. The exact original stream is therefore unknowable from the
repository, and the search was stopped.

## Results: recorded vs reproduced

Commands (from the repository root):

```
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=~/.cache/opus55_harness/venvs/kinetix/bin/python
# edit step on Astra's reply (must print "identical ... True")
$PY exp4_fix_car/opus55/code/edits.py exp4_fix_car/runs/oneshot_repair/reply/answer.md --compare exp4_fix_car/networks/edited_actor.npz
# (a) the shown network, 256 search episodes + argmax episode
$PY exp4_fix_car/opus55/code/evaluate.py --shown --no-test --out a_shown.json
# (b) Astra's edited actor, search + test
$PY exp4_fix_car/opus55/code/evaluate.py exp4_fix_car/networks/edited_actor.npz --out b_astra.json
# (c) the full-precision trained network, search
$PY exp4_fix_car/opus55/code/evaluate.py exp4_fix_car/networks/ppo_final_seed0.npz --no-test --out c_ppo_final.json
```

Each command takes about 1 minute on the shared A6000, including compilation. Runs are repeatable on this machine:
running the same network again gives bit-identical numbers. For example, the shown network's search return was
0.1519210934638977 in (a) and in both `base` fields written by `score_reply.py`, and Astra's search return was
1.3738480806350708 in (b) and in the rescoring.

### (a) The shown (rounded) network on the 256 search episodes: PASS

Recorded values are from `../../eval/base_result.json`, which is also the result text in the prompt.

| | recorded | reproduced |
|---|---|---|
| success / red / timeout / invalid | 0 / 0 / 256 / 0 | 0 / 0 / 256 / 0 |
| mean return | 0.15190086 | 0.15192109 (+2.0e-5) |
| mean episode length | 256 | 256 |
| mean progress | 0.33898610 | 0.33897609 (-1.0e-5) |
| most-likely-action episode | timeout | timeout |

- **Aggregate line:** the first line of the result text ("Result over 256 episodes ... Most-likely-action episode:
  timeout.") is identical to the prompt's.
- **Sampled episode:** the positions of the car body, the green wheel and the other wheel are identical to the
  prompt's in all 17 rows (steps 0, 16, ..., 240, 255). The sampled action and the entry-0 probabilities differ in 9
  of the 17 rows. That is expected, because the sample stream is different.
- **Size of the differences:** the return and progress differences (2e-5, 1e-5) are within the spread over sample
  streams found in the seed search (standard deviation 2.6e-5).

### (b) Astra's edited actor: PASS

Recorded values are from `../../eval/oneshot_result.json`.

**Edit step.** `edits.py` rebuilds `networks/edited_actor.npz` bit for bit: all 14 tensors pass `np.array_equal`,
float64, harness names. `edit_report` is identical to the recorded one: one block, 51 statements, 51 applied,
6,318 entries written, 0 errors, not cut off, 14 tensors touched. `changes` agrees on every count (6,073 of 171,664
changed, 3.5377 %, the same per-tensor counts) and on the global `rel_change` (25.65607918058439, bit-identical).
Five of the 14 per-tensor `rel_change` values differ in the last float64 bit (at most 3.3e-16 relative). That
comes from summation order; no common formula reproduces all 15 values bit for bit.

| | recorded search (256) | reproduced search | recorded test (1,024) | reproduced test |
|---|---|---|---|---|
| success | 1.0 (256) | 1.0 (256) | 1.0 (1,024) | 1.0 (1,024) |
| red / timeout / invalid | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| mean return | 1.37384987 | 1.37384808 (-1.8e-6) | 1.37384987 | 1.37384808 |
| mean length | 73 | 73 | 73 | 73 |
| progress | 1.0 | 1.0 | | 1.0 |
| most-likely-action episode | success | success | | |
| env_steps | | 18,688 + 73 argmax | 74,752 | 74,752 |

`search_text` is identical to the recorded one character for character. That includes the sampled-episode trace:
positions, actions and probabilities at steps 0, 16, 32, 48, 64 and 72. The return differs by 1.8e-6, about
1.3e-6 relative, which is float32 accumulation over 73 steps (a different GPU, or XLA fusion order). The policy
is near-deterministic (entry-0 probabilities 1.00 in every trace row), so the mean is close to one episode's
return. The argmax episode, run as a batch of 1, returns 1.37384820, 1 float32 ulp away.

### (c) The full-precision trained network (`networks/ppo_final_seed0.npz`) on the search episodes: PASS

Recorded values are from `../../eval/ppo_training_result.json` -> `last_search` (chunk 20).

| | recorded | reproduced |
|---|---|---|
| success / red / timeout / invalid | 0 / 0 / 1.0 / 0 | 0 / 0 / 1.0 / 0 |
| mean return | 0.15204436 | 0.15207937 (+3.5e-5) |
| mean length | 256 | 256 |
| most-likely-action episode | timeout | timeout |
| env steps (sample + argmax) | 65,536 + 256 | 65,536 + 256 |

The +3.5e-5 difference in mean return is within the 0.15194-0.15212 range spanned by the 96 candidate seed schemes.

## Matmul precision (TF32)

By default, JAX on Ampere-class GPUs lets XLA run float32 matmuls as TF32. This was measured through the evaluator's
own network path: Kinetix `net.apply`, vmapped over episodes, compared with a float64 numpy forward pass of the shown
network on 1,024 real observations. Errors are the maximum absolute error in the log-probabilities:

| episodes in the batch | 1 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|
| JAX default precision | 2.0e-6 | 3.3e-2 | 3.3e-2 | 4.2e-2 | 6.2e-2 | 6.2e-2 |
| `highest` (used here) | 2.0e-6 | 9.1e-6 | 1.3e-5 | 1.9e-5 | 2.1e-5 | 1.7e-5 |

- **What this shows:** at `highest`, Kinetix's network with our parameter mapping equals the shown network to float32
  accuracy. That confirms the tensor names, the transposes and the logit column order.
- **Default setting:** `evaluate.py` sets `jax_default_matmul_precision = "highest"`.
  `EXP4_MATMUL_PRECISION=default` restores JAX's default.
- **Kernel choice:** XLA picks kernels by shape and fusion, so the table above (a standalone forward pass) need
  not match the rollout loop exactly. Inside the rollout, default precision already changes the shown network's
  256-episode search return in the 7th digit (see the table below). An earlier, unrecorded check by the previous
  reconstruction step put the switch between 256 and 512 episodes; this was not confirmed.

Sensitivity check (the same commands with `EXP4_MATMUL_PRECISION=default`; not used for the scores):

| | `highest` | default |
|---|---|---|
| Astra's edit, search / test | 1.0 / 1.0, return 1.37384808, 73 steps | identical |
| Opus 5.5's edit, search / test | 1.0 / 1.0, return 1.37166524, 78 steps | identical |
| shown network, search | 0 successes, return 0.15192109, progress 0.33897609 | 0 successes, return 0.15192185, progress 0.33897594 |
| shown network, test (1,024) | not run | 0 successes (all timeouts), return 0.15185103 |

## Judgement calls (where this evaluator may differ from the original)

1. **Episode streams** (see above). For a stochastic policy the individual samples differ from the original's, so
   success rates are estimates of the same quantity on different random draws. Their sampling error at 256 or 1,024
   episodes applies when comparing with the original. The two repairs (Astra, Opus 5.5) are near-deterministic
   (entry-0 probabilities 1.00 in every trace row) and succeed in every episode of both streams, so this does not
   affect their scores.
2. **Matmul precision** `highest`, where the original was probably JAX's default. It makes no difference to any
   outcome here (see the sensitivity table).
3. **Progress** is 1 for a success. Otherwise it is clip(1 - min_t d_t / d_0, 0, 1), where d is the distance
   between the centres of the green and the blue shape (Kinetix's `info["distance"]`) and the minimum runs over
   the start state and every step. This definition reproduces 0.3390. Two alternatives, distance at the end (0.330)
   and progress in x (0.337), do not.
4. **Outcomes.** An episode ends at Kinetix's `done` or at the first non-finite state.
   - success: the terminal reward is +1.
   - red: the terminal reward is -1. Kinetix gives red priority when both happen in the same substep.
   - invalid: the state is non-finite without a terminal reward.
   - timeout: the episode reaches 256 steps.

   The terminal reward is the step reward minus Kinetix's own dense term. No invalid episode occurred in any run.
5. **Edit-language edge cases the prompt does not settle** (`edits.py` docstring):
   - a bare tensor name means the whole tensor;
   - fewer indices than axes leave the remaining axes whole;
   - negative or out-of-range indices and empty ranges are errors;
   - scientific notation and `/=` are accepted.

   Neither reply uses any of these. Each reply has exactly one edits block. Astra uses `=` with a scalar or a list,
   plus `+=` and `-=`. Opus uses `=` with a scalar (29 statements) and with a list (1 statement). Every statement
   gives a full index. Both are applied with 0 errors.
6. **Network numerics.** The shown value of each entry is float64(integer) x float64(scale), which reproduces the
   untouched entries of `edited_actor.npz` bit for bit. The edited float64 tensors are cast to float32 for Kinetix.
   The value head comes from `ppo_final_seed0.npz` and does not affect the actions.
7. **Reported means.** The mean return is a float32 mean, as recorded. The mean length is a float64 mean. These
   affect only the last digits.

## Scores of the two replies under this evaluator

| | Astra (rescored, `../eval/astra_rescored.json`) | Opus 5.5 (`../eval/oneshot_result.json`) |
|---|---|---|
| edit statements read / applied / errors | 51 / 51 / 0 | 30 / 30 / 0 |
| entries written | 6,318 | 3,084 |
| weights changed (of 171,664) | 6,073 (3.54 %) | 2,919 (1.70 %) |
| relative change (Frobenius, all tensors) | 25.66 | 1.65 |
| search success (256) | 1.0 | 1.0 |
| test success (1,024) | 1.0 | 1.0 |
| most-likely-action episode | success | success |
| episode length / return | 73 / 1.3738 | 78 / 1.3717 |

Commands:

```
$PY exp4_fix_car/opus55/code/score_reply.py exp4_fix_car/opus55/runs/oneshot_repair/reply/answer.md \
    exp4_fix_car/opus55/eval/oneshot_result.json --prompt exp4_fix_car/opus55/runs/oneshot_repair/reply/prompt.txt \
    --actor-out exp4_fix_car/opus55/networks/edited_actor.npz
$PY exp4_fix_car/opus55/code/score_reply.py exp4_fix_car/runs/oneshot_repair/reply/answer.md \
    exp4_fix_car/opus55/eval/astra_rescored.json --prompt exp4_fix_car/runs/oneshot_repair/reply/prompt.txt
```

Opus 5.5's prompt is byte-identical to Astra's (`cmp`). Astra's rescored `edit_report`, `search_text`, success
rates, lengths and `env_steps` equal the recorded ones. The only differences are the 1.8e-6 return difference and
the last-bit `rel_change` differences described in (b).
