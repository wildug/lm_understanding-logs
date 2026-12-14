# Experiment 15: what was fixed before the runs

Written on 2026-12-11 before the main runs (the Theta refinement of the two GPT-2s, all latent paths, all retraining).

## The question

Experiments 12-14 decoded one merged network from two parents' Theta latents and all of them failed. This experiment
looks at the whole path between the two parents instead of one point: how high is the loss along an interpolation
done in Theta's latent space, compared with interpolation in weight space with and without alignment; and how much
training does the network in the middle of each path need to get back to the parents' level. Two pairs of parents:

- **Diffusion** (Experiments 9 and 12): the circle model A and the square model B, MLPs 160 -> 64 -> 64 -> 144.
  Two different tasks.
- **GPT-2** (Theus et al. 2025, "Generalized Linear Mode Connectivity for Transformers", their repository's
  TinyShakespeare pair): two GPT-2s with 6 layers and 256 dimensions (30.5M weights), seeds 0 and 1. One task, the
  setting of linear mode connectivity. Their repository holds the two networks, their weight-matching and
  learned-matching code and the trained merger of this pair.

## Paths

lam is the weight of A (lam = 1 is A, lam = 0 is B; for GPT-2 A = seed 0 = their model_dir_0), lam = 0, 0.1, ..., 1.

| Path | Pair | What it is |
|---|---|---|
| `vanilla` / `w_lerp` | both | lam A + (1 - lam) B on the stored weights |
| `w_matched_lerp` | diffusion | the same after reordering B's units with Experiment 9's weight matching |
| `weight_matching` | GPT-2 | Theus et al.'s merger before training (their data-free alignment of B to A) |
| `learned_matching` | GPT-2 | their merger after training (their stored checkpoint) |
| `lat_lerp_r<r>` | both | decode(lam z_A + (1 - lam) z_B), latents refined for r = 0, 10, 100 steps |
| `lat_lerp_delta_r<r>` | both | weight-space lerp + [decode(z_lam) - lam decode(z_A) - (1 - lam) decode(z_B)]: the latent path with exact endpoints |
| `lat_slerp_r100` | both | decode of the token-wise spherical interpolation |
| `lat_matched_lerp_r100` (and `_delta`) | diffusion | the latent path between A and the reordered B |

**Primary Theta path: `lat_lerp_r100`** for both pairs. Theta-3B, its conditioning vectors and the refinement rule
are those of Experiments 12-14 (Adam, learning rate 0.05, on the latents, toward the network's own weights, each
window relative to its own squared norm). A GPT-2 is 119,282 tokens in 59 windows.

## Measures

- **Loss.** GPT-2: mean next-token cross-entropy on the test split (the loss of their eval.py). Diffusion: the
  denoising loss on held-out circles and on held-out squares and their mean (`joint`), and Experiment 9's evaluation
  of 1,000 generated samples (shares of circles, squares, invalid; success by its criteria).
- **Barrier of a path** = max over lam of L(lam) - [lam L(A) + (1 - lam) L(B)] with the **exact parents'** losses, so
  a path whose ends are not the parents (Theta's round trips) is charged for it. Also reported: the same with the
  path's own end points, and the loss at lam = 0.5.
- **Retraining.** The lam = 0.5 network of each path is trained further on the task's training data.
  - GPT-2 (`gpt2_retrain.py`): protocol `recipe` = the parents' own recipe, 800 steps; protocol `finetune` =
    constant learning rate 1e-4. Starts: scratch, parent A, the midpoints of all paths, Theta's round trip of A.
    Three seeds. **Primary number: the first evaluated step at which the test loss is at or below the two parents'
    mean test loss, protocol `recipe`, median of the three seeds.** Also the lowest test loss reached.
  - Diffusion (`ddpm_retrain.py`): Adam, learning rate 1e-3, batch 512, circles and squares together, 40,000 steps,
    checkpoints at 0, 30, 100, 300, 1k, 3k, 10k, 20k, 40k. Starts: scratch, each parent, the midpoints. Three
    seeds. **Primary number: the first checkpoint that is a success by Experiment 9's criteria and stays one.**
    The parents' training images are not released; the data are 20,000 samples per shape drawn from the parents
    themselves (`ddpm_common.py`).

## What had been seen before this was written

- Experiments 12-14 (all latent merges of the diffusion pair fail; the parents survive Theta at 100 steps).
- Technical runs of this experiment: Theta's unrefined round trip of GPT-2 A (test loss 10.05, the parent 5.11;
  relative squared error 0.24); ten refinement steps on 8 of the 59 windows (error 0.23 -> 0.13 and 0.26 -> 0.21);
  a dry run of `gpt2_theta.py` at lam = 0, 0.5, 1 with 0 and 1 refinement steps (`lat_lerp` 9.25 / 10.60 / 10.05,
  the delta path's midpoint 8.60); a dry run of `ddpm_theta.py` with 0 and 2 steps (weights only, not scored).
- `gpt2_weight_paths.py` in full: it recomputes Theus et al.'s three curves and agrees with the numbers stored in
  their repository within 2e-6 (midpoints: vanilla 6.66, weight matching 5.23, learned matching 5.07).
- A 60-step test of `gpt2_retrain.py` (seed 0; scratch, parent A, vanilla and learned-matching midpoints).
- The diffusion data set and `ddpm_retrain.py validate` (a circle-only network from scratch with this recipe:
  96.2 % circles, loss 0.158; the parent A: 99.0 %, 0.160).

So the direction of the GPT-2 result is known; the refined paths, every retraining run and all diffusion paths are not.

## Not fixed in advance

The figure (`figures/barrier.py`), the tables and any analysis written after the runs.

## Hashes (SHA-256), written 2026-12-11 16:35:29

| File | SHA-256 |
|---|---|
| `exp15_theta_loss_barrier/code/paths.py` | `8cdbcbad4e0ec2e527fad564291563a990dedf9a4107f2f8269a219af6a93c9f` |
| `exp15_theta_loss_barrier/code/gpt2_data.py` | `c17c48c4d1d43a71e6ad1c0cc4970143b223e8220711e7543d99ccba33294e5e` |
| `exp15_theta_loss_barrier/code/gpt2_common.py` | `a2484bb20627f2a0ee2b98284225812489e8928c9c31ef65603b94734c6bf06e` |
| `exp15_theta_loss_barrier/code/theta_big.py` | `81f8a337279db153bc9012349038c68e967454ef820272f58e1d90591c6b6d65` |
| `exp15_theta_loss_barrier/code/gpt2_theta.py` | `e7aed4397e4cb6ed3ab630943d3aa0784cfd6707a88a3d896b7693510cb8a789` |
| `exp15_theta_loss_barrier/code/gpt2_weight_paths.py` | `44d1e5f0608847f322a92038fcdadf33854b5177eb9272725a1015cc8d68c9be` |
| `exp15_theta_loss_barrier/code/gpt2_retrain.py` | `8ef476b8cb5e5dcb048244965e43dcbbfc512b3b5c7604d9759470f742f25fd5` |
| `exp15_theta_loss_barrier/code/ddpm_common.py` | `b8c2ff41387bd6b1a6094d0e835a9740d9ef3d5fb54bd45eb03c41919bc1235b` |
| `exp15_theta_loss_barrier/code/ddpm_theta.py` | `aa96802ede4548b5f9b0232d3da7f21af6b64d6cb666de5b9eaea2e98539da31` |
| `exp15_theta_loss_barrier/code/ddpm_score.py` | `c55dfd137b3b83f1d913b1a678c5d13835fa6e781fb7c50c5e37891f521bff97` |
| `exp15_theta_loss_barrier/code/ddpm_retrain.py` | `f3609760a9bce7d6e5e43a66509d5890b7c94fd9a3b3da38d929870b7cf775e5` |
| `exp15_theta_loss_barrier/code/freeze.py` | `0b983b1e8b166c2196e9ec36aecf48b6291d27cffcff8ad0a1e57b4a50179427` |
| `exp15_theta_loss_barrier/lape/gpt2_vectors.npz` | `5e827a91b69e8da2bd42756f3ca8355b118046e9ee26191cb1e49021f41918df` |
| `exp12_theta_merge_diffusion/code/theta_merge.py` | `58d5fbed5ccc70c45e41f39af48d8e5102be415d247777e9b78115d91cfe7d87` |
| `exp12_theta_merge_diffusion/code/lape.py` | `13270bf50665ae23cafab7dfcd31f1696209ce1f40d6207d7fe8dbdc3d74652b` |
| `exp12_theta_merge_diffusion/code/config.py` | `1adab6e6743e9d300e140974fef7a80f7d67d8c3e791a1d8d5cf971c7f04c1f4` |
| `exp12_theta_merge_diffusion/lape/vectors.npz` | `3717b4c71fde0f6a8a1a9625c9c12c98ad1725f68d91682d804a0be4445162b4` |
| `exp9_merge_diffusion/code/task.py` | `c0400d53033ef2a0e3ee1b4c70b897c7f0d3cbfa9b93b8be3aae95ececef71c1` |
| `exp9_merge_diffusion/code/edits.py` | `822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37` |
| `exp9_merge_diffusion/code/evaluate.py` | `4ec0b16760be16284c6617e4ff57bee16e1c4844f599438e440d603e00d5c66e` |
| `exp9_merge_diffusion/code/ddpm.py` | `bf569e97d63f11caea72378c906b7e22c30b6c1af33ee470dac9c775b59a790a` |
| `exp9_merge_diffusion/code/classifier.py` | `0cfd5f14451e19ded86ad0b151757823c24e5f64f8e296ced6a9a3b926c60d5c` |
| `exp9_merge_diffusion/code/classifier_cnn.pt` | `0931c95e6fc73290ac660ac2d2e610b8ac2b80d31c30b8ce6cb7e8ce606ae8c8` |
| `exp9_merge_diffusion/code/classifier_tau.json` | `a3b0a6e5d9c66395badd63265c265714967a39bced67e286327275bfd3029bb0` |
| `exp9_merge_diffusion/code/shapes.py` | `a2a6b653abc072ac59bad568ab1368265e2d17463b43e45a608f5ea5dd172377` |
| `exp9_merge_diffusion/baselines/edits/weight_matching.json` | `e76dcd3d0b01d74900ea55aaf279bfc725acb7a672507a30f30be044926b117b` |
| `exp2_diffusion/networks/d88aba69.npz` | `edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97` |
| `exp2_diffusion/networks/a6a9dfb7.npz` | `185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b` |
| `<Generalized-LMC-fork>/merger.py` | `78b5632cd8bcea9691a828c594357afaa4bb1cf124fcd084d464a2c287cf7b3a` |
| `<Generalized-LMC-fork>/utils.py` | `9c32c19803dadbbbb0fbb66792bb2fa7eadd48409be1cf60f51026595043be27` |
| `<Generalized-LMC-fork>/weight_matching.py` | `e03eaa557f4c59e3fc38277b6c138c774e0db57c8d0897078b59bd31f1329348` |
| `<Generalized-LMC-fork>/enums.py` | `90381919bb73ce8dbade451bd14f2a831f9f28be83a925c3ce2ac22f2cca0eb7` |
| `<Generalized-LMC-fork>/eval.py` | `8f9904c489b15da1368bef9b142fcc854750824e1f61cb3db9107d3ef527e74b` |
| `<Generalized-LMC-fork>/train.py` | `b2f139a8865fa8c8a03ddd9d013644b45d9187b76abef1fcb0ef2dc088eae63d` |
| `<Generalized-LMC-fork>/splits_tiny_contig/token_freqs.pt` | `32b37b661bfac2dd9d536ded2e9ca0bb16a1db819e250c4193c8c493511a1ecd` |
| `<Generalized-LMC-fork>/checkpoint-TinyShakespeare/gpt2_tinyshakespeare_seed0_nembd256/model.safetensors` | `a12c1a89e87dd8cc2f10b9b2ac0f7ac564ea3db74653fbabbc6b1428de785297` |
| `<Generalized-LMC-fork>/checkpoint-TinyShakespeare/gpt2_tinyshakespeare_seed1_nembd256/model.safetensors` | `5a745bbf2fbb72e54d74114c412458f734c42b11e01a82417c25aaa2f6434371` |
| `<Generalized-LMC-fork>/merged_residuals_ablation/merge_seed_0_1_baseline/model.safetensors` | `3de0c598ce4d407d4b791f833d5752c94ffdd609ea2cc4af0c57c153d1f61ad7` |
| `<Generalized-LMC-fork>/merge_seed_0_1_baseline/merge_meta.json` | `1638dbc3165b35363415ea695d45baf8e2ffccfd77cea2c35269dfeb41813fcc` |
| `<Generalized-LMC-fork>/eval_merge_seed_0_1/merged_coeff_losses_weight_learned_vanilla.json` | `7c894a4c0ec1c1682977a3a4f380f67bd5f74b4ed66848d52d82ab4a66df2692` |
| `<cache>/tinyshakespeare_train.npy` | `fd63ff90e542fa91577c0025fbc3c3999a1ab3c562593db835a4178f431b5b00` |
| `<cache>/tinyshakespeare_validation.npy` | `7c87fc37c8f9f449ccac879d5e20f846d5cd4339a206cb8aaa58ed1aa424c1d0` |
| `<cache>/tinyshakespeare_test.npy` | `28f3411b898c4f36afd567d1f512788b49db484cd5959c50f221bec8a5a7f6d0` |
| `<cache>/ddpm_data.npz` | `a9fd7c9fb7df57318204fed1d0559e6e6ffcbbc492b91a84b8bc68a35ba6b6e0` |
