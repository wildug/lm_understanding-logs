# Experiment 16: plan, fixed before the retraining runs

Written 2026-12-11, after Experiment 15 and its review, at the user's request: focus on the GPT-2 pair, add the
TinyImageNet ViT pair of Theus et al.'s repository and a pair of language models from two corpora, drop the
diffusion pair, and compare cleanly how much training data a merged network needs to be as good as its parents.

## Question

Two trained networks are merged into one at the midpoint of a path. How much training data does that network need
until its test loss is comparable to the parents'? Compared: plain weight averaging, Theus et al.'s weight matching
and learned matching, Theta-3B's latent midpoint, and training from scratch.

## Settings

| Setting | Parent A (lam = 1) | Parent B (lam = 0) | Data |
|---|---|---|---|
| `shk` | GPT-2, TinyShakespeare, seed 0 | GPT-2, TinyShakespeare, seed 1 | TinyShakespeare (Experiment 15's pair) |
| `vit` | ViT, TinyImageNet, seed 0 (their model A) | ViT, TinyImageNet, seed 42 (their model B) | TinyImageNet; `valid` is the test set |
| `cross` | GPT-2, TinyShakespeare, seed 0 | GPT-2, BookCorpus subset, seed 1 | both corpora |
| `cross_same_seed` | GPT-2, TinyShakespeare, seed 0 | GPT-2, BookCorpus subset, seed 0 | both corpora; static paths only |

All four GPT-2s have the same architecture (6 layers, 4 heads, width 256). For `cross` the merged network should be
good at both corpora at once.

## Starts

`scratch`; the same initialization in the re-parametrized (canonical) form of their merger (`scratch_reparam`,
`scratch_canonical`), in which the two matched midpoints live; the parents; and the lam = 0.5 network of `vanilla`,
`weight_matching`, `learned_matching`, `theta_r0`, `theta_r100` (Theta-3B, 0 and 100 refinement steps, linear
interpolation of the latents: Experiment 15's `lat_lerp`).

## The measure

- **Unit:** training examples consumed by gradient steps (sequences of 256 tokens, or images) = steps x batch.
- **Comparable to the parents (primary):** test loss at or below 1.01 x the parents' level. `shk`, `vit`: the mean of
  the two parents' test losses. `cross`: on each corpus the test loss of the parent trained on it, both at the same
  evaluation. Also reported with margins 0 % and 2 %.
- **Schedules:** every start is trained with two schedules, `recipe` (warm-up, cosine, peak 3e-4) and `finetune`
  (constant 1e-4), with the parents' optimizer settings. Seeds: 3 for the language models, 2 for the ViTs.
- **Data needed by a start:** over the two schedules, the smaller median (over seeds) of the examples consumed up to
  the first evaluation that meets the criterion; "not reached" if that median does not exist within the budget
  (`shk` 800 steps, `cross` 2,400 steps, `vit` 20 epochs = 15,620 steps).
- **Learned matching** is charged for its own training: the examples its alignment training consumes until its
  lam = 0.5 network first meets the criterion (3 seeds of the alignment training), plus the retraining of its final
  midpoint if that still misses the criterion.
- **ViT, secondary:** the same with top-1 accuracy (at least 0.99 x the parents' mean accuracy), as far as the runs
  go, and the accuracy at the moment the loss criterion is met. The parents are overfit (99.9 % accuracy on their
  training images) and were selected on accuracy, so their test loss is not a demanding level.
- **Early end of a run:** 200 steps (language models) or 2 epochs (ViT) after the no-margin level is met.
- Also reported: the loss along every path (11 points) and its barrier, as in Experiment 15.

For `shk` the starts other than `scratch_reparam` are Experiment 15's retraining records (same two schedules, 800
steps, 3 seeds), re-read with this criterion; Experiment 15's count of learned matching's alignment steps is reused.

## What had been seen when this was written

- Everything of Experiment 15, so for `shk` the criterion is applied to curves I knew. The 1 % margin was chosen
  knowing that training from scratch and two Theta midpoints of that pair end within 0.01 nats of the exact level.
- `cross_same_seed`: both static paths. `cross`: the vanilla and weight-matching paths and the first 150 steps of
  an alignment training (midpoint 7.15 / 6.53 falling to 5.90 / 5.79).
- `vit`: the parents; the vanilla and weight-matching paths (midpoints 5.716 and 3.548, as stored in their
  repository); the first 100 steps of an alignment training (midpoint loss 2.71); a 300-step test of the
  weight-matching midpoint at constant 1e-4 (2.69 after 100 steps); the first 21 epochs of a 150-epoch run from
  scratch with the parents' schedule (test loss below the parents' from epoch 15, at 38 % accuracy).
- Theta: only the round-trip error of ViT A's latents (0.095 unrefined). No Theta path of `vit` or `cross`, no
  retraining run of `cross`, no `scratch_reparam`, no other ViT retraining.

## Not fixed in advance

The tables, the figures and any analysis written after the runs.

## Hashes (SHA-256), written 2026-12-11 23:22:50

| File | SHA-256 |
|---|---|
| `exp16_merge_data_needed/code/cfg.py` | `754bcc7548cea73843123493a3a3e806b80aebf517be6c7fc0f59ee7aea0fe05` |
| `exp16_merge_data_needed/code/data.py` | `99cd310e13afcb15e50dadbbdbf5213416938f76863ca41ca84793f096ff6032` |
| `exp16_merge_data_needed/code/lm.py` | `242fc8144abfa88f6924ed34da51718e9ac720ffc7631cb5ca87d944789c3ec8` |
| `exp16_merge_data_needed/code/lm_paths.py` | `1da5ec0ce6651f97602eb622861ff0658cbf77ac3014427576ec39ff7fc2469e` |
| `exp16_merge_data_needed/code/lm_retrain.py` | `ddf5d6ba5474b9591ce512b660799027d3fea79ef58c35fb6ec4826204abce8e` |
| `exp16_merge_data_needed/code/theta_latents.py` | `fc3eb8b0fd53f68035c54d8bc739e63c44116b25818628c1c11bfdf475be904c` |
| `exp16_merge_data_needed/code/theta_paths.py` | `c886ff3c9c319e046e3800f9524e56ce527f819454e6452f210ef99183015dba` |
| `exp16_merge_data_needed/code/vit.py` | `c11917cc7cd8cf204175338cdb2ff3f3e7ab54e87b0e3b929df4b92b3ea9b834` |
| `exp16_merge_data_needed/code/vit_train.py` | `7871c173656d830c6b7e9bfe3079cf5d484b40cb007131ee0134987bba3c12c9` |
| `exp16_merge_data_needed/code/vit_scratch.py` | `fbb212eddc8f3b35f582aad183c333285110fa90a47d24505c159d3ac1663834` |
| `exp16_merge_data_needed/code/vit_paths.py` | `e1a39bd65b8a3706363c8619522a84ff334f5a575d62a56d3c696aa8fa139e3e` |
| `exp16_merge_data_needed/code/vit_retrain.py` | `b0e2c73502036374ecbfe2934d0bd64d8a01459398a119936fe71f34eba612fd` |
| `exp16_merge_data_needed/code/freeze.py` | `cf0ca47da78f66da8ef4b1b16fdb769f88df615b27c3ba175dceb39590330b85` |
| `exp16_merge_data_needed/lape/gpt2_vectors.npz` | `5e827a91b69e8da2bd42756f3ca8355b118046e9ee26191cb1e49021f41918df` |
| `exp15_theta_loss_barrier/code/theta_big.py` | `81f8a337279db153bc9012349038c68e967454ef820272f58e1d90591c6b6d65` |
| `exp15_theta_loss_barrier/code/gpt2_weight_paths.py` | `44d1e5f0608847f322a92038fcdadf33854b5177eb9272725a1015cc8d68c9be` |
| `exp15_theta_loss_barrier/code/gpt2_common.py` | `a2484bb20627f2a0ee2b98284225812489e8928c9c31ef65603b94734c6bf06e` |
| `exp15_theta_loss_barrier/code/gpt2_data.py` | `c17c48c4d1d43a71e6ad1c0cc4970143b223e8220711e7543d99ccba33294e5e` |
| `exp15_theta_loss_barrier/code/gpt2_retrain.py` | `8ef476b8cb5e5dcb048244965e43dcbbfc512b3b5c7604d9759470f742f25fd5` |
| `exp15_theta_loss_barrier/code/gpt2_learned_steps.py` | `63611d807f99e032640d360f7686dac95e15de4559235be472df79365b586dd7` |
| `exp15_theta_loss_barrier/code/paths.py` | `8cdbcbad4e0ec2e527fad564291563a990dedf9a4107f2f8269a219af6a93c9f` |
| `exp12_theta_merge_diffusion/code/theta_merge.py` | `58d5fbed5ccc70c45e41f39af48d8e5102be415d247777e9b78115d91cfe7d87` |
| `exp12_theta_merge_diffusion/code/lape.py` | `13270bf50665ae23cafab7dfcd31f1696209ce1f40d6207d7fe8dbdc3d74652b` |
| `exp12_theta_merge_diffusion/code/config.py` | `1adab6e6743e9d300e140974fef7a80f7d67d8c3e791a1d8d5cf971c7f04c1f4` |
| `<Generalized-LMC-fork>/merger.py` | `78b5632cd8bcea9691a828c594357afaa4bb1cf124fcd084d464a2c287cf7b3a` |
| `<Generalized-LMC-fork>/utils.py` | `9c32c19803dadbbbb0fbb66792bb2fa7eadd48409be1cf60f51026595043be27` |
| `<Generalized-LMC-fork>/weight_matching.py` | `e03eaa557f4c59e3fc38277b6c138c774e0db57c8d0897078b59bd31f1329348` |
| `<Generalized-LMC-fork>/enums.py` | `90381919bb73ce8dbade451bd14f2a831f9f28be83a925c3ce2ac22f2cca0eb7` |
| `<Generalized-LMC-fork>/train_merger.py` | `1c522cb602eafee136459e9b5f5ab66f9fbf8d17180b564c66aa90e6b72a6d33` |
| `<Generalized-LMC-fork>/splits_tiny_contig/token_freqs.pt` | `32b37b661bfac2dd9d536ded2e9ca0bb16a1db819e250c4193c8c493511a1ecd` |
| `<Generalized-LMC-fork>/splits_bookcorpus/token_freqs.pt` | `5155b0d5600cd56f4ccbe5b425c265d8dd225fca0f7ae1a043c046623b704590` |
| `<Generalized-LMC-fork>/checkpoint-TinyShakespeare/gpt2_tinyshakespeare_seed0_nembd256/model.safetensors` | `a12c1a89e87dd8cc2f10b9b2ac0f7ac564ea3db74653fbabbc6b1428de785297` |
| `<Generalized-LMC-fork>/checkpoint-TinyShakespeare/gpt2_tinyshakespeare_seed1_nembd256/model.safetensors` | `5a745bbf2fbb72e54d74114c412458f734c42b11e01a82417c25aaa2f6434371` |
| `<Generalized-LMC-fork>/checkpoint-BookCorpus/gpt2_bookcorpus_seed0_nembd256/model.safetensors` | `6ce54937677d3e0edc098e96f277bb3695f6319d654a675209563bc5800f0293` |
| `<Generalized-LMC-fork>/checkpoint-BookCorpus/gpt2_bookcorpus_seed1_nembd256/model.safetensors` | `e2f5e6849efd43b855f45102a2240a700d31b592e51a31f409ad6ea3332bbdb7` |
| `<Generalized-LMC-fork>/checkpoint-TinyImageNet/checkpoint_model_A/best/pytorch_model.bin` | `aefe3574a059efbc39b4fdfad4db222ad7415a96992ab4e04c79cf9439ea3e71` |
| `<Generalized-LMC-fork>/checkpoint-TinyImageNet/checkpoint_model_B/best/pytorch_model.bin` | `f06e63b6945d126758337b51eae8f81bc4da3af12611ed33c8ad9714de93a5e3` |
| `<Generalized-LMC-fork, checkout wm-iterations-sweep>/vit_glmc/merger.py` | `427f2b2766523ace2eb3b1e19323c120a7ac7318cc6707796c466e0aec3b2ede` |
| `<Generalized-LMC-fork, checkout wm-iterations-sweep>/vit_glmc/utils.py` | `da7023979c125ac311e65b1a07e9e22f1a164e323529c11726ee752c2c8de85f` |
| `<Generalized-LMC-fork, checkout wm-iterations-sweep>/vit_glmc/weight_matching.py` | `302250de67e39cd09e9ecf1f7cd24cf843a196dd545bb5d19c490648a641499b` |
| `<Generalized-LMC-fork, checkout wm-iterations-sweep>/vit_glmc/enums.py` | `90381919bb73ce8dbade451bd14f2a831f9f28be83a925c3ce2ac22f2cca0eb7` |
| `<Generalized-LMC-fork, checkout wm-iterations-sweep>/vit_glmc/eval_vit_ref.py` | `7647e8ccd97e6aa690b523d26397cb521675d1c24cf99a19c281739aa933d72a` |
| `<cache of Experiment 15>/tinyshakespeare_train.npy` | `fd63ff90e542fa91577c0025fbc3c3999a1ab3c562593db835a4178f431b5b00` |
| `<cache of Experiment 15>/tinyshakespeare_validation.npy` | `7c87fc37c8f9f449ccac879d5e20f846d5cd4339a206cb8aaa58ed1aa424c1d0` |
| `<cache of Experiment 15>/tinyshakespeare_test.npy` | `28f3411b898c4f36afd567d1f512788b49db484cd5959c50f221bec8a5a7f6d0` |
| `<cache>/bookcorpus_train.npy` | `d4e1abd298524f964e747f8946e408082a3c0927d4b2c8a0bd1cfcd35a707141` |
| `<cache>/bookcorpus_validation.npy` | `dd1f44c27dd709002fbcc15095ed4366f7b1a17ffd9fc3aad7c5d9005d329cdf` |
| `<cache>/bookcorpus_test.npy` | `b7ea1b0009999dbedd354caad17cf779c2f74a5de770efc38ef773a4ebc9f960` |
| `<cache>/tin_train_x.npy` | `987d7b298d3cf4e2cc4898929f56903e48f1c69a9164c6f86f609dcb49309d96` |
| `<cache>/tin_train_y.npy` | `fd297be84d7737ab295f758c1e5829a00e5015a983c7f2de51e2baafa6dc6e79` |
| `<cache>/tin_valid_x.npy` | `38c5bed247afbf477ac3d9bea5cc0c6c7a90a53e8a0bee7ab0054106acf86841` |
| `<cache>/tin_valid_y.npy` | `adb79584a9b8f319d7e4cadb25e861e5252b385e1ddcb7e03d961afae7a0532f` |
