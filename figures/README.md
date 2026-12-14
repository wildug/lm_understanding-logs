# Figures

Every figure here is drawn from the records stored in this repository. No model is loaded and nothing is recomputed,
so a clone of the repository plus Python with `numpy` and `matplotlib` is enough to redraw them (drawn with
Python 3.10, numpy 2.2.6, matplotlib 3.10.9):

```
pip install numpy matplotlib
python figures/data_needed.py     # Experiment 16
python figures/barrier.py         # Experiment 15
python figures/theta.py           # Experiments 12-14
python figures/merging.py         # Experiments 9-11
```

Each script overwrites its `.pdf` and `.png` in this folder.

| Figure | Script (function) | Records it reads |
|---|---|---|
| `data_needed_summary` | `data_needed.py` (`summary`) | `exp16_merge_data_needed/{lm,vit}/`, `exp15_theta_loss_barrier/gpt2/` |
| `data_needed_cross_paths` | `data_needed.py` (`cross_paths`) | `exp16_merge_data_needed/lm/cross/curves_{weights,theta}.json` |
| `data_needed` | `data_needed.py` (`main`) | as `data_needed_summary` |
| `barrier_gpt2`, `barrier_diffusion` | `barrier.py` | `exp15_theta_loss_barrier/{gpt2,diffusion}/` |
| `theta` | `theta.py` | eval records of Experiments 9-14, `figures/data/theta_samples.npz` |
| `merging` | `merging.py` | eval records of Experiments 9-11 |

The Experiment 15 and 16 figures read their records through that experiment's `code/summary.py`, the script that
also prints its `RESULTS.md` (`python code/summary.py > RESULTS.md`); every number in a figure is therefore a
number of the tables there. In
`data_needed_summary` the same-corpus GPT-2 pair comes from Experiment 15's records, which Experiment 16 reuses.

`style.py` holds the colours and the shared layout, `cvd_check.py` the colour-vision check the palettes were chosen
with. `theta_samples.py` wrote `data/theta_samples.npz`; it is the one script here that runs networks (Experiment 9's
evaluator) and is not needed to redraw `theta`.

Producing the records themselves (training, alignment, Theta's latents) needs the parents' checkpoints, a GPU and
the environments described in each experiment's README.
