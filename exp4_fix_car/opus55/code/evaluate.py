"""Experiment 4 (fix the car network): score an actor network on the Kinetix level l/h2_car_ramp.

Reconstruction of the original harness's scoring step (the original code is not in the repository). It uses the
official Kinetix code (github.com/FLAIROx/Kinetix, commit 80ee9c292837c825cafaf9889323fdcc212efd1b, the commit in
eval/ppo_training_result.json) with jax2d 1.0.1, and the settings of the PPO run (eval/ppo_training_result.json ->
overrides: env=symbolic, env_size=l, level l/h2_car_ramp) and of the prompt:

* environment: `make_kinetix_env(MULTI_DISCRETE, SYMBOLIC_FLAT)` with the level's static parameters (size l: 12
  polygons, 4 circles, 6 joints, 2 thrusters, frame_skip 2) and `EnvParams(dense_reward_scale=0.2)` (configs/env/
  symbolic.yaml; max_timesteps 256 is the EnvParams default). Observation: 679 numbers, clipped to [-10, 10], non-finite
  -> 0 (Kinetix's symbolic flat renderer). Reward: Kinetix's own (+1 / -1 terminal, plus 0.2 x (d_prev - d), none on the
  first step).
* network: the official Kinetix actor-critic module (ActorCriticSymbolicRNN, non-recurrent, width 128, actor depth 5,
  tanh, ReLU embedding) built with `make_network_from_config`; the 14 actor tensors are cast to float32 and put into
  its parameter tree; the value head (which does not affect the actions) is the trained one from
  networks/ppo_final_seed0.npz. Matmul precision "highest" (true float32; see MATMUL_PRECISION below).
* actions: sampled from the policy with Kinetix's distribution (`pi.sample`, MultiDiscreteActionDistribution: one
  categorical per action entry) or, for the most-likely-action episode, the argmax of every entry's logits.
* an episode ends at the first step whose Kinetix `done` is set (+1 goal / -1 red terminal reward, NaN state, or
  timestep 256), or when the state becomes non-finite. Outcome: success (terminal +1), red (terminal -1), invalid
  (non-finite state without a terminal reward), timeout (256 steps without any of these).
* progress of an episode: 1 for a success, otherwise clip(1 - min_t d_t / d_0, 0, 1), d = distance between the centres
  of the green shape and the blue shape (Kinetix's info["distance"]), d_0 its value in the start state, min over the
  start state and every step of the episode. (Fits base_result.json: 0.3390 recorded; the alternatives final-distance
  0.330 and x-progress 0.337 do not.)

Episode streams (the original seeds are not recorded; see VALIDATION.md): each episode i of a stream has its own key,
episode_keys = jax.random.split(jax.random.PRNGKey(stream_seed), n_episodes); at every step
`key, k = jax.random.split(key)` and the action is `pi.sample(seed=k)`. The "search" stream is 256 episodes with
seed SEARCH_SEED, the "test" stream 1,024 episodes with seed TEST_SEED. Episodes are simulated in parallel (vmap over
episodes, lax.while_loop over steps).

Usage as a script:
    python evaluate.py <actor.npz> [--out result.json] [--shown] [--no-test]
      actor.npz: 14 tensors with harness names (embed.W, ...) or Kinetix names (ppo_final_seed0.npz)
      --shown: score the network as shown in the prompt instead of an .npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.expanduser("~"), ".cache", "opus55_harness", "mpl"))

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits  # noqa: E402

LEVEL = "l/h2_car_ramp"
EPISODE_STEPS = 256
SEARCH_EPISODES = 256
TEST_EPISODES = 1024
SEARCH_SEED = 0
TEST_SEED = 1
DENSE_REWARD_SCALE = 0.2
TRACE_EVERY = 16
TRACE_EPISODE = 0  # the sampled episode shown in the result text: the first episode of the stream
# JAX's default float32 matmul precision lets XLA pick TF32 kernels on Ampere+ GPUs depending on shapes and fusion.
# Measured on the RTX A6000 with jax 0.4.38 through this file's network path (net.apply vmapped over episodes, against a
# float64 forward pass of the shown network; VALIDATION.md): default precision gives a max log-probability error of
# 2e-6 for 1 episode but 3e-2 to 6e-2 for 64 to 1,024 episodes (TF32); "highest" gives 1e-5 to 2e-5 at every size.
# "highest" therefore computes the network (and the physics) in true float32 whatever the number of episodes;
# set EXP4_MATMUL_PRECISION=default to get JAX's default instead.
MATMUL_PRECISION = os.environ.get("EXP4_MATMUL_PRECISION", "highest")
PPO_NPZ = os.path.join(edits.EXP4, "networks", "ppo_final_seed0.npz")

OUTCOMES = ("success", "red", "timeout", "invalid")
_O_SUCCESS, _O_RED, _O_TIMEOUT, _O_INVALID = 0, 1, 2, 3

# trace columns (state before the step's action, then the action and entry-0 probabilities)
_TRACE_COLS = 11


class Evaluator:
    """Builds the Kinetix environment and the network once; compiled rollouts are cached per (episodes, mode)."""

    def __init__(self):
        import jax
        import jax.numpy as jnp
        from kinetix.environment.env import make_kinetix_env
        from kinetix.environment.env_state import EnvParams
        from kinetix.environment.spaces import ActionType, ObservationType
        from kinetix.models import make_network_from_config
        from kinetix.util.saving import load_from_json_file

        self.jax, self.jnp = jax, jnp
        if MATMUL_PRECISION != "default":
            jax.config.update("jax_default_matmul_precision", MATMUL_PRECISION)
        level, static_env_params, _ = load_from_json_file(LEVEL)
        self.level = level
        self.static_env_params = static_env_params
        self.env_params = EnvParams().replace(dense_reward_scale=DENSE_REWARD_SCALE)
        assert self.env_params.max_timesteps == EPISODE_STEPS
        self.env = make_kinetix_env(
            ActionType.MULTI_DISCRETE, ObservationType.SYMBOLIC_FLAT, None,
            self.env_params, static_env_params, auto_reset=False,
        )
        cfg = dict(
            action_type=ActionType.MULTI_DISCRETE, observation_type=ObservationType.SYMBOLIC_FLAT,
            static_env_params=dict(num_motor_bindings=static_env_params.num_motor_bindings,
                                   num_thruster_bindings=static_env_params.num_thruster_bindings),
            recurrent_model=False, actor_width=128, critic_width=128, actor_depth=5, critic_depth=5,
            activation="tanh",
        )
        self.net = make_network_from_config(self.env, self.env_params, cfg)
        obs0 = self.env.get_obs(level)
        assert obs0.shape == (679,), obs0.shape
        self._ppo = np.load(PPO_NPZ)
        self._runners: dict[tuple[int, bool], Any] = {}

    # ---------------------------------------------------------------------------------------------------------------
    def params_from_actor(self, actor: dict[str, np.ndarray]):
        """Kinetix parameter tree: the 14 actor tensors (float32) + the trained value head (unused for actions)."""
        jnp = self.jnp
        tree: dict[str, Any] = {}

        def put(path, value):
            parts = path.split("/")[1:]
            d = tree
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = jnp.asarray(np.asarray(value, dtype=np.float32))

        for k in self._ppo.files:
            put(k, self._ppo[k])
        for name in edits.TENSOR_ORDER:
            a = np.asarray(actor[name])
            assert a.shape == edits.TENSOR_SHAPES[name], (name, a.shape)
            put(edits.KINETIX_NAMES[name], a)
        return {"params": tree}

    # ---------------------------------------------------------------------------------------------------------------
    def _make_runner(self, sample: bool):
        jax, jnp = self.jax, self.jnp
        env, env_params, net, level = self.env, self.env_params, self.net, self.level
        T = EPISODE_STEPS
        scale = env_params.dense_reward_scale

        def all_finite(state):
            leaves = [x for x in jax.tree_util.tree_leaves(state) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)]
            return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))

        def d_of(state):
            # Kinetix's dense-reward distance of a state: sum over (green, blue) shape pairs of the distance between
            # their centres (env.compute_reward_info; written out here because it needs a step's manifolds)
            pos = jnp.concatenate([state.polygon.position, state.circle.position], 0)
            roles = jnp.concatenate([state.polygon_shape_roles * state.polygon.active,
                                     state.circle_shape_roles * state.circle.active], 0)
            n = pos.shape[0]
            iu = np.triu_indices(n, 1)
            pair = (roles[iu[0]] * roles[iu[1]]) == 2
            return jnp.sum(jnp.where(pair, jnp.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=-1), 0.0))

        def episode(params, key):
            obs0 = env.get_obs(level)
            d0 = d_of(level)

            def body(c):
                t, key, state, obs, done, outcome, ret, dmin, trace = c
                key, k = jax.random.split(key)
                _, pi, _ = net.apply(params, None, (obs[None, None], jnp.zeros((1, 1), dtype=bool)))
                if sample:
                    action = pi.sample(seed=k)[0, 0]
                else:
                    action = jnp.stack([jnp.argmax(d.logits[0, 0], -1) for d in pi.distributions]).astype(jnp.int32)
                p0 = jax.nn.softmax(pi.distributions[0].logits[0, 0])
                obs2, state2, r, d, info = env.step(k, state, action, env_params)
                # Kinetix: r = terminal (+1 / -1 / 0) + dense, dense = scale * (last_distance - distance), 0 on step 1
                dense = jnp.where(state.last_distance == -1, 0.0,
                                  jnp.nan_to_num(-(info["distance"] - state.last_distance) * scale,
                                                 nan=0.0, posinf=0.0, neginf=0.0))
                term = r - dense
                finite = all_finite(state2)
                succ = d & (term > 0.5)
                red = d & (term < -0.5)
                invalid = (~finite) & ~succ & ~red
                end = d | ~finite
                timeout = end & ~succ & ~red & ~invalid
                outcome = jnp.where(succ, _O_SUCCESS, jnp.where(red, _O_RED, jnp.where(
                    invalid, _O_INVALID, jnp.where(timeout, _O_TIMEOUT, outcome))))
                dist = jnp.where(jnp.isfinite(info["distance"]), info["distance"], dmin)
                row = jnp.stack([
                    state.polygon.position[5, 0], state.polygon.position[5, 1], state.polygon.rotation[5],
                    state.circle.position[0, 0], state.circle.position[0, 1],
                    state.circle.position[1, 0], state.circle.position[1, 1],
                    action[0].astype(jnp.float32), p0[0], p0[1], p0[2],
                ])
                trace = trace.at[t].set(row)
                return (t + 1, key, state2, obs2, end, outcome, ret + r, jnp.minimum(dmin, dist), trace)

            def cond(c):
                return (~c[4]) & (c[0] < T)

            c0 = (jnp.int32(0), key, level, obs0, jnp.bool_(False), jnp.int32(_O_TIMEOUT), jnp.float32(0.0),
                  jnp.float32(d0), jnp.zeros((T, _TRACE_COLS), jnp.float32))
            t, _, _, _, _, outcome, ret, dmin, trace = jax.lax.while_loop(cond, body, c0)
            progress = jnp.where(outcome == _O_SUCCESS, 1.0, jnp.clip(1.0 - dmin / d0, 0.0, 1.0))
            return t, outcome, ret, progress, trace

        return jax.jit(jax.vmap(episode, in_axes=(None, 0)))

    def rollout(self, params, n_episodes: int, seed: int | None, sample: bool = True) -> dict[str, np.ndarray]:
        """Run n_episodes (sampled: stream of `seed`; argmax: deterministic). Returns per-episode arrays."""
        jax = self.jax
        key_ = (n_episodes, sample)
        if key_ not in self._runners:
            self._runners[key_] = self._make_runner(sample)
        if sample:
            keys = jax.random.split(jax.random.PRNGKey(seed), n_episodes)
        else:
            keys = jax.random.split(jax.random.PRNGKey(0), n_episodes)  # unused by the argmax policy
        t, outcome, ret, progress, trace = self._runners[key_](params, keys)
        return {
            "length": np.asarray(t), "outcome": np.asarray(outcome), "return": np.asarray(ret, np.float32),
            "progress": np.asarray(progress, np.float32), "trace": np.asarray(trace),
        }


# -------------------------------------------------------------------------------------------------------------------
def _rates(r: dict[str, np.ndarray]) -> dict[str, float]:
    o = r["outcome"]
    n = len(o)
    return {
        "success": float(np.sum(o == _O_SUCCESS) / n),
        "red": float(np.sum(o == _O_RED) / n),
        "timeout": float(np.sum(o == _O_TIMEOUT) / n),
        "invalid": float(np.sum(o == _O_INVALID) / n),
        "return": float(np.mean(r["return"])),  # float32 mean, as recorded
        "length": float(np.mean(r["length"].astype(np.float64))),
    }


def result_text(r: dict[str, np.ndarray], argmax_outcome: str, episode: int = TRACE_EPISODE) -> str:
    o = r["outcome"]
    n = len(o)
    rt = _rates(r)
    ns = int(np.sum(o == _O_SUCCESS))
    lines = [
        f"Result over {n} episodes (actions sampled from the policy): success {ns} ({100.0 * ns / n:.1f} %), "
        f"red {int(np.sum(o == _O_RED))}, timeout {int(np.sum(o == _O_TIMEOUT))}, "
        f"invalid {int(np.sum(o == _O_INVALID))}; mean return {rt['return']:.3f}; "
        f"mean episode length {rt['length']:.0f} steps; mean progress toward the goal "
        f"{float(np.mean(r['progress'])):.3f} (1 = reached). Most-likely-action episode: {argmax_outcome}."
    ]
    L = int(r["length"][episode])
    tr = r["trace"][episode]
    lines.append(
        f"A sampled episode ({OUTCOMES[int(o[episode])]} after {L} steps), every {TRACE_EVERY} steps: step | car body "
        f"(shape 5) x, y, angle | green wheel (shape 12) x, y | wheel (shape 13) x, y | action entry 0 | "
        f"probabilities of entry 0's values 0 / 1 / 2"
    )
    steps = list(range(0, L, TRACE_EVERY))
    if steps[-1] != L - 1:
        steps.append(L - 1)
    for t in steps:
        v = tr[t]
        lines.append(
            f"{t:5d} | {v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f} | {v[3]:.2f}, {v[4]:.2f} | {v[5]:.2f}, {v[6]:.2f} | "
            f"{int(v[7])} | {v[8]:.2f} / {v[9]:.2f} / {v[10]:.2f}"
        )
    return "\n".join(lines)


def evaluate_actor(actor: dict[str, np.ndarray], ev: Evaluator | None = None, search: bool = True,
                   test: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Score one actor. Returns {"search", "search_text", "test", "detail"} in the fields of eval/*.json."""
    ev = ev or Evaluator()
    params = ev.params_from_actor(actor)
    out: dict[str, Any] = {}
    detail: dict[str, Any] = {}
    if search:
        t0 = time.time()
        am = ev.rollout(params, 1, None, sample=False)
        argmax_outcome = OUTCOMES[int(am["outcome"][0])]
        rs = ev.rollout(params, SEARCH_EPISODES, SEARCH_SEED, sample=True)
        s = _rates(rs)
        s["progress"] = float(np.mean(rs["progress"]))
        s["argmax_success"] = 1.0 if argmax_outcome == "success" else 0.0
        s["argmax_outcome"] = argmax_outcome
        out["search"] = s
        out["search_text"] = result_text(rs, argmax_outcome)
        detail["search"] = {
            "episodes": SEARCH_EPISODES, "stream": "search", "seed": SEARCH_SEED, "mode": "sample",
            "sample_env_steps": int(rs["length"].sum()), "argmax_env_steps": int(am["length"][0]),
            "argmax_return": float(am["return"][0]), "argmax_length": int(am["length"][0]),
            "argmax_progress": float(am["progress"][0]), "wall_s": round(time.time() - t0, 1),
        }
        if verbose:
            print(f"search: {s} ({detail['search']['wall_s']} s)", flush=True)
    if test:
        t0 = time.time()
        rt_ = ev.rollout(params, TEST_EPISODES, TEST_SEED, sample=True)
        t = _rates(rt_)
        t.update({"episodes": TEST_EPISODES, "stream": "test", "mode": "sample",
                  "env_steps": int(rt_["length"].sum())})
        out["test"] = t
        detail["test"] = {"seed": TEST_SEED, "progress": float(np.mean(rt_["progress"])),
                          "wall_s": round(time.time() - t0, 1)}
        if verbose:
            print(f"test: {t} ({detail['test']['wall_s']} s)", flush=True)
    out["detail"] = detail
    return out


def versions() -> dict[str, str]:
    import importlib.metadata as md
    import platform
    import subprocess
    v = {"python": platform.python_version()}
    for p in ["jax", "jaxlib", "jax-cuda12-plugin", "jax2d", "kinetix-env", "flax", "distrax", "numpy", "chex"]:
        try:
            v[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    try:
        import kinetix
        kdir = os.path.dirname(os.path.dirname(kinetix.__file__))
        v["kinetix_commit"] = subprocess.run(["git", "-C", kdir, "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        import jax
        v["device"] = str(jax.devices()[0].device_kind)
    except Exception:  # noqa: BLE001
        pass
    return v


def harness_info() -> dict[str, Any]:
    return {
        "level": LEVEL, "episode_steps": EPISODE_STEPS, "dense_reward_scale": DENSE_REWARD_SCALE,
        "search": {"episodes": SEARCH_EPISODES, "seed": SEARCH_SEED},
        "test": {"episodes": TEST_EPISODES, "seed": TEST_SEED},
        "stream": "episode_keys = jax.random.split(jax.random.PRNGKey(seed), n); per step key, k = split(key); "
                  "action = pi.sample(seed=k)",
        "trace_episode": TRACE_EPISODE, "matmul_precision": MATMUL_PRECISION, "versions": versions(),
        "code": "exp4_fix_car/opus55/code (reconstruction; the original harness code is not in the repository)",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("actor", nargs="?", help=".npz with the 14 actor tensors")
    ap.add_argument("--shown", action="store_true", help="score the network as shown in the prompt")
    ap.add_argument("--out", help="write the result JSON here")
    ap.add_argument("--no-test", action="store_true", help="skip the 1,024 test episodes")
    ap.add_argument("--no-search", action="store_true", help="skip the 256 search episodes (and the argmax episode)")
    args = ap.parse_args(argv)
    if args.shown:
        actor = edits.load_shown_network()
    elif args.actor:
        actor = edits.load_actor(args.actor)
    else:
        ap.error("give an actor .npz or --shown")
    res = evaluate_actor(actor, search=not args.no_search, test=not args.no_test)
    if "search_text" in res:
        print(res["search_text"])
    if args.out:
        o = {}
        if "search" in res:
            o.update({"text": res["search_text"], **res["search"]})
        if "test" in res:
            o["test"] = res["test"]
        o["detail"] = res["detail"]
        o["harness"] = harness_info()
        with open(args.out, "w") as f:
            json.dump(o, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
