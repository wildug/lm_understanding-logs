"""Turns, tokens and wall time per experiment, for Astra's runs (Codex run.json) and the Claude models' runs
(claude_exec run.json, in each experiment's opus55/, sonnet55/ and haiku55/ folders).

Codex reports token usage cumulatively over a conversation, so its totals take the last (largest) value per thread;
Claude Code reports each call on its own, so its totals are sums. Opus' input = uncached + cache writes + cache reads.

python harness/usage_summary.py [--json out.json]
"""
import glob, json, os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPS = ["exp1_which_game", "exp2_diffusion", "exp3_language", "exp4_fix_car", "exp5_write_from_scratch",
        "exp6_go_from_scratch", "exp7_sycophancy", "exp8_math"]


def astra(exp):
    convs, turns, wall = defaultdict(list), 0, 0.0
    for p in glob.glob(os.path.join(ROOT, exp, "runs", "**", "run.json"), recursive=True):
        r = json.load(open(p))
        a = r.get("audit") or {}
        convs[a.get("thread_id") or p].append(a.get("usage") or {})
        turns += 1
        wall += r.get("wall_s") or 0
    tot = lambda k: sum(max(u.get(k, 0) for u in us) for us in convs.values())
    return {"turns": turns, "conversations": len(convs), "model_wall_h": round(wall / 3600, 2),
            "input_tokens": tot("input_tokens"), "cached_input_tokens": tot("cached_input_tokens"),
            "output_tokens": tot("output_tokens"), "reasoning_tokens": tot("reasoning_output_tokens")}


def claude(exp, key):
    convs, turns, wall, fails, limit_waits, restarts, tool_free = set(), 0, 0.0, 0, 0, 0, True
    s, cost, versions = defaultdict(float), {}, set()
    for p in glob.glob(os.path.join(ROOT, exp, key, "runs", "**", "run.json"), recursive=True):
        r = json.load(open(p))
        a = r["audit"]
        u = a.get("usage") or {}
        convs.add(a.get("session_id"))
        turns += 1
        wall += r.get("wall_s") or 0
        tool_free &= bool(a.get("tool_free"))
        for fp in glob.glob(os.path.join(os.path.dirname(p), "fail*_run.json")):
            fr = json.load(open(fp))
            if fr.get("limit"):
                limit_waits += 1      # the subscription's usage limit was hit; the turn waited for the reset
                s["lost_output_tokens"] += (fr["audit"].get("usage") or {}).get("output_tokens", 0)
                s["lost_wall_s"] += fr.get("wall_s") or 0
            else:
                fails += 1
        ev = os.path.join(os.path.dirname(p), "events.jsonl")
        for line in (open(ev) if os.path.exists(ev) else []):
            if '"subtype":"init"' in line:
                versions.add(json.loads(line).get("claude_code_version"))
                break
        restarts += 0 if a.get("single_call", True) else 1
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
            s[k] += u.get(k, 0)
        s["thinking_tokens"] += (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)
        sid = a.get("session_id")      # Claude Code reports cost cumulatively per session: keep the largest
        cost[sid] = max(cost.get(sid, 0), sum(m.get("costUSD", 0) for m in (a.get("model_usage") or {}).values()))
    if not turns:
        return None
    return {"turns": turns, "conversations": len(convs), "model_wall_h": round(wall / 3600, 2),
            "input_tokens": int(s["input_tokens"] + s["cache_creation_input_tokens"] + s["cache_read_input_tokens"]),
            "cached_input_tokens": int(s["cache_read_input_tokens"]), "output_tokens": int(s["output_tokens"]),
            "reasoning_tokens": int(s["thinking_tokens"]), "cost_usd_list_price": round(sum(cost.values()), 2),
            "failed_attempts_retried_by_harness": fails, "attempts_stopped_by_usage_limit": limit_waits,
            "output_tokens_of_attempts_stopped_by_usage_limit": int(s["lost_output_tokens"]),
            "wall_h_of_attempts_stopped_by_usage_limit": round(s["lost_wall_s"] / 3600, 2),
            "turns_restarted_by_claude_code": restarts, "cli_versions": sorted(v for v in versions if v),
            "all_tool_free": tool_free}


if __name__ == "__main__":
    out = {e: {"astra": astra(e), **{k: claude(e, k) for k in ("opus55", "sonnet55", "haiku55")}} for e in EXPS}
    print(f"{'experiment':26s} {'model':7s} {'turns':>5s} {'convs':>5s} {'in (M)':>8s} {'cached':>8s} "
          f"{'out (k)':>8s} {'reason (k)':>10s} {'wall h':>7s}")
    for e, d in out.items():
        for m, r in d.items():
            if r:
                print(f"{e:26s} {m:7s} {r['turns']:5d} {r['conversations']:5d} {r['input_tokens']/1e6:8.2f} "
                      f"{r['cached_input_tokens']/1e6:8.2f} {r['output_tokens']/1e3:8.1f} "
                      f"{r['reasoning_tokens']/1e3:10.1f} {r['model_wall_h']:7.2f}")
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
