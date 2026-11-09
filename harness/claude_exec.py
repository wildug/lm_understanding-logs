"""One turn of a Claude model (Opus 5.5, Sonnet 5.5 or Haiku 5.5) through the Claude Code CLI (`claude -p`): the
counterpart of one `codex exec` call.

The same contract as the Codex harness (see the top-level README, "How the model was run"):
  - one turn = one CLI call; the prompt goes in on stdin; a conversation is continued with `--resume <session>`;
  - the model and the reasoning effort are named on every call (`--model`, `--effort`);
  - no tools of its own: `--tools ""` (no built-in tool), `--strict-mcp-config` (no MCP server), `--safe-mode`
    (no CLAUDE.md, skills, plugins, hooks, custom agents), `--disable-slash-commands`;
  - the system prompt is the same one neutral line, harness/instructions.md (`--system-prompt`);
  - auto-compaction is off and the output limit is the model's maximum (128,000 tokens);
  - every turn is audited from its event stream and from the request Claude Code recorded: tool-free means no tool
    was offered (tools = []), no tool_use block came back, and the turn was a single model call.
What Claude Code adds that we cannot switch off with subscription (OAuth) authentication is recorded per turn in
run.json -> request: the line "You are a Claude agent, built on Anthropic's Claude Agent SDK." before the system
prompt, a reminder with the account's e-mail address, and an "# Environment" block (working directory, platform,
model name, date). Like the Codex environment context, none of it concerns the task.

Files written per turn (as in the Codex runs): prompt.txt, events.jsonl (the raw stream-json event stream: thinking
summaries, the reply, token usage), answer.md (the final reply), run.json (model, effort, command, usage, wall time,
audit), stderr.log. A failed attempt is kept as fail<k>_events.jsonl / fail<k>_run.json / fail<k>_stderr.log.
"""
import glob, json, os, re, subprocess, time
from datetime import datetime

# The model is chosen per process: CLAUDE_EXEC_MODEL_KEY = opus55 | sonnet55 | haiku55. Each model's runs go to the
# experiment's <key>/ folder (e.g. exp1_which_game/haiku55/).
MODELS = {"opus55": "claude-opus-5-5", "sonnet55": "claude-sonnet-5-5", "haiku55": "claude-haiku-5-5"}
KEY = os.environ.get("CLAUDE_EXEC_MODEL_KEY", "opus55")   # a repeat run: <model>/repeats/r<k>
MODEL = MODELS[KEY.split("/")[0]]
HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUCTIONS_FILE = os.path.join(HERE, "instructions.md")
INSTRUCTIONS = open(INSTRUCTIONS_FILE).read().strip()
CLAUDE = os.environ.get("OPUS55_CLAUDE_BIN", "claude")
HOME = os.path.expanduser("~")
CWD = os.path.join(HOME, ".cache", "opus55_harness", "cwd")        # empty folder, not a git repository
ENV = {
    "DISABLE_AUTO_COMPACT": "1", "DISABLE_COMPACT": "1",               # never summarize the conversation
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "128000",                         # the model's maximum output
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
    "DISABLE_TELEMETRY": "1", "DISABLE_AUTOUPDATER": "1", "DISABLE_ERROR_REPORTING": "1",
}
TIMEOUT = 4 * 3600
MAX_ATTEMPTS = 6


def _now():
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def _sanitize(text, email=None):
    text = text.replace(CWD, "<cwd>").replace(HOME, "<home>")
    return text.replace(email, "<email>") if email else text


def _account_email():
    try:
        out = subprocess.run([CLAUDE, "auth", "status"], capture_output=True, text=True, timeout=60).stdout
        return json.loads(out).get("email")
    except Exception:
        return None


EMAIL = _account_email()


def command(effort, session=None, resume_at=None, thinking_display="summarized"):
    cmd = [CLAUDE, "-p", "--model", MODEL, "--effort", effort, "--system-prompt", INSTRUCTIONS, "--tools", "",
           "--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--thinking-display", thinking_display,
           "--output-format", "stream-json", "--verbose"]
    if session:
        cmd += ["--resume", session]
        if resume_at:
            cmd += ["--resume-session-at", resume_at]
    return cmd


def _session_file(session):
    hits = glob.glob(os.path.join(HOME, ".claude", "projects", "*", session + ".jsonl"))
    return hits[0] if hits else None


def _recorded_request(session, n_before):
    """The request(s) Claude Code recorded for this turn: system prompt, tools offered, model, effort, thinking."""
    path = session and _session_file(session)
    if not path:
        return None
    shapes, requests, extra = [], [], []
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") == "api-request-shape":
            shapes.append(d.get("shape"))
        elif d.get("type") == "api-request":
            requests.append(d.get("params"))
        elif d.get("type") == "api-request-blob":
            m = d.get("message") or {}
            for c in m.get("content") or []:
                t = c.get("text") or ""
                if m.get("role") == "system" or "<system-reminder>" in t:
                    extra.append({"role": m.get("role"), "text": _sanitize(t, EMAIL)})
    params = requests[n_before:]
    return {"shape": shapes[-1] if shapes else None, "params": params, "n_model_calls": len(params),
            "injected_context": extra}


def _count_requests(session):
    path = session and _session_file(session)
    if not path:
        return 0
    return sum(1 for line in open(path) if '"type":"api-request"' in line or '"type": "api-request"' in line)


def calls(events):
    """The model calls of one turn, in order: [{"id", "text", "thinking_chars"}], and the messages Claude Code itself
    inserted between them. Claude Code makes a further call on its own when a call hits the 128,000-token output limit
    or when its stream is cut off; depending on the case the next call keeps or drops the first call's thinking, so
    check the per-call input tokens in the event stream."""
    out, injected = {}, []
    for d in events:
        if d.get("type") == "assistant":
            m = d["message"]
            c = out.setdefault(m.get("id"), {"id": m.get("id"), "text": "", "thinking_chars": 0})
            for b in m.get("content", []):
                if b["type"] == "text":
                    c["text"] += b.get("text", "")
                elif b["type"] == "thinking":
                    c["thinking_chars"] += len(b.get("thinking") or "")
        elif d.get("type") == "user":
            cont = d["message"].get("content")
            injected.append(cont if isinstance(cont, str) else " ".join(b.get("text", "") for b in cont))
    return list(out.values()), injected


def audit(events):
    """tool_free: no tool was offered and none was called. single_call: the turn was exactly one model call, i.e.
    Claude Code did not retry or continue on its own (it does so, with an inserted message, when a call hits the
    output limit or its stream is cut off); such turns are flagged here and in the comparison."""
    ev_types, block_types, tool_items, errors = {}, {}, {}, []
    init, result, last_uuid, limit = None, None, None, None
    for d in events:
        t = d.get("type")
        key = t + ("." + d["subtype"] if d.get("subtype") else "")
        ev_types[key] = ev_types.get(key, 0) + 1
        if t == "system" and d.get("subtype") == "init":
            init = d
        elif t == "assistant":
            last_uuid = d.get("uuid")
            for c in d["message"].get("content", []):
                block_types[c["type"]] = block_types.get(c["type"], 0) + 1
                if c["type"] in ("tool_use", "server_tool_use", "mcp_tool_use"):
                    tool_items[c.get("name", c["type"])] = tool_items.get(c.get("name", c["type"]), 0) + 1
        elif t == "rate_limit_event":
            limit = d.get("rate_limit_info")
        elif t == "result":
            result = d
            if d.get("is_error"):
                errors.append({"subtype": d.get("subtype"), "api_error_status": d.get("api_error_status"),
                               "result": str(d.get("result"))[:2000]})
    num_turns = result.get("num_turns") if result else None
    cs, injected = calls(events)
    tool_free = bool(init is not None and init.get("tools") == [] and not init.get("mcp_servers")
                     and not tool_items and not (result or {}).get("permission_denials"))
    return {"event_types": ev_types, "block_types": block_types, "tool_items": tool_items, "tool_free": tool_free,
            "single_call": bool(result is not None and num_turns == 1 and len(cs) == 1 and not injected),
            "model_calls": [{"id": c["id"], "text_chars": len(c["text"]), "thinking_chars": c["thinking_chars"]}
                            for c in cs],
            "inserted_by_claude_code": injected,
            "tools_offered": init.get("tools") if init else None, "num_model_turns": num_turns,
            "usage": result.get("usage") if result else None,
            "model_usage": result.get("modelUsage") if result else None,
            "stop_reason": result.get("stop_reason") if result else None,
            "session_id": (result or init or {}).get("session_id"), "last_uuid": last_uuid, "errors": errors,
            "turn_completed": bool(result and result.get("subtype") == "success" and not result.get("is_error")),
            "rate_limit": limit}


def reply_text(events):
    """The turn's reply: the text of all its model calls, in order (a reply continued by Claude Code after the output
    limit is joined back together). Also returns the first call's text when there was more than one call."""
    cs, _ = calls(events)
    full = "".join(c["text"] for c in cs)
    if not full:
        result = next((d for d in reversed(events) if d.get("type") == "result"), None)
        full = (result or {}).get("result") or ""
    return full, (cs[0]["text"] if len(cs) > 1 else None)


def reaudit(turn_dir):
    """Recompute a finished turn's audit and reply from its saved event stream (keeps the recorded request)."""
    rp = os.path.join(turn_dir, "run.json")
    rec = json.load(open(rp))
    ev_path = os.path.join(turn_dir, "events.jsonl")
    if not os.path.exists(ev_path):   # every attempt failed: the last attempt's stream carries a fail<k>_ prefix
        fails = sorted(glob.glob(os.path.join(turn_dir, "fail*_events.jsonl")),
                       key=lambda f: int(re.search(r"fail(\d+)_", os.path.basename(f)).group(1)))
        if not fails:
            return rec, ""
        ev_path = fails[-1]
    events = [json.loads(l) for l in open(ev_path) if l.strip()]
    a = audit(events)
    a["request"] = rec["audit"].get("request")
    if a["request"] and a["request"]["n_model_calls"] != 1:
        a["single_call"] = False
    rec["audit"] = a
    full, first = reply_text(events)
    open(os.path.join(turn_dir, "answer.md"), "w").write(full)
    stale = os.path.join(turn_dir, "answer_first_call.md")
    if first is not None:
        open(stale, "w").write(first)
    elif os.path.exists(stale):   # left by a failed attempt (its text is also in that attempt's fail<k>_events.jsonl)
        os.remove(stale)
    json.dump(rec, open(rp, "w"), indent=1)
    return rec, full


def _attempt(prompt, out_dir, effort, session, resume_at, thinking_display, prefix=""):
    cmd = command(effort, session, resume_at, thinking_display)
    n_before = _count_requests(session)
    t0 = time.time()
    with open(os.path.join(out_dir, prefix + "events.raw"), "w") as fo, \
            open(os.path.join(out_dir, prefix + "stderr.log"), "w") as fe:
        try:
            p = subprocess.run(cmd, input=prompt, stdout=fo, stderr=fe, text=True, cwd=CWD,
                               env={**os.environ, **ENV}, timeout=TIMEOUT)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    wall = round(time.time() - t0, 1)
    raw = open(os.path.join(out_dir, prefix + "events.raw")).read()
    os.remove(os.path.join(out_dir, prefix + "events.raw"))
    events = []
    for line in raw.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    with open(os.path.join(out_dir, prefix + "events.jsonl"), "w") as f:
        f.write(_sanitize(raw, EMAIL))
    a = audit(events)
    answer, first = reply_text(events)
    if first is not None:   # the strict one-call reading: what the first call wrote before the limit cut it
        open(os.path.join(out_dir, prefix + "answer_first_call.md"), "w").write(first)
    a["request"] = _recorded_request(a["session_id"], n_before if a["session_id"] == session else 0)
    if a["request"] and a["request"]["n_model_calls"] != 1:
        a["single_call"] = False
    stderr = open(os.path.join(out_dir, prefix + "stderr.log")).read()
    text_err = " ".join(e["result"] for e in a["errors"]).lower()
    limited = (any(e.get("api_error_status") == 429 for e in a["errors"]) or "limit" in text_err
               or (a["rate_limit"] or {}).get("status") == "rejected")
    ok = bool(rc == 0 and a["turn_completed"] and answer.strip() and a["stop_reason"] != "refusal")
    rec = {"ok": ok, "limit": limited, "rc": rc, "wall_s": wall, "model": MODEL, "effort": effort,
           "thinking_display": thinking_display, "audit": a, "stderr_tail": _sanitize(stderr[-3000:], EMAIL),
           "cmd": [_sanitize(c) for c in cmd], "session_in": session, "resume_at": resume_at, "end": _now()}
    return rec, answer


def _wait_s(rec):
    """Seconds to wait before the next attempt: until the rate-limit window resets, else 60 s."""
    if rec["limit"]:
        reset = (rec["audit"].get("rate_limit") or {}).get("resetsAt")
        if reset:
            return max(60, min(6 * 3600, reset - time.time() + 120))
        return 900
    return 60


def turn(prompt, out_dir, effort, session=None, last_uuid=None, thinking_display="summarized", log=None,
         cut_first=False):
    """Run one turn and retry on failure. A failed first turn starts a new conversation (the Codex harness did the
    same); a failed later turn resumes the same conversation at its last good reply (`--resume-session-at
    <last_uuid>`, the previous turn's audit.last_uuid), so the failed attempt leaves no trace in the context.
    cut_first: resume the first attempt at last_uuid too (a conversation picked up again after the driver was
    interrupted mid-turn, so that a reply it never processed is not in the context).
    Returns (run record, answer text)."""
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "prompt.txt"), "w").write(prompt)
    waits = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        resume_at = last_uuid if (session and (attempt > 1 or cut_first)) else None
        rec, answer = _attempt(prompt, out_dir, effort, session, resume_at, thinking_display)
        rec["attempt"], rec["waits"] = attempt, waits
        if rec["ok"]:
            break
        k = attempt
        for name in ("events.jsonl", "stderr.log", "answer_first_call.md"):
            if os.path.exists(os.path.join(out_dir, name)):
                os.replace(os.path.join(out_dir, name), os.path.join(out_dir, f"fail{k}_{name}"))
        json.dump(rec, open(os.path.join(out_dir, f"fail{k}_run.json"), "w"), indent=1)
        w = _wait_s(rec)
        waits.append(round(w))
        if log:
            log(f"attempt {attempt} failed (rc {rec['rc']}, limit {rec['limit']}, stop {rec['audit']['stop_reason']}, "
                f"errors {rec['audit']['errors'][:1]}); waiting {round(w)} s")
        if attempt == MAX_ATTEMPTS:
            break
        time.sleep(w)
    json.dump(rec, open(os.path.join(out_dir, "run.json"), "w"), indent=1)
    open(os.path.join(out_dir, "answer.md"), "w").write(answer)
    return rec, answer


def logger(path, prefix=""):
    def log(msg):
        line = f"[{_now()}] {prefix}{msg}"
        with open(path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)
    return log


if __name__ == "__main__":   # smoke test: python harness/claude_exec.py <out_dir> <effort> < prompt
    import sys
    rec, ans = turn(sys.stdin.read(), sys.argv[1], sys.argv[2])
    print(json.dumps({k: rec[k] for k in ("ok", "wall_s", "effort")}), rec["audit"]["tool_free"], rec["audit"]["usage"])
    print(ans[:500])
