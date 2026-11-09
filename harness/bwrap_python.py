"""The Python sandbox for experiments where the model computes by replying with a code block (as harness/sandbox.py):
bubblewrap, no network, a clean environment, a fresh process per run, a time limit and a memory limit per run, output
cut at a fixed number of characters. Read-only binds make the experiment's files visible; an optional work folder is
mounted read-write at /work.

Inside the sandbox, /proc/self/mountinfo and /proc/1/cmdline show the HOST path of every bind. A file whose host path
says something about the answer (e.g. networks/romaji/blocks.npz) must therefore be bound from a neutral copy:
neutral_copy() returns a copy named only by its content hash.
"""
import hashlib, json, os, resource, shutil, subprocess, sys, threading, time

SANDBOX_VENV = os.path.expanduser("~/.cache/opus55_harness/venvs/sandbox_full")   # numpy, scipy, scikit-learn,
BASE_PYTHON = os.path.realpath(os.path.join(SANDBOX_VENV, "bin", "python"))      # PyTorch (CPU), pandas, sympy,
BASE_PREFIX = os.path.dirname(os.path.dirname(BASE_PYTHON))                       # networkx
NEUTRAL_DIR = os.path.expanduser("~/.cache/opus55_harness/sandbox_inputs")


def neutral_copy(path):
    """A copy of `path` whose host path reveals nothing but a content hash: <NEUTRAL_DIR>/<sha256[:16]>/<basename>."""
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    dst = os.path.join(NEUTRAL_DIR, h, os.path.basename(path))
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.{os.getpid()}.{threading.get_ident()}.tmp"    # parallel callers never share a file
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
    return dst


def run(code, prelude, log, timeout, max_out=20_000, mem=32 << 30, ro_binds=(), work_dir=None, threads=8,
        venv=SANDBOX_VENV, code_name=None):
    """ro_binds: (host path, sandbox path) pairs. Returns the printed output as the model will see it.
    venv: the Python environment (default: SANDBOX_VENV). code_name: if given, the prelude and the code are compiled
    separately and the code under this file name, so tracebacks show the code's own line numbers ("your_code", as in
    Experiment 7's sandbox); otherwise prelude and code run as one script."""
    base_prefix = os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(venv, "bin", "python"))))
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", base_prefix, base_prefix, "--ro-bind", venv, venv]
    for host, inside in ro_binds:
        cmd += ["--ro-bind", host, inside]
    if work_dir:
        cmd += ["--bind", work_dir, "/work", "--chdir", "/work"]
    else:
        cmd += ["--chdir", "/tmp"]
    cmd += ["--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "OMP_NUM_THREADS", str(threads),
            "--setenv", "CUDA_VISIBLE_DEVICES", "", f"{venv}/bin/python", "-I", "-c",
            (f"exec(compile({prelude!r}, 'prelude', 'exec'))\nexec(compile({code!r}, {code_name!r}, 'exec'))"
             if code_name else prelude + "\n" + code)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (mem, mem)))
        out = p.stdout + (("\n[stderr]\n" + p.stderr[-6000:]) if p.stderr.strip() else "")
    except subprocess.TimeoutExpired:
        out = f"[timed out after {timeout} s]"
    except OSError as e:   # e.g. E2BIG: the code is passed on the command line (at most 128 KiB per argument)
        out = f"[the run could not be started: {e.strerror}]"
    if len(out) > max_out:
        out = out[:max_out] + f"\n[output cut at {max_out:,} characters]"
    with open(log, "a") as f:
        f.write(json.dumps({"t": time.time(), "s": round(time.time() - t0, 2), "code": code, "out": out}) + "\n")
    return out or "(no output)"


if __name__ == "__main__":
    print(run(sys.argv[1], "import numpy as np", "/dev/null", 60))
