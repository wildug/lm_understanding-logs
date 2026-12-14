"""Record (write) and check (verify) the SHA-256 of everything an experiment's result depends on, before any merged
network is decoded: the code, the conditioning vectors, the earlier experiment's evaluator, the parents. Shared by
Experiments 12-14 (each experiment's config.py lists its files in FROZEN and its text in ../FROZEN_HEADER.md).

python freeze.py write      writes ../FROZEN.md
python freeze.py verify     exits 1 if any file differs from ../FROZEN.md
"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(root, path):
    return hashlib.sha256(open(os.path.join(root, path), "rb").read()).hexdigest()


def write(config):
    header = open(os.path.join(config.EXP, "FROZEN_HEADER.md")).read()
    open(os.path.join(config.EXP, "FROZEN.md"), "w").write(
        header + "\n| File | SHA-256 |\n|---|---|\n" + "".join(f"| `{f}` | `{sha(config.ROOT, f)}` |\n"
                                                                 for f in config.FROZEN))
    print(f"frozen files: {len(config.FROZEN)} written")


def verify(config):
    path = os.path.join(config.EXP, "FROZEN.md")
    if not os.path.exists(path):
        print("no FROZEN.md")
        return False
    rows = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", open(path).read(), re.M))
    changed = [f for f in config.FROZEN if rows.get(f) != sha(config.ROOT, f)]
    print(f"frozen files: {len(config.FROZEN)} changed: {', '.join(changed) or 'none'}")
    return not changed


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    import config
    if sys.argv[1] == "write":
        write(config)
    else:
        sys.exit(0 if verify(config) else 1)
