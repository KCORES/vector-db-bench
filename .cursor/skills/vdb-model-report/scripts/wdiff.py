"""Diff one file between two tool calls of a run.

usage: python wdiff.py <run_dir> <path> <idxA> <idxB>

<path> is the path used in the tool call (e.g. src/db.rs). The file content after
call idxA is compared with the content after call idxB; write_file and edit_file are
both replayed. idxA=0 means "empty file". Prints a unified diff (UTF-8).
Read-only.
"""
import difflib
import json
import os
import sys


def versions(run_dir, path):
    with open(os.path.join(run_dir, "eval_log.json"), encoding="utf-8") as fh:
        j = json.load(fh)
    cur, out = "", {0: ""}
    for c in j.get("call_log", []):
        if c["tool"] not in ("write_file", "edit_file"):
            continue
        p = (c.get("input") or {}).get("params", {}) or {}
        if p.get("path") != path:
            continue
        if c["tool"] == "write_file":
            cur = p.get("content", "")
        else:
            o, n = p.get("old_string") or p.get("old_str"), p.get("new_string") or p.get("new_str")
            if o is not None and n is not None:
                cur = cur.replace(o, n, 1)
        out[c["index"]] = cur
    return out


def at(vers, idx):
    keys = [k for k in vers if k <= idx]
    return vers[max(keys)] if keys else ""


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    run_dir, path, a, b = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    vers = versions(run_dir, path)
    sys.stdout.reconfigure(encoding="utf-8")
    for l in difflib.unified_diff(at(vers, a).splitlines(), at(vers, b).splitlines(),
                                  f"{path}@{a}", f"{path}@{b}", lineterm="", n=1):
        print(l)


if __name__ == "__main__":
    main()
