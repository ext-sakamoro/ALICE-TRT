#!/usr/bin/env python3
"""Run the GPU receipt suites (scripts/gpu-receipt-suites.txt) on this machine's GPU and write the GPU receipt.

One command on the GPU machine, in a checkout or an export of the tree to land:

    python3 scripts/gpu_receipt_run.py --tree <40-hex tree> --repo ALICE-TRT --run-id <id> --notebook <id> --out <dir>

`--tree` is the tree the files are from (`git rev-parse <commit>^{tree}`); the landing check compares it with the
landing commit's tree. The adapter is measured here with `vulkaninfo --summary`: the row is the first physical device
that is not a software adapter (vendor id 0x10005 Mesa lavapipe / llvmpipe, 0x1ae0 SwiftShader, 0x1414 the Windows
basic render driver, or such a name), written tab-separated as vendor id, device id, backend, name; with no hardware
adapter nothing is written. The extension is built once (debug, so pyo3's alignment check runs) for this python3
with `cargo rustc --locked --lib --crate-type cdylib --features python`, and every listed suite runs as
`python3 scripts/<suite>.py <built module>`; its passed count is read from its `gpu checks: N passed, M failed` line.

The receipt is the directory <out>/receipts/<repo>-<tree>-<run id>/ with run.log and result.json (repo, tree,
run_id, notebook, adapter, run_log_sha256 and per suite its passed count and exit code). It is written only when
every suite exited 0 with at least its min passed, and only once: run.log is written from the finished log in one
write, its hash is taken from those bytes, and nothing writes to the directory after result.json. The runner then
reads the directory back and checks it (`verify`); a receipt that does not hold is removed and the exit code is 1.
A receipt is never edited after it is written: a bad one is removed and the suites are run again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RULE = "scripts/gpu-receipt-suites.txt"
COUNT = re.compile(r"^gpu checks: (\d+) passed, (\d+) failed$", re.M)
SOFTWARE_VENDORS = {"0x10005", "0x1ae0", "0x1414"}
SOFTWARE_NAMES = ("llvmpipe", "lavapipe", "swiftshader", "basic render", "software")


def suites(root: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    paths = 0
    for n, raw in enumerate((root / RULE).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "path" and len(parts) == 2:
            paths += 1
        elif parts[0] == "suite" and len(parts) == 3 and re.fullmatch(r"[1-9][0-9]*", parts[2]) and parts[1] not in out:
            out[parts[1]] = int(parts[2])
        else:
            raise SystemExit(f"gpu-receipt: {RULE}:{n}: not a path line or a suite line with a positive min: {raw!r}")
    if not out or not paths:
        raise SystemExit(f"gpu-receipt: {RULE} lists no suite or no path")
    return out


def passed(log: str) -> int:
    """the passed count of the suite's count line, 0 when the line is missing or any check failed"""
    m = COUNT.findall(log)
    if len(m) != 1:
        return 0
    ok, bad = (int(v) for v in m[0])
    return ok if bad == 0 else 0


def judge(want: dict[str, int], got: dict[str, dict]) -> list[str]:
    """the shortfalls (empty: a receipt)"""
    why = []
    for name, least in want.items():
        g = got.get(name)
        if g is None:
            why.append(f"{name}: not run")
        elif g["rc"] != 0:
            why.append(f"{name}: rc {g['rc']}")
        elif g["passed"] < least:
            why.append(f"{name}: {g['passed']} passed, under its min {least}")
    return why


def software(vendor: str, name: str) -> bool:
    return vendor.lower() in SOFTWARE_VENDORS or any(w in name.lower() for w in SOFTWARE_NAMES)


def adapter_row(summary: str) -> str | None:
    """the tab-separated row (vendor id, device id, backend, name) of the first hardware device in
    `vulkaninfo --summary`, None when every device is a software adapter or none is listed"""
    for block in re.split(r"^GPU\d+:\s*$", summary, flags=re.M)[1:]:
        field = dict(re.findall(r"^\s*(\w+)\s*=\s*(.+?)\s*$", block, re.M))
        vendor, device, name = field.get("vendorID"), field.get("deviceID"), field.get("deviceName")
        if vendor and device and name and not software(vendor, name):
            return "\t".join((vendor.lower(), device.lower(), "Vulkan", name))
    return None


def write_receipt(out: Path, repo: str, tree: str, run_id: str, notebook: str, adapter: str, log: str,
                  got: dict[str, dict]) -> Path:
    """the receipt directory, written once: run.log in one write, then result.json with the hash of those bytes"""
    d = out / "receipts" / f"{repo}-{tree}-{run_id}"
    d.mkdir(parents=True, exist_ok=False)
    data = log.encode("utf-8")
    (d / "run.log").write_bytes(data)
    result = {"repo": repo, "tree": tree, "run_id": run_id, "notebook": notebook, "adapter": adapter,
              "run_log_sha256": hashlib.sha256(data).hexdigest(), "suites": got}
    (d / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return d


def verify(d: Path, repo: str, tree: str, run_id: str, want: dict[str, int]) -> list[str]:
    """why the receipt directory does not hold (empty: it holds); the same rules the landing check applies"""
    why = []
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    if (result.get("repo"), result.get("tree"), result.get("run_id")) != (repo, tree, run_id):
        why.append("repo, tree or run id differs from the directory's")
    if not result.get("notebook"):
        why.append("no notebook")
    cols = str(result.get("adapter", "")).split("\t")
    if len(cols) < 4 or not cols[0].startswith("0x"):
        why.append("adapter is not a tab-separated row")
    elif software(cols[0], cols[3]):
        why.append(f"adapter {cols[3]!r} is a software adapter")
    if hashlib.sha256((d / "run.log").read_bytes()).hexdigest() != result.get("run_log_sha256"):
        why.append("run.log does not hash to run_log_sha256")
    why += judge(want, result.get("suites", {}))
    return why


def build(root: Path, work: Path) -> Path:
    env = dict(os.environ, PYO3_PYTHON=sys.executable, CARGO_TARGET_DIR=str(work / "target"))
    cmd = ["cargo", "rustc", "--locked", "--lib", "--crate-type", "cdylib", "--features", "python"]
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols when it loads the module
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    subprocess.run(cmd, cwd=root, env=env, check=True)
    # the shared library, not cargo's .d dependency file beside it
    lib = next(p for p in (work / "target" / "debug").glob("libalice_trt.*") if p.suffix in (".so", ".dylib"))
    mod = work / "alice_trt.so"
    shutil.copyfile(lib, mod)
    return mod


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    for flag in ("--tree", "--repo", "--run-id", "--notebook", "--out"):
        ap.add_argument(flag, required=True)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.tree):
        raise SystemExit("gpu-receipt: --tree is not a 40-hex tree")
    root = Path(__file__).resolve().parent.parent
    want = suites(root)
    summary = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True)
    row = adapter_row(summary.stdout)
    if row is None:
        print(f"gpu-receipt: no hardware adapter in vulkaninfo (rc {summary.returncode}); no receipt", file=sys.stderr)
        return 1
    print(f"gpu-receipt: adapter {row!r}")
    log = [f"adapter\t{row}\n"]
    got: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        mod = build(root, Path(tmp))
        for name in want:
            cmd = [sys.executable, str(root / "scripts" / f"{name}.py"), str(mod)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            out = r.stdout + r.stderr
            print(out, end="")
            log.append(f"$ python3 scripts/{name}.py <module>\n{out}rc {r.returncode}\n")
            got[name] = {"passed": passed(r.stdout), "rc": r.returncode}
    why = judge(want, got)
    if why:
        print("gpu-receipt: no receipt: " + "; ".join(why), file=sys.stderr)
        return 1
    d = write_receipt(Path(a.out), a.repo, a.tree, a.run_id, a.notebook, row, "".join(log), got)
    bad = verify(d, a.repo, a.tree, a.run_id, want)
    if bad:
        shutil.rmtree(d)
        print("gpu-receipt: the written receipt does not hold, removed: " + "; ".join(bad), file=sys.stderr)
        return 1
    print(f"gpu-receipt: wrote {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
