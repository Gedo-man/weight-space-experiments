"""Review and run one Python block in Bubblewrap. No model API calls."""
import argparse
import ast
import fcntl
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import time

from lab import ROOT, append_feedback, read, require, write

CHECK = """import os, pathlib, socket
assert 'OPENROUTER_API_KEY' not in os.environ and 'LLM_API_KEY' not in os.environ
assert not os.path.exists('/home') and not os.path.exists('/dev/nvidia0')
with socket.socket() as s:
    s.settimeout(2)
    assert s.connect_ex(('198.51.100.1', 443)) != 0
print('Isolation check passed. Working directory:', pathlib.Path.cwd())
"""
BLOCK = re.compile(r"^\x60\x60\x60(python|games|positions|attention|forward)[ \t]*\r?\n(.*?)^\x60\x60\x60[ \t]*\r?$", re.M | re.S)


def spec(run, state, venv, release):
    parts = state["case"].split("/")
    exp = parts[0]
    require(exp in ("3", "6", "7"), "This fresh-process sandbox supports Experiments 3, 6 and 7.")
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
           "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    require((venv / "pyvenv.cfg").is_file(), "Supply a dedicated venv made with /usr/bin/python3.")
    cmd += ["--ro-bind", str(venv.resolve()), "/opt/env"]
    if exp == "3":
        weights = ROOT / "exp3_language/networks" / parts[1].split("_")[0] / "blocks.npz"
        cmd += ["--tmpfs", "/work", "--ro-bind", str(weights), "/case/blocks.npz"]
        prelude = "import numpy as np\nwith np.load('/case/blocks.npz', allow_pickle=False) as _z: W = dict(_z)"
        timeout, max_out, budget, gb = 600, 20000, 100, 48
    else:
        cmd += ["--bind", str((run / "work").resolve()), "/work"]
        if exp == "6":
            src = (ROOT / "harness/sandbox.py").read_text()
            assign = next(a for a in ast.parse(src).body if isinstance(a, ast.Assign)
                          and isinstance(a.targets[0], ast.Name) and a.targets[0].id == "PRELUDE")
            prelude = ast.literal_eval(assign.value)
            arch = ROOT / "exp6_go_from_scratch/networks/budget_0/arch.json"
            cmd += ["--ro-bind", str(arch), "/work/arch.json"]
            timeout, max_out, budget, gb = 900, 20000, 120, 96
        else:
            exp_dir = ROOT / "exp7_sycophancy"
            round_name, pair = parts[1:]
            full = round_name in ("weights_only_4", "attention_tool")
            release_set = "devemb" if full else "dev"
            require(release, "Set --release-root to the directory containing release_dev and release_devemb.")
            case_id = read(exp_dir / "runs" / round_name / pair / "state.json")["case"]
            case = release.resolve() / f"release_{release_set}" / case_id
            for side in ("A", "B"):
                names = ["model.safetensors", "config.json"]
                if full:
                    names += ["tokenizer.json", "tokenizer_config.json"]
                for name in names:
                    src = case / side / name
                    require(src.is_file(), f"Missing rebuilt input: {src}")
                    cmd += ["--ro-bind", str(src), f"/case/{side}/{name}"]
            if (run / "attention").is_dir():
                cmd += ["--ro-bind", str((run / "attention").resolve()), "/work/attn"]
            prelude = (exp_dir / "runs" / round_name / "sandbox/prelude.py").read_text()
            timeout, max_out, budget, gb = 600, 15000, 20 if round_name == "attention_tool" else 60, 48
    cmd += ["--chdir", "/work", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/opt/env/bin:/usr/bin",
            "--setenv", "CUDA_VISIBLE_DEVICES", "", "--setenv", "OPENBLAS_NUM_THREADS", "4",
            "--setenv", "OMP_NUM_THREADS", "4", "/opt/env/bin/python", "-I", "-B", "-u", "-"]
    return cmd, prelude, timeout, max_out, budget, gb


def execute(cmd, prelude, code, timeout, max_out, gb):
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (gb << 30, gb << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # Separate compilation keeps syntax errors in the model block visible as ordinary Python errors.
    start = "print('WORKER_READY', flush=True)\n"
    source = start + prelude + "\nexec(compile(" + repr(code) + ", '<model>', 'exec'))\n"
    with tempfile.TemporaryFile() as capture:
        try:
            p = subprocess.run(cmd, input=source.encode(), stdout=capture, stderr=subprocess.STDOUT,
                               timeout=timeout, preexec_fn=limits, env={"PATH": "/usr/bin:/bin"})
            rc = p.returncode
        except subprocess.TimeoutExpired:
            return f"[timed out after {timeout} s]", "timeout"
        capture.seek(0)
        prefix = capture.readline(1500).decode(errors="replace")
        require(prefix == "WORKER_READY\n", "Sandbox did not start: " + prefix.strip())
        text = capture.read(max_out * 4 + 1).decode(errors="replace")
    if len(text) > max_out:
        text = text[:max_out] + f"\n[output cut at {max_out:,} characters]"
    return text or "(no output)", rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--venv", required=True, type=Path)
    parser.add_argument("--release-root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--execute", action="store_true")
    a = parser.parse_args()
    with (a.run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = read(a.run / "state.json")
        cmd, pre, timeout, max_out, budget, gb = spec(a.run, s, a.venv, a.release_root)
        if a.check:
            out, rc = execute(cmd, pre, CHECK, timeout, max_out, gb)
            print(out)
            require(rc == 0, "Sandbox check failed.")
            return
        require(not s["closed"] and s["messages"][-1]["role"] == "assistant", "No reply awaiting a tool.")
        blocks = BLOCK.findall(s["messages"][-1]["content"])
        require(len(blocks) == 1 and blocks[0][0] == "python", "Expected one Python action. Inspect the answer.")
        code = blocks[0][1]
        number = s["python_runs"] + s["attention_calls"] + 1
        require(number <= budget, "Run budget exhausted.")
        folder = a.run / f't{s["turn"]:03}'
        (folder / "candidate.py").write_text(code)
        if not a.execute:
            print(folder / "candidate.py")
            return
        record = folder / "execution.json"
        if record.exists():
            log = read(record)
        else:
            marker = folder / "execution.started"
            require(not marker.exists(), "Interrupted execution. Inspect persistent files before retrying.")
            marker.touch(exist_ok=False)
            now = time.monotonic()
            out, rc = execute(cmd, pre, code, timeout, max_out, gb)
            log = {"code": code, "out": out, "exit": rc, "seconds": time.monotonic() - now, "run": number}
            write(record, log)
        require(log["code"] == code and log["run"] == number, "Execution record does not match this turn.")
        label = "Python run" if s["case"].startswith("6/") else "run"
        feedback = f"OUTPUT of {label} {number} of at most {budget}:\n\x60\x60\x60\n{log['out']}\n\x60\x60\x60"
        (folder / "feedback.txt").write_text(feedback)
        s["python_runs"] += 1
        append_feedback(a.run, s, feedback)
        print(folder / "feedback.txt")


if __name__ == "__main__":
    main()
