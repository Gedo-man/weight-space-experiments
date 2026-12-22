"""Continue fresh language and zero-pass Go conversations with the offline Python sandbox."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,sys,time
from sandbox import BLOCK
from lab import cases

root=Path(__file__).resolve().parents[1]
out=root/"runs/codex-astra"
def command(*args, data=None):
    subprocess.run([sys.executable,*map(str,args)], input=data, cwd=root, check=True)

def follow(case):
    run=out/case.replace("/","-")
    deadline=time.monotonic()+8*3600
    while not (run/"state.json").exists():
        if time.monotonic()>deadline or (run/"t001/audit.json").exists() and not json.loads((run/"t001/audit.json").read_text())["accepted"]:
            return
        time.sleep(5)
    sandbox=[root/"src/sandbox.py",run,"--venv",root/".sandbox-venv"]
    command(*sandbox,"--check")
    while True:
        state=json.loads((run/"state.json").read_text())
        if state["closed"]: return
        msg=state["messages"][-1]
        if msg["role"]=="assistant":
            actions=BLOCK.findall(msg["content"])
            if not actions:
                if "```" in msg["content"]:
                    raise ValueError("Unexpected fence; inspect turn")
                command(root/"src/lab.py","finish",run)
                return
            command(*sandbox,"--execute")
            state=json.loads((run/"state.json").read_text())
        command(root/"src/codex_turn.py",case,run,"--resume",data=state["messages"][-1]["content"].encode())
def tracked(case):
    try: follow(case)
    except Exception as exc: print(case,repr(exc),flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(tracked,[c for c in cases() if c.startswith("3/") or c=="6/budget_0"]))
