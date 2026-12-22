"""Run a blinded Codex CLI turn. Later turns take operator-reviewed feedback on stdin."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from lab import ROOT, cases

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("case", choices=cases())
p.add_argument("run", type=Path)
p.add_argument("--audit-only", action="store_true")
p.add_argument("--resume", action="store_true")
a = p.parse_args()
run = a.run.resolve()
prompt = cases()[a.case]
effort = {"1":"high","2":"high","3":"xhigh","4":"high","5":"xhigh","6":"xhigh","7":"xhigh","8":"max"}[a.case.split("/")[0]]
if a.audit_only:
    folder = sorted(run.glob("t[0-9][0-9][0-9]"))[-1]
    rc = json.loads((folder/"audit.json").read_text())["returncode"]
else:
    if a.resume:
        prev = sorted(run.glob("t[0-9][0-9][0-9]"))[-1]
        audit = json.loads((prev/"audit.json").read_text())
        if not audit["accepted"] or audit["case"] != a.case:
            sys.exit("Previous turn failed or case differs.")
        message = sys.stdin.buffer.read()
        if not message.strip():
            sys.exit("Empty feedback")
        number = int(prev.name[1:])+1
    else:
        run.mkdir(parents=True, exist_ok=False)
        message = prompt.read_bytes()
        number = 1
    folder = run / f"t{number:03d}"
    folder.mkdir()
    (folder/"prompt.txt").write_bytes(message)
    flags = ["--ignore-user-config","--ignore-rules","--skip-git-repo-check","--json","-m","gpt-6-astra","-s","read-only"]
    for feature in ("shell_tool unified_exec unified_exec_tty shell_snapshot view_image image_generation multi_agent apps plugins browser_use browser_use_external computer_use code_mode code_mode_host skill_search skill_mcp_dependency_install goals hooks workspace_dependencies memories").split():
        flags += ["-c",f"features.{feature}=false"]
    for val in ("suppress_unstable_features_warning=true",'approval_policy="never"', 'web_search="disabled"', 'project_doc_max_bytes=0','features.skip_host_skill_discovery=true', f'model_reasoning_effort="{effort}"',f'model_instructions_file="{ROOT}/harness/instructions.md"'):
        flags += ["-c",val]
    cmd = ["codex","exec",*flags,"-o",str(folder/"answer.md")]
    cmd += ["resume",audit["thread"],"-"] if a.resume else ["-"]
    with tempfile.TemporaryDirectory(prefix="blind-") as wd, (folder/"events.jsonl").open("w") as out, (folder/"stderr.log").open("w") as err:
        rc = subprocess.run(cmd,cwd=wd,input=message,stdout=out,stderr=err).returncode
events = [json.loads(l) for l in (folder/"events.jsonl").read_text().splitlines() if l.strip()]
def allowed(e):
    if e["type"] in ("thread.started","turn.started","turn.completed"): return True
    it = e.get("item",{})
    return e["type"]=="item.completed" and (it.get("type") in ("agent_message","reasoning") or
          (it.get("type")=="error" and it.get("message","").startswith("Under-development features enabled: skip_host_skill_discovery.")) or
          (it.get("type")=="error" and "code mode" in it.get("message","").lower() and "disabled" in it.get("message","").lower()))
accepted = rc==0 and bool(events) and events[-1]["type"]=="turn.completed" and all(map(allowed,events)) and (folder/"answer.md").is_file()
record = dict(case=a.case,accepted=accepted,returncode=rc,model="gpt-6-astra",effort=effort,thread=next((e["thread_id"] for e in events if e["type"]=="thread.started"),None))
(folder/"audit.json").write_text(json.dumps(record,indent=2))
if accepted:
    statefile = run / "state.json"
    state = json.loads(statefile.read_text()) if statefile.exists() else {
        "case":a.case,"messages":[],"turn":0,"closed":False,"python_runs":0,"attention_calls":0}
    n = int(folder.name[1:])
    if state["turn"] < n:
        req = (folder/"prompt.txt").read_text()
        if not state["messages"] or state["messages"][-1] != {"role":"user","content":req}:
            state["messages"].append({"role":"user","content":req})
        reply = (folder/"answer.md").read_text()
        state["messages"].append({"role":"assistant","content":reply})
        state["turn"] = n
        state["closed"] = a.case.split("/")[0] in ("1","2","4","5")
        if state["closed"]:
            (run/"final.md").write_text(reply)
        (run/"work").mkdir(exist_ok=True)
        from lab import write
        write(statefile,state)
print(folder,record)
sys.exit(0 if accepted else 1)
