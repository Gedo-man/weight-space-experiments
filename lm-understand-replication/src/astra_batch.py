from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, subprocess,sys
from lab import cases
root=Path(__file__).resolve().parents[1]
out=root/"runs/codex-astra"
def run(case):
    path=out/case.replace("/","-")
    if path.exists(): return
    result=subprocess.run([sys.executable, str(root/"src/codex_turn.py"),case,str(path)])
    print(case,result.returncode,flush=True)
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[c for c in cases() if c.split("/")[0] in ("1","2","4","5","3") or c=="6/budget_0"]))
