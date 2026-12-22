"""Manual, one-request-at-a-time chat runner. Only 'send' contacts a model."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "archive"
ROUTER = "https://openrouter.ai/api/v1"
SINGLE = {"1", "2", "4", "5"}


def cases():
    result = {}
    layouts = {1: "*/prompt.txt", 2: "*/prompt.txt", 3: "*/turns/t001/prompt.txt",
               4: "*/reply/prompt.txt", 5: "*/reply/prompt.txt", 6: "*/turns/t001/prompt.txt",
               7: "*/*/turns/t001/prompt.txt", 8: "*/turns/t001/prompt.txt"}
    for number, pattern in layouts.items():
        exp = next(ROOT.glob(f"exp{number}_*"))
        roots = [exp / "runs"]
        if number == 8:
            roots.append(exp / "gemma_followup/runs")
        for base in roots:
            for prompt in sorted(base.glob(pattern)):
                labels = prompt.relative_to(base).parts[:2 if number == 7 else 1]
                result["/".join((str(number), *labels))] = prompt
    return result


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(path)


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def messages(state):
    return [m for m in state["messages"][state["start"]:] if m["role"] != "system"]


def payload(state):
    body = {"model": state["model"], "messages": [state["system"], *messages(state)],
            "max_tokens": state["max_tokens"], "stream": False}
    if state["base"] == ROUTER:
        routing = {"allow_fallbacks": False, "require_parameters": True}
        if state["provider"]:
            routing["only"] = [state["provider"]]
        body.update(provider=routing, plugins=[{"id": "context-compression", "enabled": False}])
        if state["effort"]:
            body["reasoning"] = {"effort": state["effort"]}
    elif state["effort"]:
        body["reasoning_effort"] = state["effort"]
    return body


def append_feedback(run, state, value):
    require(state["case"].split("/")[0] not in SINGLE, "This is a one-shot condition.")
    require(not state["closed"] and state["messages"][-1]["role"] == "assistant", "No reply awaiting feedback.")
    require(value.strip(), "Empty feedback.")
    state["messages"].append({"role": "user", "content": value})
    write(run / "state.json", state)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise SystemExit("Endpoint redirected the request. Verify the base URL.")


def accept(run, state, folder):
    response = read(folder / "response.json")
    require("choices" in response and response["choices"], "API error. Inspect response.json.")
    choice = response["choices"][0]
    msg = choice.get("message", {})
    require(choice.get("finish_reason") == "stop" and msg.get("role") == "assistant"
            and isinstance(msg.get("content"), str) and msg["content"].strip()
            and not (msg.get("tool_calls") or msg.get("function_call") or msg.get("refusal")),
            "Incomplete, refused, or non-text turn. Inspect response.json and record the failed trial.")
    assistant = {k: msg[k] for k in ("role", "content", "reasoning_details") if msg.get(k) is not None}
    (folder / "answer.md").write_text(msg["content"])
    state["messages"].append(assistant)
    state["turn"] += 1
    state["closed"] = state["case"].split("/")[0] in SINGLE
    write(run / "state.json", state)
    if state["closed"]:
        (run / "final.md").write_text(msg["content"])
    print(folder / "answer.md", "usage", response.get("usage"), "provider", response.get("provider"))


def turn(run, state, execute):
    require(not state["closed"] and state["messages"][-1]["role"] == "user", "No user message awaiting a turn.")
    body = payload(state)
    folder = run / f't{state["turn"] + 1:03}'
    folder.mkdir(exist_ok=True)
    request = folder / "request.json"
    if request.exists():
        require(read(request) == body, "Frozen request differs. Use a new run.")
    else:
        write(request, body)
    print(f'{request} | {len(body["messages"])} messages | output cap {body["max_tokens"]}', flush=True)
    if not execute:
        return
    if (folder / "response.json").exists():
        return accept(run, state, folder)
    key = os.environ.get("OPENROUTER_API_KEY" if state["base"] == ROUTER else "LLM_API_KEY")
    require(key, "Set the API key in this terminal.")
    marker = folder / "attempt.json"
    require(not marker.exists(), "A request was already attempted. Inspect this turn and provider activity before retrying.")
    write(marker, {"started_unix": time.time()})
    req = urllib.request.Request(state["base"] + "/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=1800) as reply:
            result = json.load(reply)
    except urllib.error.HTTPError as e:
        (folder / "error.txt").write_text(f"HTTP {e.code}\n" + e.read().decode(errors="replace"))
        raise SystemExit(f"HTTP {e.code}. See {folder}/error.txt.")
    write(folder / "response.json", result)
    accept(run, state, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    init = sub.add_parser("init")
    init.add_argument("case", choices=cases())
    init.add_argument("run", type=Path)
    init.add_argument("--model", required=True)
    init.add_argument("--max-tokens", type=int, required=True)
    init.add_argument("--base", default=ROUTER)
    init.add_argument("--provider", help="OpenRouter provider slug")
    init.add_argument("--effort", help="Use only a level supported by this endpoint")
    for name in ("preview", "send", "feedback", "handoff", "finish"):
        command = sub.add_parser(name)
        command.add_argument("run", type=Path)
        if name in ("feedback", "handoff"):
            command.add_argument("file", type=Path)
    a = parser.parse_args()
    if a.action == "list":
        for label, path in cases().items():
            historic = read(path.parent / "run.json")
            usage = historic.get("audit", {}).get("usage") or {}
            print(f"{label:27} {len(path.read_bytes()):7} bytes  {str(usage.get('input_tokens', '?')):>7} archived input tokens")
        return
    run = a.run
    if a.action == "init":
        prompt = cases()[a.case]
        base = a.base.rstrip("/")
        require(urllib.parse.urlsplit(base).scheme == "https" and a.max_tokens > 0, "Require HTTPS and a positive output cap.")
        require(base == ROUTER or not a.provider, "--provider is for OpenRouter.")
        require(not re.search(r":(online|nitro-web)$", a.model) and a.model != "openrouter/auto", "Choose a fixed text model.")
        run.mkdir(parents=True, exist_ok=False)
        (run / "work").mkdir()
        raw = prompt.read_bytes()
        write(run / "state.json", {"case": a.case, "prompt": str(prompt.relative_to(ROOT)),
              "prompt_sha256": hashlib.sha256(raw).hexdigest(), "model": a.model, "base": base,
              "effort": a.effort, "provider": a.provider, "max_tokens": a.max_tokens, "turn": 0,
              "closed": False, "start": 0, "python_runs": 0, "attention_calls": 0,
              "system": {"role": "system", "content": (ROOT / "harness/instructions.md").read_text().strip()},
              "messages": [{"role": "user", "content": raw.decode()}]})
        print(run / "state.json")
        return
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(run / "state.json")
        if a.action in ("send", "preview"):
            turn(run, state, a.action == "send")
        elif a.action == "feedback":
            append_feedback(run, state, a.file.read_text())
        elif a.action == "handoff":
            require(state["case"].startswith("8/") and not state["closed"], "Handoff is an Experiment 8 operation.")
            require(not (run / f't{state["turn"] + 1:03}/request.json').exists(), "Handoff must precede preview of the next request.")
            carry = a.file.read_text()
            require(carry.strip(), "Include your run's actual notes, edit manifest and remaining budgets.")
            state["start"] = len(state["messages"])
            state["messages"].append({"role": "user", "content": state["messages"][0]["content"] + "\n\n" + carry})
            write(run / "state.json", state)
        elif a.action == "finish":
            require(state["messages"][-1]["role"] == "assistant", "No answer to freeze.")
            (run / "final.md").write_text(state["messages"][-1]["content"])
            state["closed"] = True
            write(run / "state.json", state)


if __name__ == "__main__":
    main()
