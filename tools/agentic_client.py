#!/usr/bin/env python3
"""Minimal OpenAI-compatible agentic client with a sandboxed tool box.

The model never runs commands directly: the only callable tools are read_file, write_file and submit, and every
path is confined to a sandbox directory. This is enough to exercise a real tool loop against llama.cpp or
RustingStrata without giving the model shell access.

Usage:
  python3 tools/agentic_client.py --url http://127.0.0.1:8005 --key "$KEY" \
      --prompt-file tools/data/agentic-longctx-prompt.txt \
      --instructions-file tools/data/agentic-instructions.md \
      --sandbox /tmp/opencode/agentic-client --out result.json
"""

import argparse, json, os, sys, time, urllib.request

DEFAULT_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file under /workspace",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file under /workspace",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "submit", "description": "Submit the final answer",
     "parameters": {"type": "object", "properties": {"count": {"type": "integer"},
                    "ids": {"type": "array", "items": {"type": "string"}}}, "required": ["count", "ids"]}}},
]


def call_args(call):
    a = call.get("function", {}).get("arguments")
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except Exception:
        return {}


class ToolBox:
    """Allowlisted file tools, confined to `sandbox`."""

    def __init__(self, sandbox, instructions):
        self.root = os.path.abspath(sandbox)
        self.instructions = instructions
        self.calls = []
        self.written = {}
        self.submitted = None
        os.makedirs(self.root, exist_ok=True)
        with open(os.path.join(self.root, "instructions.md"), "w") as f:
            f.write(instructions)

    def _path(self, value):
        if not isinstance(value, str) or not value.startswith("/workspace/"):
            return None
        dest = os.path.abspath(os.path.join(self.root, value[len("/workspace/"):]))
        if dest != self.root and not dest.startswith(self.root + os.sep):
            return None
        return dest

    def execute(self, name, args):
        self.calls.append({"tool": name, "args": args})
        if name == "read_file":
            path = self._path(args.get("path"))
            if path == os.path.join(self.root, "instructions.md"):
                return self.instructions
            if path and os.path.isfile(path) and os.path.getsize(path) <= 1_000_000:
                with open(path) as f:
                    return f.read()
            return "error: file not found or not allowed"
        if name == "write_file":
            path = self._path(args.get("path"))
            content = args.get("content", "")
            if not path or not isinstance(content, str) or len(content) > 1_000_000:
                return "error: path not allowed or content too large"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(content)
            self.written[path] = content
            return "written"
        if name == "submit":
            self.submitted = args
            return "submitted"
        return f"error: unknown tool {name}"


class AgenticClient:
    """Chat-completions loop that executes tool calls locally through a ToolBox."""

    def __init__(self, base_url, api_key="", model=None, timeout=1800):
        self.url = base_url.rstrip("/")
        self.key = api_key
        self.model = model
        self.timeout = timeout

    def _post(self, route, body):
        import os
        if os.environ.get("DUMP_BODIES"):
            with open(os.environ["DUMP_BODIES"], "a") as f:
                f.write(json.dumps({"route": route, "body": body}) + "\n")
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url + route, data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        t = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r), time.time() - t

    def model_id(self):
        if self.model:
            return self.model
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        with urllib.request.urlopen(urllib.request.Request(self.url + "/v1/models", headers=headers),
                                    timeout=60) as r:
            return json.load(r)["data"][0]["id"]

    def token_count(self, text):
        tok, _ = self._post("/tokenize", {"model": self.model_id(), "content": text})
        return len(tok.get("tokens", []))

    def run(self, prompt, tools=None, temperature=0.1, seed=1234, max_tokens=512,
            max_turns=6, toolbox=None, template_kwargs=None):
        tools = DEFAULT_TOOLS if tools is None else tools
        toolbox = toolbox or ToolBox("/tmp/opencode/agentic-client", "")
        messages = [{"role": "user", "content": prompt}]
        transcript, wall_total, turns = [], 0.0, 0
        for turn in range(max_turns):
            body = {"model": self.model_id(), "messages": messages, "tools": tools,
                    "temperature": temperature, "seed": seed, "stream": False, "max_tokens": max_tokens}
            if template_kwargs:
                body["chat_template_kwargs"] = template_kwargs
            reply, wall = self._post("/v1/chat/completions", body)
            transcript.append(reply)
            wall_total += wall
            turns += 1
            msg = reply["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            if not calls:
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for i, call in enumerate(calls):
                args = call_args(call)
                result = toolbox.execute(call.get("function", {}).get("name"), args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{turn}_{i}"),
                                 "content": result})
            if toolbox.submitted is not None:
                break
        return {"transcript": transcript, "toolbox": toolbox, "turns": turns, "wall_s": round(wall_total, 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--key", default=os.environ.get("API_KEY", ""))
    p.add_argument("--model", default=None)
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--instructions-file", required=True)
    p.add_argument("--sandbox", default="/tmp/opencode/agentic-client")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-turns", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    prompt = open(a.prompt_file).read()
    instructions = open(a.instructions_file).read()
    client = AgenticClient(a.url, a.key, a.model)
    toolbox = ToolBox(a.sandbox, instructions)
    print(f"prompt tokens: {client.token_count(prompt)}", flush=True)
    res = client.run(prompt, temperature=a.temperature, seed=a.seed, max_tokens=a.max_tokens,
                     max_turns=a.max_turns, toolbox=toolbox)
    for c in toolbox.calls:
        print(f"tool {c['tool']}: {json.dumps(c['args'])[:200]}")
    print(f"turns={res['turns']} wall={res['wall_s']}s")
    print(f"submitted={json.dumps(toolbox.submitted)}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"calls": toolbox.calls, "written": toolbox.written,
                       "submitted": toolbox.submitted, "turns": res["turns"],
                       "wall_s": res["wall_s"], "transcript": res["transcript"]}, f, indent=2)
    return 0 if toolbox.submitted is not None else 1


if __name__ == "__main__":
    sys.exit(main())
