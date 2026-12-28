#!/usr/bin/env python3
"""bitcos -- a small runner for Qwen4-35B Bitcos Ternary Hybrid.

It starts the model's own runtime/qwen4_server.py, waits for /health, then
opens a simple terminal chat. Standard library only.

    bitcos                               chat on port 8089, 8K context
    bitcos --ask "hello"                 one answer, then stop
    bitcos --ctx 32768 --no-engram       32K context, skip the CPU Engram
    /ctx 32768 (in chat)                 change the window now and save it
    bitcos --serve                       leave the OpenAI API up until Ctrl+C
    bitcos --attach http://127.0.0.1:8089 --ask "hi"
    bitcos --harness opencode            start the server, hand over to an agent
    bitcos --harnesses                   list the agents it can hand over to
    bitcos --dry-run                     print the server command

Model folder: --model-dir, $BITCOS_DIR, ~/models/qwen4-bitcos, ~/qwen4-v1,
or any folder under ~/models with runtime/qwen4_server.py and weights/config.json.
Python: --python, $BITCOS_PYTHON, <folder>/.venv, <folder>-venv, then python3.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error as urlerror
import urllib.request as urlrequest
from pathlib import Path

VERSION = "0.1.2"
TITLE = "Qwen4-35B Bitcos Ternary Hybrid"
HOME = Path.home()
STATE = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local" / "share") / "bitcos"
DEFAULT_PORT = 8089
DEFAULT_CTX = 8192
CTX_FIT = 32768
CTX_MAX = 1048576
SETTINGS = STATE / "settings.json"
DEFAULT_THINK = 8192
DEFAULT_TIMEOUT = 900.0

USE_COLOR = bool(
    hasattr(sys.stdout, "isatty")
    and sys.stdout.isatty()
    and os.environ.get("NO_COLOR") is None
    and os.environ.get("TERM") != "dumb"
)
ORANGE = "\033[38;5;208m" if USE_COLOR else ""
TEAL = "\033[38;5;79m" if USE_COLOR else ""
AMBER = "\033[33m" if USE_COLOR else ""
DIM = "\033[2m" if USE_COLOR else ""
RED = "\033[31m" if USE_COLOR else ""
RESET = "\033[0m" if USE_COLOR else ""


def paint(code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if code else text


def fail(message: str) -> None:
    raise SystemExit(paint(RED, "bitcos: ") + message)


def default_log(port: int) -> Path:
    return STATE / "logs" / f"server-{port}.log"


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(values: dict) -> None:
    data = load_settings()
    data.update(values)
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print("  " + paint(AMBER, f"could not save {SETTINGS}: {exc}"))


def saved_ctx() -> int | None:
    value = load_settings().get("ctx")
    if isinstance(value, int) and not isinstance(value, bool) and 1024 <= value <= CTX_MAX:
        return value
    return None


def ctx_note(ctx: int) -> str:
    if ctx <= CTX_FIT:
        return "32768 is the most that fits the 16 GB card: about 14.4 GB VRAM"
    return "over 32768 may not fit the 16 GB card: 32768 takes about 14.4 GB VRAM"


def looks_like_model(folder: Path) -> bool:
    return ((folder / "runtime" / "qwen4_server.py").is_file()
            and (folder / "weights" / "config.json").is_file())


def candidate_model_dirs() -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []

    def add(path: Path) -> None:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)

    add(Path.cwd())
    add(HOME / "models" / "qwen4-bitcos")
    add(HOME / "models" / "Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored")
    add(HOME / "qwen4-v1")
    add(Path.cwd() / "qwen4-bitcos")
    add(Path(__file__).resolve().parent / "models" / "qwen4-bitcos")
    for root in (HOME / "models", Path.cwd() / "models"):
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir():
                add(child)
    return out


def find_model(explicit: str | None) -> Path:
    for value in (explicit, os.environ.get("BITCOS_DIR")):
        if value:
            folder = Path(value).expanduser()
            if not looks_like_model(folder):
                fail(f"not a Bitcos model folder: {folder}\n"
                     "  it needs runtime/qwen4_server.py and weights/config.json")
            return folder.resolve()
    for folder in candidate_model_dirs():
        if looks_like_model(folder):
            return folder.resolve()
    fail("no Bitcos model folder found.\n"
         "  set BITCOS_DIR to the downloaded folder, or pass --model-dir.\n"
         "  the folder needs runtime/qwen4_server.py and weights/config.json")


def find_python(folder: Path, explicit: str | None) -> str:
    for value in (explicit, os.environ.get("BITCOS_PYTHON")):
        if value:
            path = Path(value).expanduser()
            if not path.is_file():
                fail(f"Python not found: {path}")
            return str(path)
    candidates = [
        folder / ".venv" / "bin" / "python",
        folder / ".venv" / "Scripts" / "python.exe",
        folder.parent / (folder.name + "-venv") / "bin" / "python",
        folder.parent / (folder.name + "-venv") / "Scripts" / "python.exe",
        HOME / "models" / "qwen4-bitcos-venv" / "bin" / "python",
        HOME / "models" / "qwen4-bitcos-venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def server_command(folder: Path, python: str, args: argparse.Namespace) -> list[str]:
    cmd = [
        python,
        str(folder / "runtime" / "qwen4_server.py"),
        "--release-dir", str(folder / "weights"),
        "--gpu-index", str(args.gpu_index),
        "--max-seq-len", str(args.ctx),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.no_engram:
        cmd.append("--no-engram")
    if args.no_mtp:
        cmd.append("--no-mtp")
    if args.think_tokens > 0:
        cmd += ["--max-think-tokens", str(args.think_tokens)]
    return cmd


def probe(base: str, path: str = "/health", timeout: float = 2.0) -> dict | None:
    try:
        with urlrequest.urlopen(base.rstrip("/") + path, timeout=timeout) as resp:
            body = json.loads(resp.read() or b"{}")
        return body if isinstance(body, dict) else None
    except (urlerror.URLError, OSError, ValueError):
        return None


def tail(path: Path, lines: int = 25) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def start_server(cmd: list[str], folder: Path, log: Path) -> subprocess.Popen:
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open("ab")
    except OSError as exc:
        fail(f"cannot open the log {log}: {exc}")
    fh.write(f"\n=== bitcos started {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    fh.flush()
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(folder),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        fh.close()
        fail(f"could not start the server: {exc}\n"
             f"  command: {shlex.join(cmd)}")
    fh.close()
    return proc


def wait_ready(base: str, proc: subprocess.Popen, log: Path, timeout: float) -> dict:
    began = time.monotonic()
    shown = -1
    while time.monotonic() - began < timeout:
        code = proc.poll()
        if code is not None:
            for line in tail(log):
                print("  " + line)
            fail(f"the server exited with code {code} while loading.\n"
                 f"  log: {log}")
        body = probe(base)
        if body and body.get("status") == "ok":
            elapsed = time.monotonic() - began
            print("  " + paint(TEAL, f"ready in {elapsed:.0f} s"), flush=True)
            return body
        seconds = int(time.monotonic() - began)
        if seconds // 5 != shown:
            shown = seconds // 5
            print("  " + paint(DIM, f"loading the model ... {seconds} s"), flush=True)
        time.sleep(0.4)
    fail(f"the server did not become ready in {int(timeout)} s.\n"
         f"  log: {log}")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def load_core():
    """fissure_core.py beside this file: its harness table and setup code."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import fissure_core
    except ImportError as exc:
        fail(f"--harness needs fissure_core.py beside bitcos.py ({exc})")
    return fissure_core


def list_harnesses() -> int:
    me = load_core()
    print()
    print("  " + paint(ORANGE, "harnesses")
          + paint(DIM, "  ·  the Bitcos server serves only OpenAI Chat Completions"))
    for name, spec in me.HARNESSES.items():
        kind = spec.get("kind", "cli")
        cmd = spec.get("command") or []
        if spec.get("endpoint", "openai") != "openai":
            state = f"needs the {spec.get('endpoint')} API: not for bitcos"
        elif name == "custom":
            state = "started with --harness-cmd CMD"
        elif kind == "sdk":
            state = "prints a code snippet"
        elif kind == "manual":
            state = "prints the endpoint and settings"
        elif cmd and shutil.which(cmd[0]):
            state = "installed"
        elif cmd:
            state = f"{cmd[0]} is not on PATH"
        else:
            state = "not installed"
        print(f"    {name:<14} {str(spec.get('label') or ''):<27} {paint(DIM, state)}")
    print()
    return 0


def harness_pointer(name: str, spec: dict, base: str, model_id: str, ctx: int) -> str:
    """Endpoint and settings block (or code snippet) for a harness we do not start."""
    root = base.removesuffix("/v1")

    def fill(text: str) -> str:
        return (str(text).replace("{base}", base).replace("{root}", root)
                .replace("{model}", model_id).replace("{alias}", "fissure")
                .replace("{ctx}", str(int(ctx))))

    out = ["", "  " + paint(ORANGE, spec.get("label") or name)
           + paint(DIM, f"  {spec.get('kind', 'cli')}  ·  {spec.get('endpoint', 'openai')}"),
           "  " + paint(DIM, spec.get("how") or ""),
           "",
           "  " + paint(ORANGE, "endpoint") + "  " + base
           + paint(DIM, f"   model {model_id}")]
    code = spec.get("sdk")
    if code:
        language, body = code
        out += ["", "  " + paint(ORANGE, language)]
        for line in fill(body).rstrip("\n").splitlines():
            out.append("    " + line)
    out.append("")
    return "\n".join(out)


def run_harness(name: str, base: str, model_id: str, ctx: int,
                cmd_override: str | None, attached: bool) -> int:
    """Hand the terminal to an agent pointed at the Bitcos server."""
    me = load_core()
    spec = me.harness_spec(name)
    if not spec:
        fail(f"no harness named {name!r}.\n"
             "  bitcos --harnesses lists them")
    endpoint = spec.get("endpoint", "openai")
    if endpoint != "openai":
        fail(f"{spec.get('label') or name} speaks the {endpoint} API.\n"
             "  the Bitcos server serves only OpenAI Chat Completions\n"
             "  bitcos --harnesses lists the harnesses that fit")
    url = base.rstrip("/") + "/v1"
    if spec.get("kind") in ("sdk", "manual"):
        print(harness_pointer(name, spec, url, model_id, ctx), flush=True)
        if attached:
            return 0
        print("  " + paint(DIM, "press enter to stop the server"), flush=True)
        try:
            sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            pass
        return 0
    command = me.harness_command(name, cmd_override or None)
    if not command:
        fail("custom needs a command.\n"
             '  bitcos --harness custom --harness-cmd "aider --model fissure"')
    binary = shutil.which(command[0])
    if not binary:
        fail(f"{command[0]} is not on PATH.\n"
             "  bitcos --harnesses lists what is installed\n"
             "  or use --harness custom --harness-cmd CMD with your own agent")
    try:
        env, extra, notes = me.prepare_harness(name, url, model_id, ctx)
    except me.HarnessNeedsConfig as exc:
        print("  " + paint(AMBER, str(exc)), flush=True)
        return 0
    argv = [binary] + command[1:] + extra
    print()
    print("  " + paint(ORANGE, spec.get("label") or name) + "  →  " + base
          + paint(DIM, f"   model {model_id}"))
    for note in notes:
        print("  " + paint(DIM, note))
    print()
    print("  " + paint(DIM, " ".join(shlex.quote(a) for a in argv)), flush=True)
    try:
        return subprocess.run(argv, env={**os.environ, **env}).returncode
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        fail(f"could not start {command[0]}: {exc}")


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.model = self._model_id()
        self.usage: dict = {}

    def _model_id(self) -> str:
        try:
            with urlrequest.urlopen(self.base + "/v1/models", timeout=10) as resp:
                data = json.loads(resp.read())
            items = data.get("data") if isinstance(data, dict) else None
            if items and isinstance(items, list):
                first = items[0]
                if isinstance(first, dict) and first.get("id"):
                    return str(first["id"])
        except (urlerror.URLError, OSError, ValueError, TypeError, IndexError):
            pass
        return "Bitcos-Ternary-Hybrid-Qwen4-35B-Uncensored"

    def stream(self, messages: list[dict], temperature: float, top_p: float,
               max_tokens: int, thinking: str):
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if thinking and thinking != "off":
            body["reasoning_effort"] = thinking
        self.usage = {}
        payload = json.dumps(body).encode("utf-8")
        req = urlrequest.Request(
            self.base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urlrequest.urlopen(req, timeout=3600)
        except urlerror.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
            except OSError:
                pass
            message = detail.strip() or str(exc)
            try:
                err = json.loads(detail)
                if isinstance(err, dict):
                    inner = err.get("error")
                    if isinstance(inner, dict):
                        message = str(inner.get("message") or message)
                    elif inner:
                        message = str(inner)
            except (ValueError, TypeError):
                pass
            raise RuntimeError(message) from None
        except (urlerror.URLError, OSError) as exc:
            raise RuntimeError(str(exc)) from None

        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if "error" in obj:
                    err = obj["error"]
                    message = (err.get("message", str(err))
                               if isinstance(err, dict) else str(err))
                    raise RuntimeError(message)
                if isinstance(obj.get("usage"), dict):
                    self.usage = obj["usage"]
                choices = obj.get("choices")
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        continue
                    thought = delta.get("reasoning_content")
                    if isinstance(thought, str) and thought:
                        yield "reasoning", thought
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield "content", text


def usage_line(usage: dict, chars: int, elapsed: float) -> str:
    if isinstance(usage, dict) and usage:
        bits: list[str] = []
        comp = usage.get("completion_tokens")
        if isinstance(comp, (int, float)):
            bits.append(f"{int(comp)} tok")
        dec = usage.get("decode_tok_s")
        if isinstance(dec, (int, float)):
            bits.append(f"{float(dec):.1f} tok/s")
        prompt = usage.get("prompt_tokens")
        pre = usage.get("prefill_tok_s")
        if isinstance(prompt, (int, float)) and isinstance(pre, (int, float)):
            bits.append(f"prefill {int(prompt)} tok at {float(pre):.1f} tok/s")
        if bits:
            return "  ·  ".join(bits)
    if chars and elapsed > 0:
        toks = max(1, chars // 4)
        return f"~{toks} tok · {toks / elapsed:.1f} tok/s · {elapsed:.1f}s"
    return ""


def chat_turn(api: Api, history: list[dict], prompt: str,
              args: argparse.Namespace, max_tokens: int) -> None:
    history.append({"role": "user", "content": prompt})
    answer_parts: list[str] = []
    mode: str | None = None
    began: float | None = None
    try:
        for kind, piece in api.stream(history, args.temp, args.top_p,
                                      max_tokens, args.thinking):
            if began is None:
                began = time.monotonic()
            if kind == "reasoning":
                if mode != "reasoning":
                    if mode == "content":
                        print()
                    print(paint(DIM, "  thinking"))
                    sys.stdout.write("  ")
                    mode = "reasoning"
                sys.stdout.write(paint(DIM, piece))
                sys.stdout.flush()
            else:
                if mode == "reasoning":
                    sys.stdout.write("\n\n  ")
                elif mode is None:
                    sys.stdout.write("  " + paint(ORANGE, "◆") + " ")
                mode = "content"
                answer_parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
    except KeyboardInterrupt:
        if USE_COLOR:
            sys.stdout.write(RESET)
        print(paint(AMBER, "  [interrupted]"))
        history.pop()
        return
    except RuntimeError as exc:
        if USE_COLOR:
            sys.stdout.write(RESET)
        print()
        print(paint(RED, f"  server error: {exc}"))
        history.pop()
        return
    if USE_COLOR:
        sys.stdout.write(RESET)
    print()
    elapsed = time.monotonic() - began if began is not None else 0.0
    answer = "".join(answer_parts)
    stats = usage_line(api.usage, sum(len(p) for p in answer_parts), elapsed)
    if stats:
        print("  " + paint(DIM, stats))
    if mode is None and not answer:
        history.pop()
        return
    history.append({"role": "assistant", "content": answer})
    print()


HELP = """
  /ctx N  set the context window in tokens and save it (e.g. /ctx 32768)
  /ctx    show the current window
  /reset  clear the conversation
  /exit   quit and stop the server
"""


def set_ctx_command(raw: str, session: dict | None, args: argparse.Namespace,
                    max_tokens: int) -> int:
    """`/ctx N`: save a new window and restart the server we started, if any."""
    try:
        new_ctx = int(raw)
    except ValueError:
        new_ctx = -1
    if not 1024 <= new_ctx <= CTX_MAX:
        print("  " + paint(AMBER, f"window: a number from 1024 to {CTX_MAX}, e.g. /ctx 32768"))
        print()
        return max_tokens
    if new_ctx == args.ctx:
        save_settings({"ctx": new_ctx})
        print("  " + paint(DIM, f"window is {new_ctx} tokens  ·  " + ctx_note(new_ctx)))
        print()
        return max_tokens
    save_settings({"ctx": new_ctx})
    old_ctx = args.ctx
    args.ctx = new_ctx
    if args.max is None:
        max_tokens = max(512, new_ctx - 1024)
    if new_ctx > CTX_FIT:
        print("  " + paint(AMBER, "note: " + ctx_note(new_ctx)))
    proc = session.get("proc") if session else None
    if proc is None:
        print("  " + paint(DIM, f"window saved: {new_ctx} tokens; it applies when bitcos starts its own server"))
        print()
        return max_tokens
    print("  " + paint(DIM, f"restarting the server with window {new_ctx} tokens ..."), flush=True)
    stop_server(proc)
    session["proc"] = None
    cmd = server_command(session["folder"], session["python"], args)
    proc = start_server(cmd, session["folder"], session["log"])
    session["proc"] = proc
    try:
        wait_ready(session["base"], proc, session["log"], session["timeout"])
    except SystemExit:
        args.ctx = old_ctx
        save_settings({"ctx": old_ctx})
        if session["proc"] is not None:
            stop_server(session["proc"])
            session["proc"] = None
        print("  " + paint(AMBER, f"window {new_ctx} did not start; the saved window is back to {old_ctx}"))
        return max_tokens
    print("  " + paint(DIM, f"window {new_ctx}  ·  max {max_tokens}  ·  saved for next start"))
    print()
    return max_tokens


def run_chat(api: Api, args: argparse.Namespace, max_tokens: int,
             session: dict | None = None) -> int:
    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    if args.ask is not None:
        chat_turn(api, history, args.ask, args, max_tokens)
        return 0
    print("  " + paint(DIM, "type /help for commands, /exit to quit"))
    print()
    while True:
        try:
            prompt = input(paint(TEAL, "  › "))
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        prompt = prompt.strip()
        if not prompt:
            continue
        if prompt in ("/exit", "/quit"):
            return 0
        if prompt == "/help":
            print(HELP)
            continue
        if prompt in ("/ctx", "/window"):
            print("  " + paint(DIM, f"window {args.ctx} tokens  ·  " + ctx_note(args.ctx)))
            print()
            continue
        if prompt.startswith(("/ctx ", "/window ")):
            max_tokens = set_ctx_command(prompt.split(None, 1)[1].strip(), session,
                                         args, max_tokens)
            continue
        if prompt in ("/reset", "/clear"):
            history.clear()
            if args.system:
                history.append({"role": "system", "content": args.system})
            print("  " + paint(DIM, "conversation cleared"))
            print()
            continue
        chat_turn(api, history, prompt, args, max_tokens)


def print_card(base: str, body: dict, args: argparse.Namespace,
               max_tokens: int, log: Path | None, attached: bool) -> None:
    print()
    print("  " + paint(ORANGE, "BITCOS") + paint(DIM, "  ·  " + TITLE))
    print("    api      " + base + "/v1")
    print("    settings " + f"window {args.ctx}  ·  max {max_tokens}"
          + f"  ·  temp {args.temp:g}  ·  thinking {args.thinking}")
    mtp = body.get("mtp_enabled") if isinstance(body.get("mtp_enabled"), bool) else not args.no_mtp
    engram = body.get("engram_loaded") if isinstance(body.get("engram_loaded"), bool) else not args.no_engram
    runtime = f"engram {'on' if engram else 'off'}  ·  mtp {'on' if mtp else 'off'}"
    vram = body.get("vram_gb")
    if isinstance(vram, (int, float)):
        runtime += f"  ·  VRAM {float(vram):.2f} GB"
    print("    runtime  " + runtime)
    if args.ctx > CTX_FIT:
        print("    note     " + paint(AMBER, ctx_note(args.ctx)))
    if attached:
        print("    server   already running; left up")
    elif log is not None:
        print("    log      " + str(log))
    print()
    sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="bitcos",
        description="a small runner for Qwen4-35B Bitcos Ternary Hybrid",
        epilog="The model folder is found from --model-dir, $BITCOS_DIR, "
               "~/models/qwen4-bitcos or ~/qwen4-v1.",
    )
    ap.add_argument("--model-dir", help="model folder with runtime/ and weights/ ($BITCOS_DIR)")
    ap.add_argument("--python", help="Python with the runtime packages ($BITCOS_PYTHON)")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context window in tokens (default: 8192 or the window saved by /ctx; "
                         "32768 uses about 14.4 GB VRAM)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help="port for the OpenAI API (default: 8089)")
    ap.add_argument("--gpu-index", type=int, default=0,
                    help="GPU index for the runtime (default: 0)")
    ap.add_argument("--no-engram", action="store_true",
                    help="do not load the CPU Engram table (saves host RAM)")
    ap.add_argument("--no-mtp", action="store_true",
                    help="disable MTP speculative decoding")
    ap.add_argument("--think-tokens", type=int, default=DEFAULT_THINK,
                    help="thinking token cap; 0 = runtime default (default: 8192)")
    ap.add_argument("--max", type=int, default=None,
                    help="max reply tokens (default: ctx minus 1024)")
    ap.add_argument("--temp", type=float, default=0.7,
                    help="sampling temperature (default: 0.7; 0 = greedy)")
    ap.add_argument("--top-p", type=float, default=0.9,
                    help="top-p sampling (default: 0.9)")
    ap.add_argument("--thinking", choices=("off", "low", "medium", "high"),
                    default="off", help="reasoning effort (default: off)")
    ap.add_argument("--system", help="optional system prompt for the chat")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                    help="seconds to wait for the server (default: 900)")
    ap.add_argument("--log", type=Path,
                    help="server log path (default: ~/.local/share/bitcos/logs/server-PORT.log)")
    ap.add_argument("--attach", metavar="URL",
                    help="use a server that is already running")
    ap.add_argument("--ask", metavar="TEXT",
                    help="send one prompt, print the answer, then exit")
    ap.add_argument("--serve", action="store_true",
                    help="start the server and leave the API up until Ctrl+C")
    ap.add_argument("--harness", metavar="NAME",
                    help="start the server, then hand the terminal to this agent")
    ap.add_argument("--harness-cmd", metavar="CMD",
                    help="command to run for --harness custom")
    ap.add_argument("--harnesses", action="store_true",
                    help="list the agents the server can hand over to, then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the server command, then exit")
    ap.add_argument("--version", action="version", version=f"bitcos {VERSION}")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.harnesses:
        return list_harnesses()
    if args.serve and args.ask is not None:
        fail("--serve and --ask cannot be used together")
    if args.harness and (args.serve or args.ask is not None):
        fail("--harness starts an agent; do not combine it with --serve or --ask")
    if not 1 <= args.port <= 65535:
        fail("port must be between 1 and 65535")
    if args.ctx is None:
        args.ctx = saved_ctx() or DEFAULT_CTX
    if args.ctx < 1024:
        fail("--ctx must be at least 1024")
    if args.ctx > CTX_MAX:
        fail(f"--ctx must be at most {CTX_MAX}")
    if args.think_tokens < 0:
        fail("--think-tokens must be 0 or more")
    if args.max is not None and args.max < 1:
        fail("--max must be 1 or more")
    if args.temp < 0:
        fail("--temp must be 0 or more")
    if not 0 < args.top_p <= 1:
        fail("--top-p must be above 0 and at most 1")
    if args.timeout <= 0:
        fail("--timeout must be above 0")
    max_tokens = args.max if args.max is not None else max(512, args.ctx - 1024)

    folder: Path | None = None
    python: str | None = None
    cmd: list[str] | None = None
    log: Path | None = None
    if not args.attach:
        folder = find_model(args.model_dir)
        python = find_python(folder, args.python)
        cmd = server_command(folder, python, args)
        log = args.log.expanduser() if args.log else default_log(args.port)
    if args.dry_run:
        if args.attach:
            print(f"attach {args.attach}")
        else:
            assert cmd is not None
            print(shlex.join(cmd))
        return 0

    proc: subprocess.Popen | None = None
    attached = False
    try:
        if args.attach:
            base = args.attach.rstrip("/")
            body = probe(base)
            if not body:
                fail(f"nothing answering at {base}.")
            attached = True
        else:
            base = f"http://127.0.0.1:{args.port}"
            body = probe(base)
            if body and body.get("status") == "ok":
                attached = True
            elif body:
                fail(f"{base} answers, but it is not the Bitcos server.")
            else:
                assert folder is not None and cmd is not None and log is not None
                proc = start_server(cmd, folder, log)
                body = wait_ready(base, proc, log, args.timeout)
        print_card(base, body, args, max_tokens, log, attached)
        if args.serve:
            if attached or proc is None:
                return 0
            try:
                return proc.wait()
            except KeyboardInterrupt:
                print()
                return 0
        api = Api(base)
        if args.harness:
            return run_harness(args.harness, base, api.model, args.ctx,
                               args.harness_cmd, attached)
        session = {"proc": proc, "folder": folder, "python": python, "log": log,
                   "base": base, "timeout": args.timeout}
        rc = run_chat(api, args, max_tokens, session)
        proc = session["proc"]
        if attached:
            print("  " + paint(DIM, "the server was already up; left running"))
        return rc
    finally:
        if proc is not None:
            print("\n  " + paint(DIM, "stopping the server"), flush=True)
            stop_server(proc)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        sys.exit(130)
