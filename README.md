# Fissure

A menu in front of the strata engine: every installed mixture-of-experts model
on one screen, its settings a key away, and a reply ceiling that is not pi's
16k default. Fissure has the Fissure terminal look: the orange-to-amber
`FISSURE` wordmark, rounded panels, and the orange, teal and dim palette.

```
                 ███████╗██╗███████╗███████╗██╗   ██╗██████╗ ███████╗
                 ██╔════╝██║██╔════╝██╔════╝██║   ██║██╔══██╗██╔════╝
                 █████╗  ██║███████╗███████╗██║   ██║██████╔╝█████╗
                 ██╔══╝  ██║╚════██║╚════██║██║   ██║██╔══██╗██╔══╝
                 ██║     ██║███████║███████║╚██████╔╝██║  ██║███████╗
                 ╚═╝     ╚═╝╚══════╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚══════╝

          local MoE inference · v0.5.17 · ROCm/HIP · CUDA · Level Zero · Metal

    ╭─ Models ──────────────────────────────────────────────────────────╮
    │ ▸ Qwen4-35B-A3B-UD-Q4_K_M           32.8 GB  qwen4exp            │
    │   Qwen4-35B-A3B-UD-Q2_K_XL          25.8 GB  qwen4exp            │
    │   Qwen4-35B-A3B UD-IQ2_XS           22.8 GB  qwen4exp            │
    │   Qwen4-35B-A3B-UD-IQ1_S            19.8 GB  qwen4exp            │
    ╰───────────────────────────────────────────────────────────────────╯

    ↑↓ move · Enter select · h harnesses · d doctor · q quit
```

**Why it exists.** pi caps every request at its model entry's `maxTokens`, and
an entry without one gets 16384 (`provider-composer.js`). That is the 16k a
large `write` tool call runs into: the reply is cut off half-way and the tool
arguments arrive truncated. There is no switch for it in the agent, so this menu
owns the number instead -- it writes the ceiling you pick into the `strata`
entry of `~/.pi/agent/models.json` before pi starts, and hands it to the chat as
`--max`.

## Install

One engine, built by the engine's own setup for one GPU and one platform at a
time. A package pins which of those builds the menu drives:

| package | platform | card | backend |
|---|---|---|---|
| `fissure-amd-rocm` | Linux | AMD | ROCm/HIP |
| `fissure-intel-sycl` | Linux | Intel | Level Zero |
| `fissure-nvidia-cuda` | Linux | NVIDIA | CUDA |
| `fissure-amd-rocm` | Windows | AMD | HIP |
| `fissure-nvidia-cuda` | Windows | NVIDIA | CUDA |
| `fissure-macos` | macOS (Apple Silicon) | Apple | Metal |

```sh
python3 packaging/build.py                 # dist/: .deb + .tar.gz per Linux variant,
                                           # a -win64.zip per Windows one, one macOS archive
sudo dpkg -i dist/fissure-amd-rocm_0.5.17_all.deb
# or, anywhere else:
./install.sh                               # PREFIX=~/.local ./install.sh
```

On Windows each variant is a `.zip`: unzip it, put the `.gguf` in
`lib\fissure\models`, and run `fissure.cmd` -- or
`powershell -ExecutionPolicy Bypass -File install.ps1` to put it on your PATH.
Windows has no `termios`, so there is no raw-mode menu there: the flags are the
whole tool (`--list`, `--harnesses`, `--dry-run`, `--session serve --model
NAME`, `--set KEY=VALUE`). `uninstall.ps1` undoes `install.ps1`.

macOS is a single archive, `fissure-0.5.17-macos.tar.gz`: unpack it and run
`./install.sh`. It is the Metal build of the same engine, on an Apple Silicon Mac
running macOS 15 or newer; Intel Macs cannot run it. The menu is a raw-mode
terminal, so it works there exactly as it does on Linux.

### A Mac that says the tokenizer is missing

A model is the `.gguf` plus the tokenizer the server reads out of its pack
(`<data>/packs/<model>/tokenizer/`, with `vocab.json` in it). PolyStrata's setup
extracts that from the GGUF as its own step, and the Metal path writes the run
config before that step has necessarily run, so a start can stop with

```
<model> cannot be loaded: its tokenizer is missing (<path>)
```

which you see as the engine exiting while loading. 0.5.1 builds it on the spot:
`fissure` runs the engine's own `terminal/tools/strata_tokenizer.py` against
the model file with the engine's venv python, writes the result into the pack
the config names, and starts from there -- offline, nothing downloaded. When
that build fails it prints the tool's reason and the command to run by hand,
which is also the fix on an older copy:

```sh
~/strata/terminal/.venv/bin/python ~/strata/terminal/tools/strata_tokenizer.py \
  --gguf ~/PolyStrata-data/models/<tag>/<file>.gguf \
  --out  ~/PolyStrata-data/packs/<tag>
```

`fissure` prints the paths it used, and the same paths are in
`~/strata/terminal/strata-*.json` under `tokenizer`. A GGUF dropped in `models/`
with no installed model to lend a tokenizer gets one built beside the file.

Then drop the `.gguf` in the install's `models/` folder and run `fissure`:
that is the whole setup. `PREFIX=~/.local` keeps that folder yours; after a
`dpkg -i` the install belongs to root, so the folder is
`~/.local/share/fissure/models` instead, made on the first run with the same
`PUT-MODELS-HERE.txt` in it.

The engine is separate and is the only engine: the install PolyStrata's own
setup makes on this platform -- `./setup.sh` on Linux and macOS,
`START-HERE.bat` (or `python setup.py`) on Windows -- built for the same
backend. `install.sh` makes that install when the machine has none: it clones
PolyStrata into `$STRATA_HOME` (default `~/strata`) and runs its `setup.sh`
with the package's backend, which compiles the engine and installs a model
(`FISSURE_SKIP_ENGINE=1` skips that half). It lives in `terminal/` inside that
setup; `fissure` looks for it at
`$STRATA_HOME`, then `~/strata`, `~/polystrata` and `~/PolyStrata`, never ships
or substitutes one, and says where it looked when it finds nothing. For the
Intel package it also builds the SYCL engine in `strata-sycl-dev` with Docker
first when no SYCL build is there.
`--attach http://127.0.0.1:8080` still talks to an engine someone else started.
Building the packages is in
[`packaging/README.md`](packaging/README.md); what each variant needs is in
[`packaging/variants.json`](packaging/variants.json) and in the `BACKEND.md`
inside the package.

From a checkout, without packaging:

```sh
./fissure.py                 # the menu
./fissure.py --list          # what it would offer, then exit
```

Either way it needs `python3` (3.9 or newer) and nothing else: the launcher, the
menu and the chat are three files, standard library only.

## Uninstall

The package ships the script that undoes it:

```sh
fissure-uninstall            # the launcher, the docs and backend.json
fissure-uninstall --purge    # ... and the settings, logs and chat history
fissure-uninstall --models   # ... and the .gguf files
fissure-uninstall -n         # say what it would remove, remove nothing
fissure-uninstall -y         # do not ask
```

An install under `/usr/local` is root's, so its last two files cannot be removed
as yourself. The script removes everything you own first, then asks `sudo` for
exactly those paths -- and when `sudo` has no terminal to ask its password on,
it prints the `rm` to run instead of stopping half-way through the install.
`--purge` also drops the `strata` provider this launcher wrote into
`~/.pi/agent/models.json`, which after the removal would point at nothing.
On Windows `uninstall.ps1` is the same script in PowerShell: `-Models`,
`-Purge`, `-DryRun`, and `-Prefix` for a folder `install.ps1` was given.

Your models are the expensive part, so they are not deleted by default: they
are moved to `~/models`, which the launcher reads too, so reinstalling finds
them again -- including the ones in a system-wide install's
`~/.local/share/fissure/models` when `--purge` removes that folder. A `.deb`
is dpkg's, so the honest command there is
`sudo apt remove fissure-nvidia-cuda` -- and `fissure-uninstall -y` run as
root does exactly that, rescuing any `.gguf` you had put in `/usr/lib` first.

The engine install is a separate product with its own installer, and is never
touched by any of this.

## The menu

`⏎` on a model opens its settings; `x` opens the engine screen; `h` lists the
harnesses; `p` prints the whole argv a start would use; `d` is the doctor (what
is installed, which tokenizer, what is answering on the port, the last log
lines); `a` asks one question and quits; `esc` goes back.

**Settings** -- context, reply ceiling, temperature, threads, port, session
(`pi`, `chat`, `files`, `serve`, `harness`), the harness it hands over to, the
`files` sandbox (`work dir`, `max steps`, `approvals`), and the server's own
switches (`idle unload`, `lazy load`, `api monitor`, `strict model`, `offline`).

**Engine screen** (`x`) -- the knobs the engine's tuning lives in: the KV
format, whole-window KV, the speculative `window` and its `lookup`, `expert
swaps`, the VRAM reserve, RAM for the experts outside VRAM, the prompt batch and
the prompt cache. Every row is a real flag of the engine or of
`serve/server.py`.

Any row can be set from a script:

```sh
fissure --set idle=900 --set kv=q4_0 --dry-run
fissure --model Q2_K_XL --port 8081 --set lazy=true --session serve
```

## The context window

`context` is not a fixed ladder that stops at 64k. The menu reads
`<arch>.context_length` from the model's own GGUF header and offers every rung
up to it -- 8k, 16k, 32k, 64k, 128k, 256k, 512k, and the ceiling itself (1M for
the Qwen4 files here). The row's note shows what that window costs in KV cache
at the format the engine screen has selected, so a window the card cannot hold
is visible before the load rather than after it:

```
  ▸ context      262144 tokens     up to 1048576: this model's own ceiling · KV ~5.4 GB here
```

`s kv cache` (`q8_0`, `fp16`, `q4_0`) and `kv whole` are what make a large
window affordable: q4_0 is roughly a quarter of the fp16 cache, and *grows with
the chat* only reserves what the conversation has reached.

## Where the models come from

Every `terminal/strata-*.json` the engine's setup wrote, plus every GGUF in the
install's own `models/` folder -- the one beside `fissure.py`, so
`/usr/local/lib/fissure/models` after `install.sh` (plus `$FISSURE_MODELS`,
`:`-separated, for a folder somewhere else), a split set counted once, biggest
first. That folder is the whole setup: drop a `.gguf` in, run `fissure`, pick
it. `models/` is created at startup if it is missing, and `fissure --list`
prints the folder it read.

A `.deb` is the one case where that folder cannot be yours: `/usr/lib/fissure`
belongs to root, so the launcher uses `~/.local/share/fissure/models` there
instead -- created on the first run, with the same `PUT-MODELS-HERE.txt` in it --
and still reads a `.gguf` left in `/usr/lib/fissure/models` or `~/models`.

A GGUF in `models/` has no config of its own, so one is built for it from an
installed model: the same engine, library dirs and backend, and the flags this
card was measured with (the KV format, `--kv-whole`). The expert profile is left
out on purpose -- it is a list of which experts *that* quant used -- and the
tokenizer is lent from the installed model, which is right for another quant of
the same weights and wrong for another family; the card says which of the two
happened.

## Backends

`--backend hip|cuda|sycl|auto` (or `$FISSURE_BACKEND`) picks which build of the
engine a start drives; a package's `backend.json` supplies the default, and
`auto` takes whatever the model's engine config was built for. Every one of them
starts `serve/server.py` with the engine's environment (`env-amd.sh`, the
`render` group for `/dev/kfd`, `STRATA_HOME` on a POSIX install; the venv's own
`python.exe` on Windows). There is no second engine behind this menu: no
Vulkan, no llama.cpp. Metal is the same engine's build on an Apple Silicon Mac.

**Intel Arc (`sycl`)** is Linux only: the engine has no Windows or macOS Intel
build. PolyStrata's `./setup.sh --backend sycl` writes each model's config with
`--native` for the GGUF, paths as the SYCL engine's Docker container sees them
(`/work/...`), and `exe` set to `engine/sycl/serve/strata-sycl.sh`. That wrapper
runs the engine in the `strata-sycl-dev` image and mounts the PolyStrata
checkout (or `$STRATA_SYCL_ROOT`) at `/work`. `fissure` maps those `/work/...`
paths back to the host folder (`sycl_root`) to find and size the model, starts
the same config with `engine/sycl/serve/server_intel.py` when the checkout has
it (setup's SYCL run scripts do), and checks that your user can open
`/dev/dri/renderD*` (the `render` group). The ready-made Intel engine package
the Terminal installs (`"exe": "component:strata-engine"`) runs on the host
and needs none of that mapping. A GGUF in `models/` is also named through
`--native`; on the Docker path it must sit under the mount folder (the
PolyStrata checkout, or `$STRATA_SYCL_ROOT`), because the container cannot see
a file outside it -- `fissure` skips such a file with a note. The Intel engine has its own flag names and stops on any flag it does not know
(`unknown argument: --threads`). So `fissure` writes its engine rows as that
engine's flags: `--pool-workers` (threads), `--spec` (window), `--suffix-draft`
(lookup), `--adapt-swaps` (expert swaps), `--prefill` (prompt batch) and
`--kv-grow` (kv whole off), and offers its KV formats (`int8`, `q4_0`, `k8v4`,
`fp16`). Everything else in the config (`--mtp`, `--stream-experts`,
`--expert-profile`, `--kv-resident`, `--ple-io`, `--spec-min-p`) stays as
setup wrote it; its screen does not offer the CUDA/HIP-only rows (`ram
experts`, `gpu experts`). On SYCL the thread row is capped at the CPU's
physical cores: that engine's CPU expert pool wants physical cores, so a saved
12-thread count on a 6-core CPU runs as 6 (PolyStrata's Arc notes measure 32
pool workers on a 16-core CPU 13% slower than 14). Each model row shows that
file's own size (or its whole split set), so a quant that fits the card's VRAM
is easy to tell from one that must stream its experts over PCIe. A quant
larger than the card still runs, but its decode is bound by PCIe and the CPU
pool: PolyStrata's docs report about 10-19 tok/s for a streamed Flash-Next
IQ3_XXS on an 8 GB Arc A750. The settings file records the engine kind (`sycl`
or `gpu`). A SYCL model ignores the context, window, swaps, prefill, KV state,
KV format and threads saved by CUDA/HIP or by a version before 0.5.8: those
are another card's numbers, and a 1,048,576-token context is about 14 GB of KV
cache on a 16 GB card. Its starting point is the model's own setup config (on
a 16 GB Arc, a context of 8K-32K, `--spec 4`, int8 KV, whole-window KV). A
folder GGUF of the same architecture as the installed model also gets its
`--mtp` draft layer, which is what makes speculative decoding possible on the
Intel engine, and the base model's `--expert-profile` (the device residency
table that `--spec` and the expert cache need). The Intel engine also needs a
native pack: a folder with `native_experts.txt`. Without one it reads the
folder as the old Q2_0 pack and stops with "this CPU cannot run the expert
kernel" on a CPU without AVX-512. When the config has no `--pack`, or the
folder lacks that file, 0.5.14 builds a native pack from the model's own GGUF
with the engine's `terminal/tools/iq_pack.py` before the start (one time, a
few minutes; Qwen4exp and Unsloth UD files get `--compat-bf16`), writes `--pack`
into the config, and uses the pack's tokenizer when it built one. When the
pack tool is missing it stops and prints the command to run by hand. A folder GGUF of another architecture (Inkling 2 Mini's
`inkling2_loop`, for example) is skipped with a note: the `strata` Intel engine
runs only the installed Qwen family. The context row is capped at 32K (or the
installed config's own `--max-context`, when that is larger), so a saved 1M or
512K value cannot grow whole-window int8 KV past what a 16 GB card holds. For
Qwen4 on SYCL, three more A770 options are opt-in since 0.5.13 (they were
defaults in 0.5.12, and one A770 run dropped from 26 to 16.5 tok/s): set
`FISSURE_QWEN4_PROFILE=1` to point a missing or stock uniform 40 x 256
`--expert-profile` at the bundled calibrated `terminal/data/qwen4_strp_ranks.bin`
(PolyStrata's A770 report #11100 measured 59.98 -> 62.92 tok/s decode with it;
custom profiles stay untouched, and `STRATA_QWEN4_STRP_PROFILE=0` turns it off);
set `FISSURE_QWEN4_MTP=1` to add the official Intel pair
`--mtp-q4 proj --mtp-hnorm stream` to Qwen4exp configs with `--mtp` when the
host engine's `--help` lists both flags; and name `STRATA_A770_Q4K=1` and/or
`STRATA_SYCL_A770_FAST=1` in your environment to try those switches.
An Intel start also sets the proven Arc A770 speed switches that the engine
already reads, unless your environment or the config's `env` block names them:
`STRATA_GR_FUSED=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_FUSE_HEAD_GR=1`,
`STRATA_MTP_SHARED_BRANCH=0`, `STRATA_VERIFY_STEPPED=1` and
`STRATA_A770_GDN16=1` (the last is ignored until the build has its A770 SIMD16
GDN patch). PolyStrata's A770 reports measure +5-7% from `STRATA_GR_FUSED=1`
and another 3-4% from the next three switches; `STRATA_GR_FUSED=1` changes the
summation order, so its output is not bit-identical. Set a switch to 0 in your
environment to turn it off. The window row also offers 3 and 5: `--spec 5` is
the text setting in those A770 reports, and `--spec 8` was faster for
structured output.
Building the
engine is still PolyStrata's job (`docs/INTEL_ARC.md`); on Linux the
`fissure-intel-sycl` package's `install.sh` builds the `strata-sycl-dev` image
and the engine with Docker first when they are missing, then runs
`setup.sh --backend sycl`.

## External models (Bitcos Qwen4 ternary)

`TheSanchezian/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored` ships its own
Python/OpenCL server and ternary safetensors, not a GGUF: the strata engine
cannot load it. Fissure offers a folder under `models/` (or `~/models`) that
has `runtime/qwen4_server.py` and `weights/config.json` as
`Qwen4-35B Bitcos Ternary Hybrid` (`qwen4-bitcos-ternary`). It starts that
folder's server and uses its OpenAI API; it does not use `serve/server.py`.
Fissure looks for Python at `<folder>/.venv/bin/python`, a sibling
`<folder>-venv/bin/python`, then `python3`. The runtime's own screen has rows
for Engram (host RAM), MTP speculative decoding and the thinking cap; context
is capped at 32K, which the model card measures at about 14.4 GB VRAM on an
Arc A770. The server supports `/v1/chat/completions` and `/v1/models`, not
`/v1/responses`.

Install it with Hugging Face's downloader and its Python dependencies:

```sh
mkdir -p ~/models && python3 -m venv ~/models/qwen4-bitcos-venv && ~/models/qwen4-bitcos-venv/bin/pip install -U numpy torch safetensors pyopencl transformers tiktoken huggingface_hub && ~/models/qwen4-bitcos-venv/bin/hf download TheSanchezian/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored --local-dir ~/models/qwen4-bitcos
```

Then `fissure --list` lists it; `fissure --model bitcos --session chat`
starts it and opens the chat. `fissure --model bitcos --dry-run` prints the
command. An already running server can be joined with
`fissure --attach http://127.0.0.1:8089 --session chat`.

### A small runner: `bitcos`

`bitcos` is a standalone runner for just this model. It needs no engine
install and no menu. It finds `~/models/qwen4-bitcos` (or `$BITCOS_DIR`),
starts the folder's own server, waits for `/health`, and opens a simple chat.
The package installs it beside `fissure`:

```sh
bitcos                               # chat, 8K context, port 8089
bitcos --ask "hello"                 # one answer, then stop
bitcos --ctx 32768 --no-engram       # 32K context, skip the CPU Engram
bitcos --ctx 32768 --harness opencode   # the agent gets the same 32K window
bitcos --no-mtp                      # disable MTP speculative decoding
bitcos --thinking high               # turn reasoning on
bitcos --serve                       # leave the OpenAI API up until Ctrl+C
bitcos --attach http://127.0.0.1:8089 --ask "hi"
bitcos --harness opencode            # start the server, hand over to an agent
bitcos --harnesses                   # list the agents it can hand over to
bitcos --dry-run                     # print the server command
```

It runs `runtime/qwen4_server.py` with `--release-dir`, `--gpu-index`,
`--max-seq-len`, `--port`, and the optional `--no-engram`, `--no-mtp` and
`--max-think-tokens` flags. The Python is `--python`, `$BITCOS_PYTHON`, the
folder's `.venv`, a sibling `qwen4-bitcos-venv`, then `python3`. In the chat,
`/reset` clears the conversation and `/exit` quits and stops the server.

The context window is `--ctx` (default 8192). In the chat, `/ctx 32768` sets a
new window, restarts the server `bitcos` started, and saves the number to
`~/.local/share/bitcos/settings.json`; the next start uses it, and `/ctx` shows
the current window. `--ctx` wins over the saved value for one run, and a
harness gets the same window in its config. 32768 is the most that fits a
16 GB Arc A770 here (about 14.4 GB VRAM); a larger window starts, but it may
run out of VRAM. With `--attach` the saved window applies the next time
`bitcos` starts its own server.

`--harness NAME` starts the server, then runs that agent against it the same
way `fissure --session harness` does, using the harness table in
`fissure_core.py` beside `bitcos.py`; `--attach URL --harness NAME` hands over
to a server that is already up. `--harnesses` lists the agents and marks those
it cannot start. The server speaks only OpenAI Chat Completions, so harnesses
that need another API (Claude Code, Codex, Gemini CLI) are refused, and GUI
agents print the endpoint and settings block. `--harness custom --harness-cmd
CMD` runs your own command with `OPENAI_BASE_URL`, `OPENAI_API_KEY` and
`OPENAI_MODEL` in its environment. When the agent exits, `bitcos` stops the
server it started.

## Harnesses

`session harness` starts the engine and hands the terminal to an agent, with
the endpoint in its environment or its config — the agent's own tool loop,
permissions and UI are untouched. `h` in the menu lists them, `⏎` starts the
engine with the one you picked, and `fissure --harnesses` prints the same
list, grouped by what a start can actually do with each:

| kind | what it means | which ones |
|---|---|---|
| `cli` | started against this endpoint | claude, codex, opencode, pi, hermes, omp, aider, qwen, goose, openhands, custom |
| `manual` | set the endpoint in its own settings | gemini, dsh, cursor, cline, zed, t3code, orca, openclaw, amp |
| `sdk` | a library: the snippet is the harness | claude-sdk, openai-agents, google-adk, ms-agent, pydantic-ai, langgraph, deepagents, crewai, mastra, smolagents, vercel-ai, agentcore, omnigent |

```sh
fissure --harnesses                         # who is installed, and how each connects
fissure --session harness --harness qwen    # start the engine, hand over
fissure --set harness=aider --session harness
```

For a `cli` one the endpoint arrives as the variables that tool documents
(`$OPENAI_BASE_URL`+`$OPENAI_MODEL` for Qwen Code, `--openai-api-base` for
Aider, `$ANTHROPIC_BASE_URL` for Claude Code, `$LLM_BASE_URL` for OpenHands,
`$OPENAI_HOST` for Goose) or as one provider block written into its config
(OpenCode, Codex, Pi, Oh My Pi, Hermes). Configs are backed up before the first
change and the file is left alone once the entry is there.

A `manual` or `sdk` harness cannot be launched from a terminal menu, so
`fissure --session harness --harness openai-agents` prints the endpoint and a
runnable snippet instead of pretending. Gemini CLI is the one that cannot work
at all: it only speaks the Gemini API, so it needs a Gemini-format proxy in
front of this server.

Expect less than you would get from a frontier model: a 20 GB model at 20 tok/s
is a poor driver for an agent that reads ten files before its first edit. It is
free and local, and the placement underneath is the one the chat uses.

## Measured here

AMD Radeon RX 5500 8 GB, Ryzen 5 3600, 15.5 GB RAM, NVMe, same Qwen4-35B-A3B
family, greedy, 96-128 token replies (the noise floor on this box is ±2 tok/s):

| weights | engine | decode |
|---|---|---|
| UD-IQ2_XS, 22.8 GiB | strata engine (HIP) | **36.7 tok/s** |
| UD-IQ2_XS, 22.8 GiB | llama.cpp, hot cache 800-2048 MiB | 3.2 - 3.8 tok/s |
| UD-IQ1_S, 19.8 GiB | llama.cpp, hot cache 899 MiB, no DirectIO | 4.7 tok/s |

That difference is the reason `fissure` exists, and the reason it drives one
engine: the strata engine streams the experts itself instead of leaving that to
mmap, and the launcher keeps every one of its flags instead of re-planning them.
The llama.cpp rows are the 0.2.x packages, kept here as the measurement they
are; 0.3.0 and later ship the engine only.

## What it will not do

- Compile the engine itself. When no engine is installed, `install.sh` runs the
  engine's own `setup.sh` for the package's backend: the compile there is the
  engine's, not this package's.
- Fit a window the card cannot hold. The KV size in the `context` note is an
  estimate from the header; `kv whole` off and a smaller KV format are the two
  ways to make a big window fit.
- Hide a quant's damage. At ~1.7 bits a 35B model still routes and reasons, but
  its prose degrades visibly.
- Keep the model inside a directory in the `files` session: `run` is a real
  shell. The file tools are sandboxed, commands you approve are not.

## Licence

Not chosen yet. Until one is added, the default applies: all rights reserved.
Open an issue if you want this settled before you build on it.
