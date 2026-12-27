# Packages

`fissure` is one Python file, so a "package" here is not a compiled binary.
It is the same launcher plus a `backend.json` that says which engine build this
copy drives -- the only thing that differs between a Radeon and a GeForce
install.

## Linux

Three packages, one per vendor. All of them drive the one engine, from the
engine install you already have (`$STRATA_HOME`, else `~/strata`,
`~/polystrata` or `~/PolyStrata`):

| package | vendor | backend | engine build |
|---|---|---|---|
| `fissure-amd-rocm` | AMD | `hip` | ROCm/HIP |
| `fissure-intel-sycl` | Intel | `sycl` | Level Zero (SYCL, in the `strata-sycl-dev` Docker image) |
| `fissure-nvidia-cuda` | NVIDIA | `cuda` | CUDA |

Every package also carries an empty `models/` folder beside the launcher
(`lib/fissure/models`): put your `.gguf` files there and `fissure --list`
finds them, which is the whole setup. A `.deb` installs it under `/usr/lib`,
where root owns it, so there the launcher uses `~/.local/share/fissure/models`
instead, made on the first run.

The launcher reads `share/fissure/backend.json` (written by the package), and
`$FISSURE_BACKEND` or `--backend` override it for one run. What each backend
actually needs is in the `requires` list in [`variants.json`](variants.json) and
in the `BACKEND.md` that ships inside the package.

The engine is never bundled, and it is the only engine: there is no Vulkan
variant, no bundled `llama-server`, and nothing that runs on a machine without
an engine install. `fissure` says where it looked and stops when it cannot
find one.

The Linux `.tar.gz` and macOS `install.sh` make that engine install when there
is none: they clone PolyStrata into `$STRATA_HOME` and run its `setup.sh` with
the variant's backend, which compiles it for the card and installs a model.
For `fissure-intel-sycl` that setup needs the SYCL engine built first, so when
no `engine/build-sycl-aot/strata` or `engine/build-sycl/strata` is there,
`install.sh` builds the `strata-sycl-dev` image and the engine with Docker
(SPIR-V, compiled at the first start), then runs `./setup.sh --backend sycl`.
There is no Intel variant for Windows or macOS: the engine has no Intel build
there. `FISSURE_SKIP_ENGINE=1` keeps the installers to the launcher, and any
other argument is passed to `setup.sh` (`./install.sh --family tiel` picks the
model setup installs, which matters on a machine below its default model's
RAM). A `.deb` never touches the engine, and the Windows zips leave it to
`START-HERE.bat`.

## Windows and macOS

The engine has builds for both, and these packages start them:

| package | platform | backend | engine install |
|---|---|---|---|
| `fissure-amd-rocm` | Windows | `hip` | `START-HERE.bat` with the HIP build (compiled from TheRock); beta upstream |
| `fissure-nvidia-cuda` | Windows | `cuda` | `START-HERE.bat`; the ready-made CUDA 13 build, or one compiled with the CUDA Toolkit |
| `fissure-macos` | macOS, Apple Silicon | `metal` | `./setup.sh` in the PolyStrata folder; macOS 15 or newer, Intel Macs cannot run it |

Each Windows variant is a `.zip` with `fissure.cmd`, `install.ps1` (copies the
tree under `%LOCALAPPDATA%\fissure` and adds it to the user `PATH`) and
`uninstall.ps1`. Windows has no `termios`, so the flags are the whole tool
there. macOS is one `.tar.gz` with the POSIX `install.sh`.

All three start the engine the same way the Linux packages do -- `python
terminal/serve/server.py --engine strata` -- with the platform's own Python:
`terminal/.venv/bin/python` on macOS, `terminal\.venv\Scripts\python.exe` on
Windows. `env-amd.sh` is a POSIX script, so a Windows start runs the server
directly; the setup already put the card's libraries on the path.

## What is inside

```
usr/bin/fissure                    shim: finds the library, exports the backend file
usr/bin/bitcos                     shim: small runner for the Bitcos Qwen4 model
usr/bin/fissure-uninstall          removes this install again
usr/lib/fissure/fissure.py       the launcher
usr/lib/fissure/fissure_ui.py    the model list, terminal reader and the chat behind --url
usr/lib/fissure/fissure_core.py  colours, the star field, the chat behind --url
usr/lib/fissure/bitcos.py        the standalone Bitcos Qwen4 runner
usr/lib/fissure/models/            where the .gguf files go
usr/share/fissure/backend.json     which backend and engine this package starts
usr/share/doc/fissure/             the README, and BACKEND.md for this variant
```

Fissure is three standard-library files and `bitcos.py` is a fourth: a small
runner for the Bitcos Qwen4 model alone. They need nothing beyond `python3`
(3.9+). The engine is not among them.

## Build

```sh
python3 packaging/build.py --list            # the matrix
python3 packaging/build.py                   # all of it into dist/
python3 packaging/build.py amd-rocm          # just this one
```

```
dist/fissure-amd-rocm_0.4.0_all.deb              dpkg -i ...       (Linux)
dist/fissure-amd-rocm-0.4.0.tar.gz               ./install.sh      (Linux)
dist/fissure-amd-rocm-0.4.0-win64.zip            fissure.cmd     (Windows)
dist/fissure-0.4.0-macos.tar.gz                  ./install.sh      (macOS)
dist/SHA256SUMS
```

`--no-deb`, `--no-zip` and `--no-mac` drop one platform; the Linux tarballs
always build. `dpkg-deb` is used when it is on `PATH`; without it the tarballs
are still built and the run says so. Nothing is compiled, so a package built
here is the same file on any machine.

## Changing the metadata

`variants.json` holds the version, the maintainer, the three Linux variants, the
two Windows ones and the macOS archive. Set `homepage` there before publishing
so the `.deb` carries it.
