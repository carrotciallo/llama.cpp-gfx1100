# llama.cpp

> [!NOTE]
> This is the `llama.cpp-gfx1100` fork, tuned for AMD RDNA3 (gfx1100, Radeon RX 7900 series) with the HIP backend. See [Fork notes (gfx1100)](#fork-notes-gfx1100) below. The rest of this README is upstream's.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Fork notes (gfx1100)

Changes on top of upstream `master`:

- RDNA3/4 few-row WMMA MMQ with fused SwiGLU, Q4_K tuning for gfx1100, and a faster low-rank F32 LoRA matmul.
- KVMem: iSWA host-RAM KV virtualization for long context. Set `LLAMA_KVMEM_BUDGET=<tokens>` to keep only that many KV cells per base layer in VRAM; the rest lives in host RAM. It is active only with `-fa on`, `-np 1` and a context larger than the budget. Other knobs: `LLAMA_KVMEM_SINK` (512), `LLAMA_KVMEM_RECENT` (8192), `LLAMA_KVMEM_GEN_RESERVE` (4096), `LLAMA_KVMEM_BLOCK_SIZE` (64), `LLAMA_KVMEM_DEBUG`.
- Muse Glimmer / Muse Spark chat parser fixes cherry-picked from upstream PRs [#35191](https://github.com/ggml-org/llama.cpp/pull/35191) and [#35283](https://github.com/ggml-org/llama.cpp/pull/35283), which were still open at the time.

Muse Glimmer 1.5 30B (INT4 Q4_K) on a Radeon RX 7900 XT (20 GB), HIP:

| Setup | Baseline tg | This fork tg | Change | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| +LoRA (512 / 2K / 8K, no DFlash) | 33.67 / 33.56 / 33.27 t/s | 36.18 / 35.88 / 35.59 t/s | +7.5% / +6.9% / +7.0% | 15.28 GiB |
| +DFlash (2K / 8K, `n_max=7`) | 80.13 / 58.42 t/s | 120.49 / 69.36 t/s | +50.4% / +18.7% | 17.62 GiB |
| +LoRA +DFlash (2K / 8K, `n_max=7`) | 74.76 / 57.48 t/s | 112.68 / 67.30 t/s | +50.7% / +17.1% | 17.66 GiB |
| 512K KVMem (`BUDGET=32K`) +LoRA +DFlash (`n_max=7`), 67K needle-in-a-haystack | `-c 524288` OOM | 93.6 t/s (pp 827.4 t/s, 100% hit) | 512K f16 KV runs | 17.62 GiB |
| `llama-bench` small batch (`pp2` / `pp8` / `pp16`) | 60.50 / 244.70 / 411.63 t/s | 71.16 / 247.78 / 428.46 t/s | +17.6% / +1.3% / +4.1% | 15.42 GiB |

DFlash speed depends on the output: a free-form chat answer runs at about 70 t/s (draft acceptance about 30%), a verbatim copy of the prompt at about 175 t/s (acceptance 98%).

### Local server (`scripts/gfx1100`)

[`scripts/gfx1100`](scripts/gfx1100) runs `llama-server` in router mode as a systemd user unit, with lazy model loading, on `127.0.0.1:8081`. The preset `models.ini` serves Muse Glimmer 1.5 30B with DFlash, LoRA, vision (mmproj) and 512K context through KVMem. The repo files use `/path/to/...` placeholders. Copy the preset and fill in your model paths, and set the `llama-server` path with a systemd drop-in, so local paths stay out of git.

```sh
ln -s "$PWD/scripts/gfx1100/llama-cpp" ~/.local/bin/llama-cpp
mkdir -p ~/.config/llama-cpp && cp scripts/gfx1100/models.ini ~/.config/llama-cpp/models.ini
# edit ~/.config/llama-cpp/models.ini: replace /path/to/models/ with your model directory
systemctl --user link "$PWD/scripts/gfx1100/llama-cpp.service"
systemctl --user edit llama-cpp.service   # add the override below
systemctl --user daemon-reload

llama-cpp start     # start the router; the model loads on the first request
llama-cpp load      # load the model now
llama-cpp status    # service, model and VRAM state
llama-cpp unload    # release VRAM, keep the router
llama-cpp stop      # stop the service
llama-cpp log 100   # last 100 journal lines
```

Override for `systemctl --user edit llama-cpp.service` (the empty `ExecStart=` clears the one from the unit):

```ini
[Service]
ExecStart=
ExecStart=/your/build/bin/llama-server --host 127.0.0.1 --port 8081 --models-preset %h/.config/llama-cpp/models.ini --models-max 1
```

The server speaks the OpenAI API with model id `muse-glimmer`, so any OpenAI-compatible client (for example the pi coding agent with an `openai-completions` provider at `http://127.0.0.1:8081/v1`) can use it. With mmproj loaded, VRAM peaks at about 21.0 of 21.5 GB; remove the `mmproj` line if you hit OOM.

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
