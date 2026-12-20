# llama.cpp-gfx1100

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for AMD RDNA3 (gfx1100, Radeon RX 7900 XTX / XT / GRE) on the HIP backend.

`master` branched from upstream `master` at `cd2112da8` and carries a small set of fork commits on top. It does not follow upstream as a whole; only selected upstream commits are picked in (see [Syncing with upstream](#syncing-with-upstream)). Everything upstream offers still works the same way; for general usage, models, backends and APIs, read the [upstream README](https://github.com/ggml-org/llama.cpp#readme) and the [docs](docs/).

## What is different

- **RDNA3/4 matmul**: few-row WMMA MMQ with fused SwiGLU, Q4_K tuning for gfx1100, and a faster low-rank F32 LoRA matmul with pre-B scaling.
- **KVMem**: iSWA host-RAM KV virtualization. Only a fixed budget of KV cells per full-attention layer stays in VRAM, the rest lives in host RAM, so very long contexts fit on a 20-24 GB card. See [Long context with KVMem](#long-context-with-kvmem).
- **Muse Glimmer / Muse Spark chat parser**: fixes cherry-picked from upstream PRs [#35191](https://github.com/ggml-org/llama.cpp/pull/35191) (disabled thinking, `tool_choice` none / named tool) and [#35283](https://github.com/ggml-org/llama.cpp/pull/35283) (token-aware merged parser). Both were still open upstream when picked.
- **Control vector projection**: `--control-vector-ortho-dose DOSE` applies the loaded control vector as an orthogonal projection, `x <- x - DOSE * (x . r_hat) * r_hat` with `r_hat` the unit direction, instead of adding it. This removes a direction (for example a refusal direction) from the residual stream at run time without changing the weights. Picked from upstream PR [#34305](https://github.com/ggml-org/llama.cpp/pull/34305), which was closed without merge. See [Control vector projection](#control-vector-projection).
- **Local server launcher**: [`scripts/gfx1100`](scripts/gfx1100) runs `llama-server` as a lazy-loading systemd user service. See [Local server](#local-server).

## Performance

Muse Glimmer 1.5 30B (INT4, Q4_K) on a Radeon RX 7900 XT (20 GB), HIP. Baseline is upstream before the fork changes.

| Setup | Baseline tg | This fork tg | Change | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| +LoRA (512 / 2K / 8K, no DFlash) | 33.67 / 33.56 / 33.27 t/s | 36.18 / 35.88 / 35.59 t/s | +7.5% / +6.9% / +7.0% | 15.28 GiB |
| +DFlash (2K / 8K, `n_max=7`) | 80.13 / 58.42 t/s | 120.49 / 69.36 t/s | +50.4% / +18.7% | 17.62 GiB |
| +LoRA +DFlash (2K / 8K, `n_max=7`) | 74.76 / 57.48 t/s | 112.68 / 67.30 t/s | +50.7% / +17.1% | 17.66 GiB |
| 512K KVMem (`BUDGET=32K`) +LoRA +DFlash (`n_max=7`), 67K needle-in-a-haystack | `-c 524288` OOM | 93.6 t/s (pp 827.4 t/s, 100% hit) | 512K f16 KV runs | 17.62 GiB |
| `llama-bench` small batch (`pp2` / `pp8` / `pp16`) | 60.50 / 244.70 / 411.63 t/s | 71.16 / 247.78 / 428.46 t/s | +17.6% / +1.3% / +4.1% | 15.42 GiB |

DFlash speed depends on how predictable the output is. Through `llama-server` with the full 512K setup, a free-form chat answer runs at about 70 t/s (draft acceptance about 30%), and a verbatim copy of a 2K prompt at about 175 t/s (acceptance 98%).

## Build

Requires ROCm (HIP). Tested with HIP 7.17 on Linux.

```sh
cmake -S . -B build -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Add `-DLLAMA_BUILD_TESTS=ON` for the test targets (for example `test-chat`). Other RDNA3 cards use their own target (`gfx1101`, `gfx1102`); the tuning in this fork targets gfx1100. More options are in [docs/build.md](docs/build.md#hip).

## Long context with KVMem

KVMem is controlled with environment variables. It turns on when all of these hold:

- `LLAMA_KVMEM_BUDGET` is set and greater than 0
- flash attention is on (`-fa on`)
- one sequence (`-np 1`)
- the context (`-c`) is larger than the budget

| Variable | Default | Meaning |
| --- | ---: | --- |
| `LLAMA_KVMEM_BUDGET` | 0 (off) | KV cells kept in VRAM per full-attention layer |
| `LLAMA_KVMEM_SINK` | 512 | first tokens always kept in VRAM |
| `LLAMA_KVMEM_RECENT` | 8192 | most recent tokens always kept in VRAM |
| `LLAMA_KVMEM_GEN_RESERVE` | 4096 | cells reserved for generation |
| `LLAMA_KVMEM_BLOCK_SIZE` | 64 | eviction block size in tokens (min 16) |
| `LLAMA_KVMEM_DEBUG` | 0 | log eviction details |

Example, 512K context with a 32K VRAM budget, DFlash draft and a refusal-direction control vector:

```sh
LLAMA_KVMEM_BUDGET=32768 \
./build/bin/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --control-vector Muse-Glimmer-1.5-30B-refusal-direction.gguf \
  --control-vector-ortho-dose 1.0 \
  --spec-draft-n-max 7 \
  --jinja -ngl 99 -ngld 99 -fa on -c 524288 -np 1
```

The speculative type is detected from the draft model metadata, so `-md` with a DFlash GGUF is enough. A line `dflash requires ctx_other to be set` during memory fitting is expected. See [docs/speculative.md](docs/speculative.md) for the other speculative options.

## Control vector projection

`--control-vector-ortho-dose DOSE` switches every loaded control vector from addition to projection. Each layer direction is L2-normalized first, so only `DOSE` sets the strength: `1.0` removes the whole component, `0.5` removes half, `0` (the default) keeps the normal additive mode. The layer range from `--control-vector-layer-range` still applies; without it, all layers from 1 to `n_layer` are used. `llama_set_adapter_cvec_ortho()` sets the same mode through the C API.

The local server preset uses [alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction), a per-layer refusal direction (`direction.1` to `direction.51`) fitted on the Q4_K GGUF. Its model card names the flag `--cvec-mode project`; in this fork use `--control-vector-ortho-dose 1.0`. The DFlash draft layers are not projected, so draft acceptance drops a little.

## Local server

[`scripts/gfx1100`](scripts/gfx1100) holds a small CLI, a systemd user unit and a model preset. The unit runs `llama-server` in router mode on `127.0.0.1:8081` with `--models-max 1` and `LLAMA_KVMEM_BUDGET=32768`. The model loads on the first request. The preset serves Muse Glimmer 1.5 30B with DFlash, the refusal-direction control vector (projection, dose 1.0), vision (mmproj) and 512K context. Presets cannot hold two-value options such as `--control-vector-layer-range`, so the preset relies on the default layer range.

The repo files use `/path/to/...` placeholders. Keep your real paths in a local copy of the preset and in a systemd drop-in, so they stay out of git:

```sh
ln -s "$PWD/scripts/gfx1100/llama-cpp" ~/.local/bin/llama-cpp
mkdir -p ~/.config/llama-cpp && cp scripts/gfx1100/models.ini ~/.config/llama-cpp/models.ini
# edit ~/.config/llama-cpp/models.ini: replace /path/to/models/ with your model directory
systemctl --user link "$PWD/scripts/gfx1100/llama-cpp.service"
systemctl --user edit llama-cpp.service   # add the override below
systemctl --user daemon-reload
```

Override (the empty `ExecStart=` clears the one from the unit):

```ini
[Service]
ExecStart=
ExecStart=/your/build/bin/llama-server --host 127.0.0.1 --port 8081 --models-preset %h/.config/llama-cpp/models.ini --models-max 1
```

Commands:

```sh
llama-cpp start     # start the router; the model loads on the first request
llama-cpp load      # load the model now
llama-cpp status    # service, model and VRAM state
llama-cpp unload    # release VRAM, keep the router
llama-cpp stop      # stop the service
llama-cpp restart
llama-cpp log 100   # last 100 journal lines
```

The server speaks the OpenAI API with model id `muse-glimmer`. Any OpenAI-compatible client works, for example a coding agent with an `openai-completions` provider at `http://127.0.0.1:8081/v1`. The [server README](tools/server/README.md) documents the router, presets and endpoints.

With mmproj loaded, VRAM peaks at about 21.0 of 21.5 GB on a 20 GB card. Remove the `mmproj` line from the preset if you hit OOM.

## Syncing with upstream

The fork does not rebase onto or merge upstream `master`. It takes only the upstream commits that help on gfx1100 (HIP backend fixes and speedups, model and parser fixes in use here), with `git cherry-pick -x` so each commit records its upstream source. Skip changes that only touch other backends or platforms.

The Muse parser fixes come from #35191 and #35283, which were open when picked. If upstream merges them with different content, replace the picked commits with upstream's final version; expect conflicts in `common/parsers/muse.cpp` and `tests/test-chat.cpp`. This README replaces upstream's, so keep the fork's version if a picked commit touches it.

## License

MIT, same as upstream. See [LICENSE](LICENSE). All credit for llama.cpp and ggml goes to the [ggml-org contributors](https://github.com/ggml-org/llama.cpp/graphs/contributors).
