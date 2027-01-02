# Usage

[Install and start](../README.md#quick-start) · [Host a server](HOSTING.md) · [All guides](README.md)

| Task | Jump to |
|---|---|
| Run a model | [Commands](#commands) · [Terminal](#terminal) · [Chat page](#chat-page) · [Tools](#tools-mcp) |
| Configure inference | [Model and device](#model-and-device) · [Context and memory](#context-and-memory) · [KV cache](#kv-cache) · [Sampling](#sampling) · [Speed](#speed) |
| Configure a server | [Flags](#server) · [Presets](#presets) · [Router](#router-file) · [Server API](#server-api) |
| Manage resources | [Prompt caching](#prompt-caching) · [Several GPUs](#several-gpus) · [Page cache](#page-cache) · [Environment](#environment-variables) |

Run `rustingstrata --help` to list commands and `rustingstrata serve --help`
to see the options for a particular command.

## Commands

| Command | What it does |
|---|---|
| (none) | Starts the server on http://127.0.0.1:8080 and opens the chat page. |
| `interface` | Asks for the model, the mode and the main settings, then runs the command they make. |
| `chat --model M` | Chat in the terminal. `-n` limits a reply (default 2048 tokens). |
| `generate --model M --prompt TEXT` | Generates `-n` tokens (default 32). `--prompt -` reads stdin. |
| `voice` | [Read text or run a duplex voice session](MINICPM_VOICE.md). |
| `rpc-worker` | [Run model layers on another machine](RPC.md#setup). |
| `serve` | Chat page and API server. See [Server API](#server-api). |
| `bench --model M` | Speed test. The default prompt repeats a paragraph; `--prompt-file FILE` repeats or truncates that file’s token IDs to each requested length. One untimed prefill warms up the model and each measured run starts with a reset. Defaults: `--pp 512,4096`, `--tg 128`, `--reps 3`. Matching a result against another engine: [dev/benchmarking.md](dev/benchmarking.md). |
| `calibrate --model M` | Measures the best settings for this machine. See [Calibration](#calibration). |
| `stats` | Prints what `serve` answered over all runs, by model and by API key name. |
| `update` | Replaces the binary with the newest release. `update --check` only checks. |
| `info`, `check`, `tokenize`, `perplexity`, `score` | Run with `--help`. See [tokenization and scoring](dev/compare-engines.md#tokenization-and-scoring). |

A failed command prints one `error: ...` line and exits with status 1. Colours go only to a terminal. `NO_COLOR=1`
turns them off.

`serve` adds each answered chat to `usage.json` next to the default models folder
(`~/.local/share/rusting_strata/usage.json` on Linux). Servers sharing that folder use `usage.json.lock` to take turns
updating the totals. To reset `stats`, stop the servers and delete only `usage.json`.

## Terminal

`rustingstrata interface` asks for the model, the mode (terminal chat, chat page, API server or speed test), GPU or CPU,
the context length and, for a server, the address. Enter takes the default in brackets. It prints the command it runs,
so you can copy it.

- Models: the last 10 picked here, the models folder, and the Hugging Face and llama.cpp caches. The last row takes a
  path to a file or a folder. `--models-dir DIR` lists another folder.
- GPUs: every NVIDIA card by default. For other cards type their numbers, such as 0,1.

| Flag | Default | What it does |
|---|---|---|
| `--pretty` | off | Status panel on stderr instead of the timestamped speed logs. Needs a terminal, not `TERM=dumb`. |
| `--graph` | off | Adds Braille graphs of prefill and decode speed. Requires `--pretty`. |
| `--status-interval T` | `500ms` with `--pretty`, else `2s` | `100ms` through `5s`. Or `STRATA_STATUS_INTERVAL`; the flag wins. |

`update` works on Linux and Windows x86_64. The old binary stays as `rustingstrata.old` until the next update. A
source build is replaced by the release build. A binary under `/usr/` or `/opt/` (the AUR package
`rustingstrata-bin`) or in winget's or Scoop's folders is left alone: use the package manager.

At start, `serve` and a double-clicked binary ask GitHub once, with a 5 s limit, and print one line if a newer release
is out. `STRATA_NO_UPDATE_CHECK=1` turns that off.

## Chat page

`rustingstrata` with no arguments opens the chat page. The page offers these models:

- The models folder: `%LOCALAPPDATA%\rusting_strata\models` on Windows, `~/.local/share/rusting_strata/models`
  elsewhere, or `serve --models-dir`.
- GGUF files in the Hugging Face cache (`~/.cache/huggingface/hub`, `HF_HUB_CACHE`, `HF_HOME`) and in llama.cpp's
  cache (`~/.cache/llama.cpp`, `LLAMA_CACHE`).
- Downloads from Hugging Face. Set `HF_TOKEN` for gated repos.
- A `.gguf` file by the full path the server sees. In a container that is a path inside the container.

Chats are kept on disk, one file per chat in `chats/` in the folder that holds `mcp.json` (see below). That works
when the page is opened on the same computer, or with the admin key. Otherwise the page keeps them in the browser.
The routes are `GET /api/chats` (`?q=` searches), `GET /api/chat?id=`, `POST /api/chat` and `POST /api/chat/delete`.

Empty sampler fields in the settings leave the server's flags in effect. `#selftest` after the address runs the page's
checks.

The models tab sets `--ctx`, `--kv`, `--cache-ram`, `--vram-margin`, `--mtp`, `--chunk`, `--parallel`, `--device`,
`--ple-rows` and `--auto-unload`. "Apply and reload" loads the model again with them. They stay until the server restarts. CPU threads
(`--threads`) set there give that load a thread pool of its own; 0 takes the server's back. For a GPU model with
no calibration file the page offers "calibrate".

The image projector (`--mmproj`) and the n-gram table (`--ple`) are set there too, by full path, and they belong to
the model that loads with them: another model keeps its own. Empty takes the default back (the flag, else a file next
to the model); `none` loads no projector.

A GGUF containing only the PLE n-gram table cannot run on its own. Select the matching model GGUF and enter the
table's path in the **n-gram table (PLE)** field. On the command line, use `--model model.gguf --ple table.gguf`.

`POST /api/load` does the same for a script, with the admin key only. It takes `"path"`, `"calibrate": true` and
`"options"`: `ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`, `chunk` (`"dynamic"` or a token count), `parallel`, `device` as a string such as
`"0,1"`, `auto_unload` in seconds (0 for never), `threads` (0 for the server's), `mmproj`, `ple`, `ple_rows` (`auto`,
`ram`, `disk`, or `""` for the `--router` section's or the server's own), `status_interval`, `pretty` and `graph`.

### Tools (MCP)

The chat page can call the tools of Model Context Protocol servers. List them in a JSON file, in the format other MCP
clients use. Pass it with `serve --mcp FILE` or `STRATA_MCP`. The default is `mcp.json` in the `rusting_strata` folder
that holds the default models folder.

```json
{"mcpServers": {
  "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]},
  "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
}}
```

- The `tools` switch beside `think` turns tools on. The tools tab in settings lists the servers and their tools, and
  says why a server did not start. Untick a server or a tool to keep it from the model.
- Each call waits for your answer unless "run tools without asking" is on. The tab also limits the tool rounds per
  reply and the length of a tool result.
- Tool definitions cost context and prefill time. The model needs a chat template with tool calls. The Qwen families
  have one.
- Only text results work. Resources, prompts, sampling and OAuth sign-in are not supported.
- `STRATA_MCP_TIMEOUT` (seconds, default 120) limits one answer from a server.
- On Windows a command starts through `cmd /c`. This path is not tested yet.
- API clients send their own `tools` and are not affected.

The routes are `GET /api/mcp`, `POST /api/mcp/reload` and `POST /api/mcp/call`. With keys set they need the admin
key. Without keys they answer only requests from the same computer that name it `localhost`, `127.0.0.1` or `[::1]`
and carry no proxy header (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`). Behind a reverse proxy or a tunnel always set
`--api-key`: a proxy that adds no such header looks like a local browser.

### Chat appearance

Open **Settings → Appearance** or click the palette icon in the sidebar. Purple is the default for new browsers.
Choose purple, green, blue, dark, white or orange, or enable **Follow the model** to switch colors automatically.
You can also change the message text size, turn on the multicolor status bar, or hide the welcome illustration.
Turn off **Animate the welcome scene** to keep the planet still. If your device requests reduced motion,
the scene stays still automatically.
These preferences stay in your browser.

Use the model picker beside the message box to switch models. **Settings → Models** lets you download a model
or load a local GGUF.

### Chat attachments and workspace files

Use **Attach**, paste, or drop files into the chat to include them in your next message. UTF-8 text and code
(up to 256 KB each) count toward the model's context. Images need a vision model. A message accepts up to
12 attachments including up to four images, with a combined limit of 5 MB. You can remove attachments before sending.

Open **Files** to create, upload, filter, edit or download workspace files before the first message. This works
without Docker. Drop files into the panel to store them on the server (32 MB each). To share a supported file
with the model, open it and choose **Attach**. Tools can also read workspace files when enabled.
Workspace access follows the same key and local access rules as the MCP routes above.

### Run commands

The model can run shell commands and keep files for each chat. Each command runs in a new Docker container, so Docker
must be installed and running. The settings show a "set up" button that builds the image (a few hundred MB, once).

- The container has no network, a read-only system, no extra rights, and limits on CPU (1), memory (512 MB),
  processes and time (20 s by default, at most 60 s). Output past 64 KB is cut.
- It runs as your user. Its only writable folder is `/workspace`, which is `workspaces/<chat id>` in the folder that
  holds `mcp.json`. Files there stay until the chat is deleted. One file may be up to 32 MB.
- `STRATA_SANDBOX_NET=1` turns the network on. `STRATA_SANDBOX_IMAGE` names another image; "set up" then pulls it.
- Do not give a command anything secret: the model sees its output.

Projects group chats. A project's chats share its instructions, which go before each chat's own system prompt, and
one folder: `workspaces/<project id>`, kept until the project is deleted. A project can use a folder on this computer
instead. Commands then change the real files there, so pick a folder you can lose or have a copy of. Every `.git`
in it (submodules too) is read-only for commands, and a `.git` a command makes anywhere in it is removed after it. A command can still change
or add any file, including scripts you run later, so use a folder you can check with `git diff` before you run
anything in it. A command can also lay out files that git reads as a bare repository; `git config --global
safe.bareRepository explicit` makes git ignore those.

The folder must exist. It cannot be the
disk root, your home folder or a folder that holds it, a hidden folder in home such as `~/.ssh`, a system folder such
as `/etc` or `/usr`, the folder that holds `mcp.json`, or a folder another project uses. It is never deleted by the
page: deleting the project leaves it as it is. The file list skips `.git`, `node_modules` and `target` and
shows at most 1000 files. Deleting a project keeps its chats, outside any project. Projects are kept in `projects/`
beside `chats/`. The routes are `GET /api/projects`, `POST /api/project` and `POST /api/project/delete`.

The routes are `GET /api/sandbox`, `POST /api/sandbox/setup`, `POST /api/sandbox/run`, `GET /api/sandbox/files`,
`GET /api/sandbox/file`, `POST /api/sandbox/file` and `POST /api/sandbox/delete`. They are guarded like the MCP routes:
with keys set they need the admin key, without keys they answer only this computer. Behind a reverse proxy or a tunnel
always set `--api-key`: a proxy that adds no such header looks like a local browser.

## Flags

Flags apply to `chat`, `generate`, `bench` and `serve` unless noted. A load prints the values it uses and where each
came from:

```
settings: ctx 32768, kv q8, chunk 2048 (calibration), mtp 1 (preset), short 32 (default), threads 6 (default), cache-ram 4096 MB, ctx-checkpoints 0 (step 8192)
```

### Model and device

| Flag | Default | What it does |
|---|---|---|
| `--gpu` | off | Runs on the GPU. Experts that do not fit in VRAM run on the CPU. |
| `--backend NAME` | `cuda` if it loads, else `vulkan` | `cuda`, `vulkan` or `hip` (AMD through ROCm, see [HIP.md](HIP.md)). |
| `--device LIST` | `0` | GPU index, or several. See [Several GPUs](#several-gpus). |
| `--fast-cpu` | off | Without `--gpu`: a faster CPU path, for a machine without a usable GPU. |
| `--threads N` | calibrated, else the cores | CPU threads for expert work. `--gpu` and `--fast-cpu` runs count physical cores (Linux, Windows and macOS), other runs logical ones. |
| `--image PATH`, `--video PATH` | none | Attach media to a supported model. See [vision input](VISION.md). |
| `--audio PATH` | off | Attach a mono 16 kHz PCM16 WAV to `chat` or `generate` with [MiniCPM-o 5.5](MODELS.md#minicpm-o-55). For spoken output see [voice](MINICPM_VOICE.md). |
| `--mmproj PATH` | an `mmproj*.gguf` next to the model | Projector for image input. See [VISION.md](VISION.md). |
| `--control-vector FILE` | none | Apply a GGUF control vector. Repeat for multiple vectors or use `--control-vector-scaled FILE:SCALE`. See `generate --help` for layer ranges and modes. |
| `--lora PATH:SCALE` | none | LoRA adapter at run time. See [LORA.md](LORA.md). |
| `--ple FILE` | below | Qwen3.8 Flash-Next: the GGUF with the n-gram table. Or `STRATA_PLE`. |
| `--ple-rows MODE` | `auto` | Where the n-gram table's rows are read: `ram`, `disk` (uncached by default) or `auto`. See [Page cache](#page-cache). |
| `--preset FILE` | none | Reads flags from a file. See [Presets](#presets). |
| `--verbose` | off | Prints the developer lines: what the driver offers, memory details, worker counters. Add them to a bug report. |

- `--fast-cpu`: much faster than Vulkan on a machine with no usable GPU. Greedy text can differ from the CPU
  reference at a near tie.
- DeepSeek, GLM, Hy4, Inkling 2, Kolibri and Gemma 4 ignore `--fast-cpu`. Models with multiple PLE layers and
  SenseNova-Loop (`sensenova_loop`) prefill token by token.
- Q1_0, PQ2_0, Q8_1 and Q8_K files run only on the CPU, MXFP4 files on the CPU, CUDA, Vulkan and HIP. PTQ1_0 weights (Ternary Bonsai from PrismML) are copied
  at load: 34/28 of the file's size in RAM, 6.3 GB for the 27B.
- `--ple`: a model file with no table (`per_layer_token_embd.weight`, a `-noPLE` file) takes the one `.gguf` next to
  it whose name has `PLE` in it. With none or several, the load stops and asks for `--ple`. The flag also names the
  shard of a split model that is in another folder. With your own table in `--ple`, the shard that held the old
  table can be deleted: the load skips the one missing shard. See [MODELS.md](MODELS.md).
- A `--ple`-named file used for a missing LAST shard may be a standalone n-gram GGUF with `split.no = 0`, but it must
  hold `per_layer_token_embd.weight`. `--ple` names one file and is used at most once; shards resolved from the
  model's folder must still match their number.

### Context and memory

Use the global `--watchdog` flag to stop inference if RAM runs critically low.
It is off by default. A trip prints `RAM WATCHDOG TRIP` and exits with code 3.
See [memory guard details](dev/internals.md#memory-and-cache-behavior).

| Flag | Default | What it does |
|---|---|---|
| `--resident-layers N` | unset | Keep the first N dense layers on the GPU and stream the rest from host RAM. `--weight-stream sync` or `async` selects the transfer mode. |
| `--ctx N` | 4096 | KV cache size in tokens. |
| `--vram-margin MB` | not set (512 for the expert slots) | VRAM left free. `512,256` is per device in `--device` order, `0:512,1:256` per GPU index. `/api/load`'s `vram_margin` takes the same three forms. |
| `--ram-margin MB`, `--max-ram MB` | 512, 0 | Host RAM left free, or an absolute cap. See [LORA.md](LORA.md). |
| `--cache-ram MB` | 4096 | Host memory for parked conversations. See [Prompt caching](#prompt-caching). |
| `--ctx-checkpoints N`, `--checkpoint-min-step N` | 8, 4096 | Saves the state every N tokens while a prompt is prefilled, at most `--ctx-checkpoints` per slot (GPU, models with recurrent layers), so a request that keeps only an earlier part of the prompt starts from there. See [Prompt caching](#prompt-caching). |
| `--arena` | off | Reads the model into RAM at load instead of mapping it, if it fits with 6 GB to spare. On a discrete Vulkan card the experts of a main-engine MoE that is not all in VRAM (Qwen4, Qwen3.6 and the like, not the [models outside it](#models-outside-the-main-engine)) then move to host memory the GPU copies from directly. That memory stays taken while the model is loaded; on RADV the GTT size limits it, half of the RAM by default (`ttm.pages_limit`), and experts without room stay where they were. NemoChonk on Vulkan and HIP: [the experts alone](MODELS.md#gpu-paths-fast-mode). On HIP, main-engine MoE models [hold expert pages in the mapped file](HIP.md#experts-outside-vram). |
| `--tail-skip R` | 0 (off) | Skips low-ranked experts outside VRAM. Faster decode, other answers. |
| `--kv-unified` (`serve`) | off | With `--parallel N`, `--ctx` is the total KV budget shared by the slots. See below. |

- `--ctx`: for Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 it limits prompt plus reply. Their default is the
  context the model was trained on.
  With `STRATA_G4_RESIDENT=1` (see [MODELS.md](MODELS.md#run-the-whole-model-on-the-card-experimental)) Gemma 4 also sizes the
  KV cache of its full-attention layers for this many positions (sliding-window layers keep a bounded ring of rows),
  and reserves 4096 without the flag.
- `--vram-margin MB`: MB the expert slots leave free, and the target for later device allocations too. Without it the
  slots leave 512 MB free and nothing else changes. Set 256 on a GPU that drives no display; 128 runs out of memory,
  and the floor is untested on CUDA. The driver reports free memory after other applications' allocations, so on a
  laptop leave room for the desktop. Gemma 4, Kolibri and Raon keep a reserve of their own inside that margin, and
  Inkling 2's pool puts the margin on top of its K/V room, so the same number loads fewer experts than without it.
- `--arena` drops the file from the page cache, except where it takes the experts alone. Before a later run that maps the model, `cat` the file to `/dev/null`.
- `--tail-skip R`: a token ranks its picked experts from 0 by routed weight. An expert outside VRAM at rank R or lower
  is not computed. With Qwen3.6's 8 picks a token, `--tail-skip 6` drops at most the last two.
- A run that drops any prints `tail skip: N of M CPU expert picks dropped`.
- `--tail-skip` works on the main engine and Inkling 2, not with `--parallel`, and on Inkling 2 not with
  `--fixed-experts`. The idea is PolyStrata's route tail skip.

- `--kv-unified` (`serve`): with `--parallel N`, `--ctx` is the total KV budget shared by the slots, not per slot.
  Each slot starts at `ctx / N`; a slot that needs more reclaims the KV of idle slots down to one token each, so a
  1M budget gives four 256k slots or lets one slot grow to ~1M. Prompt admission preflights the complete prompt
  (text tokens or expanded image rows) before any cache/prefill mutation and grows the slot once to the exact
  1 KiB-rounded target for the full prompt; planned victims are parked in RAM before shrinking, and the reservation
  stays effective across `sys`/`keep`/tail phases, short prompts, images, RAM unpark and automatic archive restore,
  so a fitting prompt does not grow at 90% of its capacity and a long prompt pays the whole-KV staging copy once.
  An infeasible whole prompt fails before any forward with the headroom error and no slot mutation. Decode growth
  remains proactive: once a slot passes 90% of its current capacity it grows to at least `cap + 2% of --ctx`
  (minimum 2K, rounded to 1 KiB) and enough for 10% headroom, so a long reply pays the whole-KV staging copy once
  per step instead of every 1K tokens. A standalone explicit restore is exact and grows only to the restored token
  count. `--ctx` must be at least `256 * N`; a smaller budget is rejected with an error naming `--ctx` and
  `--parallel`. Growth also checks **physical VRAM headroom**, not just the shared token budget: the replacement K/V
  set is sized from the installed buffers (so it follows `--kv`/`--k`/`--v` and the layout) and must fit the device's
  free memory after counting the target's old rows released before the copy, the `--vram-margin` floor and the bytes
  each idle slot frees down to one row. Idle slots are reclaimed largest-first until both constraints hold. On a
  backend whose pool trim provably returns freed blocks to the driver (CUDA), the precheck credits those target and
  victim releases plus the currently-unused allocator-pool bytes above the non-trimmable residual baseline (slack in
  backing allocations that still hold live buffers) that the staged growth's `trim_pool()` returns to the driver
  immediately before allocating the fresh set (`trim_pool()` there is the proof for the credit; the precheck itself
  stays read-only). Per-block sizes remain opaque and are never relied on for allocation fit; other backends, or a
  growth not on the trimming staged path, require guaranteed driver-free bytes only and never credit pool bytes. A required growth
  (whole-prompt admission, explicit restore, or a position past the current capacity) whose token budget fits is not
  started when the bytes do not fit; with no eligible idle victim (for example, all other slots hold active
  conversations) it fails before any allocation or victim shrink with an error reporting the needed and allocatable
  MiB, leaving the slot valid. **Proactive decode growth is best-effort**: while the position still fits the current
  capacity, a planning or growth refusal (headroom, victim preservation, pool trim, ...) is logged and skipped, and
  the request continues at the unchanged capacity; only a position past the current capacity propagates the error,
  and explicit admission/restore plans stay fail-closed. A pool-trim failure on the required staged-growth path goes
  through the existing rollback/baseline-recovery handling below. Independently of that point-in-time headroom check,
  the unified budget is
  a persistent per-device byte quota: the exact byte size of the shared K/V layout is derived from the installed
  buffers, installed K/V counts as live, and the unallocated remainder (`quota - live`) is reserved from every
  RustingStrata non-KV allocation after load (expert pool creation and resize, `/v1/vram`, lazy scratch, cuBLASLt and
  top-k scratch, retained CUDA/HIP graphs, vision buffers and the HIP/Vulkan private paths). A non-KV allocation
  that would consume that reserve is refused before reaching the allocator; K/V growth spends only its admitted
  resize lease and pending whole-prompt plans claim their net draw so competing reservations cannot double-commit
  the same protected bytes. Shrink, reset, replan, rollback, baseline rebuild, poisoning and model drop return the
  ledger to the exact installed byte count; the quota is disabled outside `--kv-unified`, and `--vram-margin` stays
  a separate floor applied after the reserve. A failed unified growth or shrink clears the request's whole-prompt
  reservation and leaves an explicitly accounted state: the previous caches restored by one rollback attempt, a
  coherent slot rebuilt at its base capacity, or a clean `kv_invalid` placeholder state. If a baseline rebuild cannot
  fit, one bounded recovery pass first parks and reclaims coherent inactive slots down to one row each and then
  retries the rebuild once; it never shrinks an active slot or unloads model/expert weights. If the rebuild still
  cannot fit, only that slot stays invalid and a later admissible request retries recovery; a resize/admission
  failure in a batched prefill is returned only to the failed job. Other processes or opaque driver allocations are
  outside the ledger, so the headroom check remains the last-resort guard and can still reject a request cleanly.
  The load log and the
  per-device `kv_quota` object of `POST /v1/vram` report quota, live, reserved, protected, inflight, free, effective
  margin and the known expert/prefill-scratch bytes. The reclaimed slot loses its VRAM prefix cache; its
  saved prefix is first copied into the bounded host-RAM pool (`--cache-ram`) so it can be restored later (see
  [Prompt caching](#prompt-caching)). One GPU only; on a 32 GB card a 1M budget needs a compact KV type
  (`--kv q8`/`q4`) and enough free VRAM for the whole replacement set. A slot's saved
  prefix is reused when the next prompt continues it (also after a restore); a diverging prompt parks it in RAM
  instead of clearing it or writing a multi-GB checkpoint synchronously.
- `--rope-scaling none|linear|yarn` changes the RoPE plan, not only the KV size. `yarn` and `linear` need
  `--rope-scale FACTOR` (2 doubles the context); `yarn` also needs `--yarn-orig-ctx N` and takes
  `--yarn-beta-fast`/`--yarn-beta-slow` (32/1, llama.cpp's defaults). A file carrying `{arch}.rope.scaling.*`
  metadata uses it when no flag is given. On a 262,144-token model,
  `--ctx 524288 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144` gives 512k: the KV is 5.4 GB at
  `--kv q8` (10.2 GB f16), so a 32 GB card holds one f16 slot or two q8 slots with every expert resident. CUDA and
  Vulkan are supported; HIP has the same kernels but was not run on AMD hardware.

### K/V cache

| Flag | Default | What it does |
|---|---|---|
| `--kv TYPE` | CPU: `f32`; GPU: `f16` | CPU: `f16` or `f32`. GPU: `f16`, `q8`, `q5`, `q4`, `q2`, `turbo4`, `turbo4-3`, `turbo4-2`, `turbo3`, `turbo2` or `turbo3-2`. |
| `--k TYPE`, `--v TYPE` | from `--kv` | CUDA/Vulkan: one half alone, such as `--k f16 --v q4`. No `turbo4-3`, `turbo4-2`, `turbo3-2`. CPU accepts only matching `f16` or `f32`. |
| `--kv-codec FILE` | off | [Serve Qwen4 with a matching cache codec](QWEN4-KV-CODEC.md). Experimental, single-slot CUDA or Vulkan. Codec prefill defaults to Q8. Also accepts `--kv q4` or `--kv f16`. |
| `--kv-stream` | off | Pages the KV cache between host RAM and a VRAM-resident pool, so a context far larger than VRAM runs. See [KV_STREAM.md](KV_STREAM.md). |
| `--kv-resident-mib N` | `0` (auto-size) | VRAM MiB the paged pool keeps resident for prefill. A nonzero value also turns `--kv-stream` on. |
| `--kv-resident-mib-decode N` | `0` (auto-size) | VRAM MiB kept resident for decode. The pool grows to the larger of the two budgets; prefill keeps the smaller active cap. |
| `--kv-stream-mtp` | off | Pages the MTP draft head's KV into the pool too (it keeps its contiguous cache by default — faster at 450K+ context). Also turns `--kv-stream` on. See [KV_STREAM.md](KV_STREAM.md). |


- On CPU, the default `--kv f32` preserves the legacy F32 history. Explicit `--kv f16` allocates 16-bit
  `half::f16` K/V storage with F32 accumulation and can cause normal rounding differences. GPU-only quantized or
  mixed modes are rejected on CPU, and `f32` is rejected on GPU.
- On CPU, sliding-window attention layers use ring-buffer storage capped at the configured window;
  full-attention layers and models using QSA retain their full history.

- `q8` halves the KV cache (345 instead of 650 MB at 32K). 32K decode is about 6% slower, 32K prefill 14%.
- `q4` and `q2` take about 28% and 19% of the f16 size, for very long contexts. q2 differs most from f16.
- `turbo4` (TurboQuant) takes about 28% of the f16 size (72 B per 128 values). `turbo3` packs in 3 bits,
  50 B per 128 values; the other turbo types are narrower. A composite name (`turbo4-3`, `turbo3-2`) pairs a K and a V
  half, and a `turbo3` half is 3-bit like `turbo3`, not 4-bit.
- Every type but `f16` rounds keys and values, so the output can differ.
- The head size must be a multiple of 32. `--llama-numerics` needs the f16 cache.
- Vulkan takes `f16`, `q8`, `q4`, `q2` and `turbo*` (including split `--k` / `--v`).
- Give `calibrate` the `--kv`, `--k` and `--v` of the runs that will use the result.
- A model with experts keeps `--ctx` of K/V for its one slot: the expert slots take the VRAM a cache that started
  small would grow into. `STRATA_KV_GROW_MOE=1` starts it at 512 positions and doubles it when needed, and the expert
  slots get the difference. Qwen3.8-Flash-Next (q8, `--vram-margin 3000`, one slot) then decodes 37.7/35.2/44.7
  instead of 35.8/33.7/42.3 tok/s at 8K/32K/64K, with 144 to 1300 more experts resident.
- `STRATA_KV_WINDOW=1`: a cache that cannot grow for lack of VRAM keeps the last `cap - chunk - 128` positions
  (rounded up to 128) as a sliding window and drops the older rows, instead of failing with "no VRAM to grow a slot's
  KV cache". A line says where the window starts. Greedy output equals a full cache attending through the same window.
  The window drops BOS and the system prompt once it passes them, so it is off by default. With `--mtp`, and for a QSA
  model on Vulkan, the error stays.

#### KV cache in host RAM

`STRATA_KV_HOST=all` keeps the KV cache of every attention layer in host RAM instead of VRAM, and the VRAM it frees
holds expert slots. `STRATA_KV_HOST=N` moves the layers from block N on, counted from 0 (`0` is the same as `all`).
Any other value, such as `ALL`, a negative number or a block past the last, moves nothing. The `--kv-host all` and
`--kv-host N` flags override this variable for the current model.

It buys experts and costs decode speed. The cache is pinned memory the GPU maps, so the page cache cannot reclaim
it, and on CUDA and HIP a dense attention layer then decodes on the CPU on every logical core
(`STRATA_HA_THREADS` sets the count), reading its whole cache each token: a 28K context costs most of that decode.
A sparse, sliding-window or sink layer stays on the GPU and reads only what it attends to. The MTP head keeps its
K/V in VRAM whatever `N` is. Every `--parallel` slot pins its own whole `--ctx`, so size `--ctx` and `--parallel`
to fit; the load does not check the RAM. That needs `--kv f16`, `q8` or `q4` — with `q2`, a turbo type or
different `--k` and `--v` types the GPU reads the cache over PCIe instead. On Vulkan the cache is host-visible and
every layer decodes over the GPU on PCIe.

How the allocations are made per backend, the huge-page and coherency rules, prefill staging, and the measured
effect on a 6 GB card: [dev/internals.md](dev/internals.md).

#### Paged KV streaming

`--kv-stream`, or a nonzero `--kv-resident-mib` / `--kv-resident-mib-decode`, moves the full-attention
layers' KV cache into a VRAM-resident pool backed by pinned host RAM: 256-token pages move between the
two over the copy engine on a side queue that overlaps compute, and the two budgets size the pool for
prefill and for decode. f16/q8/q4/q2 caches, QSA models and `--mtp` compose; the turbo modes are not
paged yet, and a run that cannot use the pool says so and keeps the contiguous caches. Both model
families page. [KV_STREAM.md](KV_STREAM.md) has the flag table, the fallbacks and every measured number.

--|
| `--chat-template FILE` | the model's | Builds the prompt with a Jinja template file (`chat` and `serve`), like llama.cpp's `--chat-template-file`. |
| `--jinja` | off | Builds the prompt with the model's own template as written, instead of the built-in renderer. |

Use `--chat-template` for a finetune's or base model's template, or your own edits. Tool calls and thinking still
follow the model's own format, so a template that changes the tool-call format breaks tool calls. The template sees
what llama.cpp gives it: `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`, `enable_thinking`,
`preserve_thinking` and `reasoning_effort`, plus `raise_exception` and `strftime_now` (UTC). An error in the template
stops the start with the file and line. In `serve`, an error the template raises for a request gives `400`. Both
flags work with the Qwen-family models only.

### Sampling

At `temperature=0` the sampler picks the highest logit and ignores `seed`, but adaptive expert placement, batch size and
floating-point rounding can still change a close decision. For a repeatable Qwen4 run, keep the backend, weights and
prompt and use `--fixed-experts --llama-numerics --parallel 1 --mtp 0` from the same cache state.

The defaults are the GGUF's own `general.sampling.*` values (llama.cpp's keys: `top_k`, `top_p`, `min_p`, `temp`,
`penalty_repeat`, `penalty_last_n`); a flag on the command line overrides its key and a request field overrides both.
Decoding is greedy when neither the GGUF nor `--temp 0` asks otherwise, with `STRATA_VERBOSE=1` a line says so. A bare
`serve` on a model whose GGUF sets `temp` (Qwen4's sets 1.0, `top_k` 20 and `top_p` 0.95) samples at that temperature
and so skips the GPU's greedy decode step. The models with their own decoder (`glm5-next`, `deepseek41`,
`hy_v4_flash`, `kolibri1`, `gigachat4`, `raon1`) stay greedy and ignore these settings; Inkling 2, NemoChonk Nano and
Gemma 4 use them. The penalties and DRY need a temperature above 0, and count only the tokens of the reply, not a tool
call.

| Flag | Default | What it does |
|---|---|---|
| `--temp T` | the GGUF's, else 0 | Sampling temperature; 0 is greedy. |
| `--top-k K` | the GGUF's, else 0 (all) | Samples only from the K most likely tokens. |
| `--top-p P` | the GGUF's, else 1 | Top-p. |
| `--min-p P` | the GGUF's, else 0 (off) | Drops tokens whose probability is below P times the best token's. 0 to 1. |
| `--seed N` | from the clock | Random seed. |
| `--presence-penalty X`, `--frequency-penalty X` | 0 | As in the OpenAI API, -2 to 2. |
| `--repeat-penalty X` | the GGUF's, else 1 (off) | Lowers every token among the last `--penalty-last-n` of the reply. 1.1 is usual. |
| `--penalty-last-n N` | the GGUF's, else 64 | Window of the three penalties. 0 turns them off, -1 takes the whole reply. |
| `--dry-multiplier X` | 0 (off) | The DRY sampler, against repetition loops. |
| `--dry-base X`, `--dry-allowed-length N` | 1.75, 2 | DRY base, and the repeat length that stays free. |
| `--force-sampling` | off | `serve`: ignores the sampling fields of requests. |

### Thinking

| Flag | Default | What it does |
|---|---|---|
| `--think`, `--think false` | on | Enables or disables thinking in `chat` and `serve`. SparkV1.1 also supports `generate --think`. |
| `--thinking-budget N` | 0 (no limit) | Ends thinking after N tokens by inserting ``</think>` (`chat` and `serve`). |
| `--reasoning-effort LEVEL` | none | `serve`: the `reasoning_effort` of a request that sends none. |
| `--preserve-thinking false` | on | Follows the template. See [Prompt caching](#prompt-caching). |

`--reasoning-effort` takes `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to
0.99 (Inkling 2); any other value stops the start, and `none` turns thinking off. The levels act only on models whose
template reads one. Qwen4 takes `xhigh`, `high` and `low`.

Zero disables only the **forced** closing of `--thinking-budget`: natural `<think>` / `</think>` markers written by
the model are always tracked, even with an unlimited budget, so reply penalties follow the current phase (including
markers split across output pieces).

#### Chat templates

**Prompt rendering and reply parsing are separate.** `--jinja`, `--chat-template` and `--chat-template-file` choose
how an outgoing *prompt* is rendered. They do **not** choose the parser that turns an incoming *reply* into
`tool_calls`: that parser is built in and is selected from the model's own GGUF `tokenizer.chat_template` by
`Template::detect` (`src/chat.rs`), regardless of any external file. A valid external template can therefore render
correctly while the model emits a tool-call format the built-in parser cannot structure; in that case the reply goes
out as plain assistant text. See [Tool-call reply formats](#tool-call-reply-formats-main-engine) below.

| Flag | Default | What it does |
|---|---|---|
| `--jinja` | off | Builds prompts with the model's own GGUF `tokenizer.chat_template` as written, instead of the built-in renderer (`chat` and `serve`). |
| `--chat-template FILE` | the model's | Upstream's name for a Jinja prompt template file (`chat` and `serve`). Alias of `--chat-template-file`. |
| `--chat-template-file PATH` | the model's | The fork's name for the same file; implies `--jinja` and is also served from `POST /apply-template`. |

Use `--chat-template` for a finetune's or base model's template, or your own edits. Tool calls and thinking still
follow the model's own format, so a template that changes the tool-call format breaks tool calls. The template sees what
llama.cpp gives it: `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`, `enable_thinking`,
`preserve_thinking` and `reasoning_effort`, plus `raise_exception` and `strftime_now` (UTC). An error in the template
stops the start with the file and line, and in `serve` an error it raises for a request gives `400`. Both flags work
with the Qwen-family models only.

Without `--jinja` the built-in renderer picks a format from markers in the template text and produces exactly the
prompts it did before. With it every `chat_template_kwargs` key is put at the top level of the template context,
including keys this server does not otherwise read (`terse`, `decisive`, `arrow_memory`, `status_line`,
`think_cadence`, ...), alongside the OpenAI `tools` array and `add_generation_prompt`; the template also sees
`bos_token`, `eos_token`, `enable_thinking`, `preserve_thinking`, `reasoning_effort`, plus `raise_exception` and
`strftime_now` (UTC). `enable_thinking` and `preserve_thinking` come from the request when it sets them, else from
`--think`/`--preserve-thinking`. An error in the template stops the start with the file and line; in `serve`, an
error a template raises for a request gives `400`. Qwen3.8 "sharp"/"froggeric" templates rendered this way are
byte-identical to llama-server's `/apply-template`. Reply parsing still uses the built-in parser selected from the
GGUF on both paths (never the external file). Prefix reuse works with the flag too: the reusable system and history
prefixes are the shared prefixes of renders with and without the generation prompt, so
`usage.prompt_tokens_details.cached_tokens` keeps working; a trailing assistant message is continued by rendering
the whole Jinja chat and cutting at that message's content (`prompt_open`). Assistant `tool_calls` keep the client's
`id` byte-for-byte, so every `tool` message's `tool_call_id` matches the call it answers; a call sent without an
`id` gets the stable fallback `call_{i}` (zero-based position in that assistant message). The fallback is never
used to rename a supplied ID. Both file flag names (`--chat-template` and `--chat-template-file`) are restricted
to Qwen-family models: a model whose architecture is one of the engine's own formats is refused with an error
naming the flag, regardless of which name was used.

### Speed

| Flag | Default | What it does |
|---|---|---|
| `--chunk N`, `--chunk dynamic` | calibrated, else 4096; `dynamic` rests at `STRATA_CHUNK_MIN` (256) | Prefill chunk in tokens (GPU). `dynamic` lets each prompt take the buffer it needs out of the expert arena. |
| `--short N` | calibrated, else 32 | Prompts shorter than N tokens go token by token. |
| `--mtp [N]` | calibrated, else 0 | Drafts N tokens a step with the model's MTP head. |
| `--mtp-model PATH` | an MTP head next to the model | Takes the MTP head from a companion GGUF. Without the flag, a model with no head takes `mtp-<model file name>` from its folder, or the only MTP head there. |
| `--draft-model PATH` | none | Drafts with a separate model. Needs `--gpu`. Not with `--parallel`. |
| `--spec-type LIST` | `none` | Drafts from text already in the context, with no draft model. |
| `--spec-draft-n-max N` | 16 | `--spec-type`: most draft tokens checked per step. |
| `--spec-ngram-size-n N`, `--spec-ngram-size-m N`, `--spec-ngram-min-hits N` | 12, 48, 1 | `--spec-type`: key length, draft window, hits before drafting. |
| `--lookup-cache-static FILE`, `--lookup-cache-dynamic FILE` | none | `--spec-type`: lookup cache files. |
| `--prefill-cpu`, `--cpu-frac F` | off, adapts | Prompt chunks run a share of the experts outside VRAM on the CPU. `--cpu-frac` fixes the share, 0 to 1. Output can differ slightly. |
| `--pin` | off | Pins the CPU expert threads to physical cores. Measured on one machine only. |
| `--host-share N` | 0 (off) | Needs `--arena`, CUDA. It was slower in every measurement. |
| `--no-fused` | off | Uses the two-pass CPU expert path. |
| `--fixed-experts` | off | Never moves experts, for runs that repeat. Or `STRATA_FIXED_EXPERTS=1`. To repeat across restarts, fix the expert budget too: it follows the free VRAM at load. Set `STRATA_EXPERT_MB` (Qwen family) or `STRATA_DS_GPU_EXPERTS` (NemoChonk). |
| `--llama-numerics` | off | Matches llama.cpp's numerics for parity runs. Slower. |

- `--chunk`: without the flag, a GPU load that runs out of VRAM halves the chunk down to 512 and says so. With a fixed
  `--chunk N` the load fails. A model that cannot hold the arena loads a fixed 4096 instead (and halves that on the same
  retry); a `dynamic` load that still runs out of VRAM halves `STRATA_CHUNK_MAX` first, down to `STRATA_CHUNK_MIN`.
- `--chunk dynamic` uses GPU memory independently of `--arena`, which loads weights into system RAM.
  One GPU arena holds the expert pools from its start and the prompt's buffer at its top, so the VRAM a
  prompt does not use stays with the experts (6180 slots resident against 6060 with `--chunk 2048` on a 16 GB card). A
  prompt longer than the buffer hands the coldest experts to a host buffer, page-locked where the backend registers it
  for writes, and the pools take that VRAM back after it. The buffer costs up to a quarter of the RAM, and that cap is
  also how far the chunk grows (`STRATA_CHUNK_MIN`/`STRATA_CHUNK_MAX` bound it). With `--arena` on a discrete Vulkan card
  and all experts in the host memory it copies from, there is no such buffer: they come back from there (not with
  `--fixed-experts`). A fixed chunk reserves its scratch at
  the load and keeps no host copy. With `--vram-margin` set, the arena leaves the margin plus the scratch made after it
  free (QSA buffers, the int8 activation rows of the largest chunk), on every backend. A dense model, a LoRA, `--parallel` above 1, a multi-stream model,
  `STRATA_MAP_EXPERTS`, `STRATA_KV_GROW_MOE` other than `0`, and a load with no RAM for that host buffer keep a fixed
  4096-token chunk and say so, and an explicit `STRATA_EXPERT_MB` slot budget is not used (the arena sizes the pools).
  `--kv-unified` needs `--parallel` above 1, so it always keeps a fixed chunk and reports that fallback.
- NemoChonk Nano takes `--chunk` too, with 1024 tokens as its default. With `STRATA_NEMO_FAST=1` on CUDA, Vulkan or HIP the default
  is 8192, halved down to 1024 where the VRAM is short, and `dynamic` takes the largest chunk that fits each prompt, up to
  `STRATA_CHUNK_MAX`. Elsewhere `dynamic` runs 1024 and says so. See [MODELS.md](MODELS.md#gpu-paths-fast-mode).
  If adding a second GPU moves recurrent layers to the CPU, check the device order. The GPU path needs all recurrent
  projections on the first device. Try the card with more free VRAM first and set `STRATA_DS_PLAIN_FIRST=1` to keep
  plain weights there while the budget and state reserve allow. Compare the same prompt with one card and look for
  CPU fallback warnings. A smaller `--ctx` or `--chunk` can also leave more space for state and scratch.
- `--mtp` needs a GGUF with an MTP head, such as the Qwen3.6-35B-A3B MTP files. [MODELS.md](MODELS.md) says which models
  have one and which need `--mtp-model`. Gemma 4 takes its drafter only from `--mtp-model`
  ([details](MODELS.md#draft-with-the-mtp-file)).
- Drafts pay most when the experts are in VRAM. With experts on the CPU it depends on the model and the card.
  Qwen4-35B-A3B UD-Q2_K_XL with 8 to 10% of its experts in VRAM (GTX 1660 SUPER, 1.8.8) decoded 15% faster with
  `--mtp 1` than without drafts, 7% faster with `--mtp 2` and 3% slower with `--mtp 3`. Qwen3.8-Flash-Next IQ2_XS on a
  12 GB card, with CPU experts on most tokens, decoded slower with `--mtp 1`.
- Drafts keep the sampling distribution. Greedy output can differ at a near tie. A request with a grammar or a logit
  bias runs without drafts.
- `--draft-model` takes a DFlash or DFlash2 draft made for this target, or a smaller model with the same vocabulary. It
  replaces the target's own MTP head. A DFlash file that does not fit the target is refused. `--mtp N` caps the drafts
  per step (default 4, or the block size minus one for DFlash).
  With partially offloaded experts, the default cap drops to three. Eight-token DFlash2 drafts with a selector
  try one draft after two blocks with no matches and restore the cap after two consecutive matches.
  `STRATA_DFLASH_BLOCK` fixes the block size and disables this adjustment.
- `PATH` is a `.gguf` file, a Hugging Face `.safetensors` file with its `config.json` next to it, or a directory holding
  either. A safetensors DFlash checkpoint is converted once, to `model-dflash-q4_0.gguf` next to the source.
- `--spec-type` takes a comma-separated list of `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`
  and `ngram-cache`. It pays on output that repeats the prompt: code edits, quoting, structured data.
  With `--mtp` on a model with DeltaNet layers, such as Qwen4, n-grams of up to 3 tokens take over once the head guessed
  8 tokens in a row right, until one is wrong.
- `--spec-type` works with `--parallel > 1` (one drafter per slot, verified one slot at a time); `--mtp` also works
  there and combines with the lookup in the hybrid path. Inkling 2 drafts with `--draft-model` (a DSpark file) and
  `--spec-type`, on the GPU only, and ignores `--mtp`/`--mtp-model` with a warning.
- `STRATA_PREFILL_CUBLAS=1` (CUDA, opt-in) runs the dense prefill GEMM of every CUDA-supported integer quant type
  (`Q8_0`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, `Q2_0`, `Q2_K`..`Q6_K`, `IQ1_S`..`IQ4_NL`, `TQ1_0`/`TQ2_0`/`PTQ1_0`, `NVFP4`,
  `MXFP4`) as a whole-matrix dequantization to f16 followed by a cuBLASLt f16 GEMM, instead of the fused m8n8k4
  kernel. Float, trellis and non-CUDA types stay on the fused path. On a V100 the measured prompt processing was about
  1.6-1.9x faster (27B IQ4_XS: 478 to 764 tok/s at 512 tokens, 424 to 707 at 49k; those numbers predate the wider type
  support). It is off by default because the accumulation order can change near-tie greedy tokens.
  `STRATA_PREFILL_CUBLAS_SCRATCH_MB` caps each scratch buffer (default 256 MiB, 0 = no cap); a missing library or an
  over-cap matrix falls back to the fused kernel. `STRATA_PREFILL_CUBLAS=0` disables it.
- `STRATA_MOE_HMMA=1` (CUDA, opt-in, off by default) runs the IQ4_XS routed-expert prefill on the sm_70/Volta HMMA
  tensor cores through the existing grouped tile list (`128` weight rows x `128` activation rows x `K64`, 8 warps,
  two-stage shared memory). Weights are dequantized as in the fused f16 path (`dl = h2f(d) * (ls - 32)` in f32, each
  signed IQ4_XS codebook value times `dl` rounded to f16) and activations are read directly from the f32 input and
  rounded to f16 (round-to-nearest) once per K step; `mma884` accumulates f16 products in f32 in K order (gate/up
  share the same input via `SAME_X`, down reads its group's rows). Only Volta (not sm_80+, Turing or Pascal),
  IQ4_XS, aligned shapes (`rows % 128 == 0`, `cols % 256 == 0`), `act` 0..=2, a valid tile list, sufficient shared
  memory, non-`STRATA_GEMM_FMA`, non-`--llama-numerics` and a worthwhile grouped grid dispatch; every other
  type/shape/small or sparse group and all decode/verify keep the existing fused f16 path. `STRATA_MOE_HMMA=0` or
  unset disables it. Weight and activation rounding match the fused path, but the f32 accumulation order can differ,
  so near-tie greedy tokens can differ; it stays opt-in off by default.
- Inkling 2 drafts with `--draft-model` (a DSpark file) and `--spec-type`, on the GPU only. It ignores `--mtp` and
  `--mtp-model` with a warning.

### Server

| Flag | Default | What it does |
|---|---|---|
| `--model PATH` | none | The model to load. Without it the client or the chat page picks one. |
| `--router FILE` | none | Serves the models of FILE, one loaded at a time. See [Router file](#router-file). |
| `--default-model NAME` | none | With `--router`: the section loaded at startup. |
| `--open` | off | Open the chat page in your browser when starting `serve`. |
| `--max-per-key N`, `--max-waiting N` | unlimited | [Limit concurrent requests and connections](HOSTING.md#limits-per-request). |
| `--addr ADDR` | `127.0.0.1:8080` | Address to listen on. |
| `--models-dir DIR` | the models folder | Folder of `.gguf` models the chat page offers. |
| `--api-key KEY` | none | The admin key: `Authorization: Bearer KEY` on every request. |
| `--parallel N` | 1 | Requests answered at once (GPU). See [Parallel requests](#parallel-requests). |
| `--max-tokens N` | what the context leaves | Most reply tokens a request may ask for, and the default. |
| `--max-body MIB` | 8 | Largest HTTP request body in MiB (saved chats and sandbox files keep at least 256 / 48 MiB). |
| `--auto-unload SECONDS` | never | Frees the model after this time without a chat request. |
| `--alias NAME` | the file name | Model name in `/v1/models` and in the replies. |
| `--no-webui` | off | Serves only the API. `/` answers `404`. |
| `--cors-origin LIST` | none | Origins whose pages may call the server from a browser, or `*`. |
| `--allowed-hosts LIST` | `STRATA_ALLOWED_HOSTS` | Allows a LAN name such as `ai-server.lan` when bound to `0.0.0.0`. |
| `--mcp FILE` | `STRATA_MCP` | See [Tools (MCP)](#tools-mcp). |
| `--slot-save-path DIR`, `--prompt-cache PATH` | none | See [Prompt caching](#prompt-caching). |
| `--api-keys FILE`, `--usage-log FILE` | none | Customer keys and the request log. See [HOSTING.md](HOSTING.md). |

- `--auto-unload 600` frees the VRAM and the process memory after 600 seconds. The next chat request loads the model
  again and prefills its whole prompt. Meanwhile the model stays in `/v1/models` with its last effective context
  limit. `/health` reports the same limit in `max_context` and answers `200` with `"unloaded": true`.
- `--cors-origin http://127.0.0.1:9999` answers a preflight `OPTIONS` with `204` before the key check. Set `--api-key`
  with it: without a key any page the browser opens may use the server.

### Presets

`--preset FILE` goes after the command. The file has one `name = value` line per flag, named with `-` or `_`.

```toml
# qwen-32k.toml
model = "/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
ctx = 32768
kv = "q8"
fixed_experts = true
device = [0, 1]
```

```bash
rustingstrata serve --preset qwen-32k.toml --ctx 8192   # a flag on the command line wins
rustingstrata calibrate --preset qwen-32k.toml          # writes the tuned chunk, mtp, short and threads into the file
```

- A key that only another command takes is skipped, so one file serves `serve`, `chat` and `calibrate`.
- A key that is no flag at all is an error. A flag can be set to `true` but not turned off from the file.
- `calibrate --preset` replaces the lines the file had and keeps the comments.

### Router file

`serve --router FILE` serves several models from one file, one loaded at a time. The file uses the preset syntax: the
`name = value` lines above the first section are flags for the server and every model, and each `[name]` section is one
model, named by its section header.

```toml
# router.toml
addr = "0.0.0.0:8080"
kv = "q8"

[small]
model = "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"   # a path, relative to the router file's folder
ctx = 32768

[big]
model = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF:Q6_K"   # a Hugging Face model
ctx = 262144
temp = 0.85
```

- A chat request whose `model` is a section name loads that model with its flags; the models folder is offered too. The
  router's models come first in `/v1/models`, under their aliases.
- `model` is a path relative to the router file's folder, or a Hugging Face `owner/repo/file.gguf` or `owner/repo:TAG`.
  A file that is not on disk is downloaded into the models folder at startup, before the server listens.
- Several sections can name the same file. For example, `[precise]` and `[creative]` can both set `model = "a.gguf"`
  with different `temp` values. Switching section names reloads the model with the chosen settings. Loading by path
  without a section name uses the first matching section in file order.
- A section's flags replace the shared ones for that model; flags on the command line win over both. A sampling flag
  (`temp`, `top_k`, ...) set in the file or on the command line also wins over the same field of a chat request, for
  the file's models.
- `--default-model NAME` loads a section at startup instead of loading none until a request names one; above the first
  section it is `default-model = NAME`. It also takes a model file, as `model` in a section.
- `--router` conflicts with `--model` and `--alias`, and goes without `--preset`: the file holds the flags itself.

### Calibration

```bash
rustingstrata calibrate --model model.gguf
rustingstrata calibrate --model ~/models     # every model in the folder and its subfolders
```

`calibrate` measures the best chunk, draft count, short-prompt threshold and CPU thread count. Later runs read them unless flags override.
The options and the file names are in [CALIBRATION.md](CALIBRATION.md).

The result goes to `~/.cache/rusting_strata`, to `$XDG_CACHE_HOME/rusting_strata` when that is set, or to
`%LOCALAPPDATA%\rusting_strata` on Windows. In a container, set `XDG_CACHE_HOME` to a mounted path: `docker run --rm`
otherwise discards the file on exit.

CUDA NVRTC cubins use that same directory by default. `STRATA_CUBIN_CACHE_DIR` moves **only** the compiled kernels,
for several runs or a service that need to share a writable cubin directory; routing profiles, calibration results
and the HIP paths stay where `XDG_CACHE_HOME` puts them. The cache key hashes the generated source, the target
architecture and the NVRTC tag (toolkit version plus `STRATA_NVRTC_OPTS`), so a cubin is reused
only for the same triple, and the NVRTC version/architecture guards still apply. Writes are published by
rename, so parallel processes cannot read a partial cubin.

## Server API

The chat page's **Stop** button closes the request. API clients can also disconnect during prefill.
The server checks between chunks and skips the rest of the prompt. Work already submitted to the GPU
can still finish. If you use a reverse proxy, it needs to forward client disconnects to the server.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer secret" -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'

# Claude Code. OpenCode and other agents use the OpenAI address.
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local \
  ANTHROPIC_SMALL_FAST_MODEL=local claude
```

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, streamed or not. |
| `GET /v1/models/{id}` | One model visible to this key, or 404. Percent-encode the ID in the path (`%20` for a space, `%25` for a literal percent sign). |
| `GET /v1/models` | The loaded model first, then every other model the chat page offers. |
| `POST /v1/messages` | Anthropic Messages API: text, `tool_use` and `tool_result` blocks, the key in `x-api-key`. |
| `POST /v1/messages/count_tokens` | Token count of a Messages request. |
| `GET /props` | As llama-server: `default_generation_settings.n_ctx`, `n_ctx_train`, `model_alias`, `total_slots`. |
| `POST /tokenize`, `POST /detokenize` | As llama-server. |
| `GET /slots` | Live GPU slots. During a request, `n_prompt_tokens` is the full prompt size and `n_prompt_tokens_processed` advances during prefill. Both reset to zero when idle. Customer keys see only their own slots. |
| `POST /slots/0?action=save` | Also `restore` and `erase`. See [Slot save and restore](#slot-save-and-restore). |
| `POST /v1/vram` | See [Lend VRAM](#lend-vram). |
| `POST /api/load` | See [Chat page](#chat-page). |
| `POST /api/unload` | Frees the model, as `--auto-unload` does. Also `/models/unload` as llama-server. See below. |
| `GET /health` | See [HOSTING.md](HOSTING.md). |

`POST /api/unload` needs the admin key. The body is empty, `{}`, or llama-server's `{"model": "name"}` (the name
is not checked: one model is loaded at a time). A server with a key also takes a form post. A server without keys
takes only JSON, so another web page cannot send it from the browser. Requests already running finish first. The
reply comes after the model is freed: `{"status":"ok","success":true,"unloaded":true,"model":"<name>"}`, with
`"model":null` when no model was loaded. The next chat request loads the model again, also without `--auto-unload`.

### Request fields

| Field | What it does |
|---|---|
| `model` | A name from `/v1/models`: the file name without `.gguf`. Another name than the loaded one switches the model. |
| `temperature`, `top_k`, `top_p`, `min_p`, `seed` | Sampling; overrides the flags and the GGUF's `general.sampling.*`. Left out, the flag's value applies, else the GGUF's. |
| `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `penalty_last_n` | As the flags in [Sampling](#sampling). |
| `dry_multiplier`, `dry_base`, `dry_allowed_length` | The DRY sampler. |
| `max_tokens`, `max_completion_tokens` | Reply limit. Without it and `--max-tokens`, a reply runs until the model stops or the context is full. |
| `stop`, `n` | `stop` takes up to 16 strings. `n` must be 1. |
| `logit_bias` | -100 to 100, added to the logits. -100 and `false` ban the token. |
| `grammar` | llama.cpp's GBNF as a string, such as `root ::= "yes" \| "no"` or `grammars/json.gbnf`. |
| `response_format` | Makes the reply JSON. |
| `tools`, `tool_choice` | As in the OpenAI API. `tool_choice: "required"` does not force a call. |
| `chat_template_kwargs.enable_thinking` | Thinking on or off. Anthropic: `thinking: {"type": "enabled"}` or `{"type": "disabled"}`. |
| `reasoning_effort` | `"none"` turns thinking off on every model. It has priority over `enable_thinking`. |
| `thinking_budget`, `chat_template_kwargs.thinking_budget` | Overrides `--thinking-budget`. Anthropic: `thinking.budget_tokens`. |
| `chat_template_kwargs.preserve_thinking` | Overrides `--preserve-thinking`. |

- `model`: replies in progress end first, and the request is answered after the load. An unknown name is answered by
  the loaded model. A failed load gets `503` with the reason, and the next chat request loads the model that was there
  before. With API keys only the admin key sees the other models and switches.
- `logit_bias` takes the OpenAI object `{"15339": -100}` and llama.cpp's list
  `[[15339, -100], ["hello", 5], ["hello", false]]`. A text applies to each of its tokens. An unknown token id is a
  `400`.
- `grammar`: the reply ends only once the grammar is complete. Thinking is off unless `enable_thinking` turns it on.
  Then the grammar holds from `</think>` on. A grammar that does not parse is a `400` with the reason.
- `response_format`: `{"type": "json_object"}` takes any JSON object. `{"type": "json_schema", "json_schema":
  {"schema": {...}}}` or llama.cpp's `{"type": "json_object", "schema": {...}}` takes JSON that fits the schema.
  `{"type": "text"}` is the default. With `grammar` in the same request it is a `400`.
- A schema may use `type` (one or a list), `properties`, `required`, `items`, `enum`, `const`, `anyOf`/`oneOf`,
  `allOf` of one schema and local `$ref`s (`#/$defs/...`). Lengths, counts, `pattern`, `format` and number bounds are
  not checked.
- `/v1/messages` takes neither `grammar` nor `logit_bias`.
- A request whose last message has role `assistant` and no tool calls continues that message. The reply holds only the
  new text.
- A prompt longer than the context gets `400` with `prompt is too long: N tokens, the limit is M (the request exceeds
  the available context size; raise --ctx)`. Agents such as Pi start their compaction on it.
- The prompt follows the model's own chat template, rendered like llama.cpp's `--jinja`. See [Chat templates](#chat-templates)
  to use another.
- Inkling 2 with thinking off makes the reply start with the answer, except in a request that declares tools.
  Per-model thinking levels are in [MODELS.md](MODELS.md).
- `POST /tokenize` takes `{"content": "text", "add_special": false, "with_pieces": false}` and gives
  `{"tokens": [...]}`. With pieces each entry is `{"id", "piece"}`. `POST /detokenize` takes `{"tokens": [...]}` and
  gives `{"content": "text"}`.
- `GET /v1/models` carries the context in the shapes OpenAI-compatible clients commonly read: `context_length`,
  `max_context_length`, `max_model_len`, `context_window`, `top_provider.context_length`, and
  `meta.n_ctx`/`meta.n_ctx_train`/`meta.context_length`.
- `GET /props` answers like llama-server's (`default_generation_settings.n_ctx`, `n_ctx_train`, `model_alias`,
  `total_slots`), for clients with a llama.cpp provider that read the context size there.
- `POST /apply-template` mirrors llama-server's route: it takes the same body as `/v1/chat/completions`
  (`messages`, `tools`, `chat_template_kwargs`) and answers `{"prompt": "<rendered prompt>"}`. It renders with the
  template selected for prompt rendering: the file given by `--chat-template` (upstream name) or `--chat-template-file`
  (fork alias) when either is set, otherwise the GGUF's `tokenizer.chat_template` — independently of `--jinja`
  (a loaded model with a template is required). The route always renders the Jinja template: with `--jinja` or either
  file name, a chat request renders from the same source, so a customer key sees the exact prompt that request will
  produce (and can compare with llama.cpp).
  Without those flags the chat request uses the built-in renderer, which this route does not show, so its prompt
  can differ. `add_generation_prompt` is true unless the body sets it to `false`.
  It only renders the prompt: it does **not** validate a template's tool-call format or select/change the reply
  parser, which is picked from the GGUF as described in [Tool-call reply formats](#tool-call-reply-formats-main-engine).
- `grammar` and `logit_bias` match the reply outside a `<think>` block; reasoning tokens are neither penalised nor
  constrained. With a grammar or a bias the GPU drafts (`--mtp`, `--spec-type`) are off for that request. When the
  grammar refuses the token the model picked, the whole vocabulary is checked against it (10 to 200 ms for a
  150K vocabulary, more for grammars that let free text through).
- The server adds each answered chat to `usage.json` next to the default models folder
  (`~/.local/share/rusting_strata/usage.json` on Linux). `rustingstrata stats` prints the totals over all runs, by
  model and by API key name (`open` without `--api-keys`): requests, prompt, cached and reply tokens, prefill and
  decode speed, and the first and last day. Delete the file to start again. `--usage-log` still writes one line per
  request.

### Replies

- The reasoning is `reasoning_content` on `/v1/chat/completions`, and a `thinking` block before the `text` block on
  `/v1/messages`. Streamed, its pieces are `thinking_delta`s, and it stops after an empty `signature_delta`.
- Tool calls come back as `tool_calls` with `finish_reason: "tool_calls"`. A streamed chat sends each call's name as
  soon as the model writes it. Models with `<function=..>` calls (Qwen3.5, Qwen3.6, Qwen3 Coder) also stream a string
  argument as it is written. Other formats and the Messages API send the arguments when the call is complete.
- Each reply carries `usage` and llama-server's `timings` block: `prompt_n`, `prompt_ms`, `prompt_per_second`,
  `predicted_n`, `predicted_ms`, `predicted_per_second`, `cache_n`, and `draft_n` and `draft_n_accepted` when the
  reply proposed speculative drafts (drafted and accepted tokens, under the names llama-server uses). llama-swap
  shows the speeds and the draft acceptance from it.
- A streamed reply sends its response head before the prompt runs. While the prompt runs, and while a tool call is
  held back, it sends the SSE comment `: keep-alive` every 15 s.

#### Tool-call reply formats (main engine)

The main engine picks its reply parser from markers in the model's own GGUF `tokenizer.chat_template`
(`Template::detect` in `src/chat.rs`) — not from `--jinja` or `--chat-template-file`. The conventions it actually
recognizes are:

| Selected parser | GGUF marker | Reply convention |
|---|---|---|
| `Xml` (default) or `Qwen4` | no other marker (e.g. an XML template using `<function=...>`); for Qwen4 all of `Reasoning effort is set to`, `<think>` and `content` | `<tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>` (`xml_call` in `src/chat.rs`) |
| `Json` | template contains `<tool_call>` but no `<function=` | JSON `{"name": ..., "arguments": {...}}` inside `<tool_call>`; `arguments` may also be a JSON string (`json_call` in `src/chat.rs`) |
| `Flint` | `<|observation|>` and `<|begin_of_text|>` | `<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value>...</tool_call>` (`flint_calls` in `src/chat.rs`) |
| `Ds` | `｜DSML｜` | a `<｜DSML｜ calls>` block of `invoke`/`parameter` items (`markup_calls` in `src/chat.rs`), served through the dedicated DeepSeek path in `src/deepseek/chat.rs` |

`Runner::Own` models have their own model-specific reply paths (`src/main.rs`), so these main-engine formats are
not universal. Only `Xml`/`Qwen4` emit partial call arguments while decoding (`partial_calls`); `Json` emits whole
calls, and `Ds`/`Flint` do not expose partial calls (`src/chat.rs`).

If neither the full parser nor the finished-call recovery (`parse_calls` / `finished_calls`) recognizes a call, the
reply is **not** an HTTP error: the markup goes out as ordinary assistant content with the normal `stop` or
`length` finish reason. In a stream, call arguments may already have been sent as `tool_calls` deltas; when the
call then fails to parse, the markup is also sent as text content, so a client can end up with both (`src/main.rs`).

**Checking a template for compatibility.** Render a request with `POST /apply-template` and inspect the prompt,
then send a tool-enabled `/v1/chat/completions` request and inspect the reply. A structured reply has
`finish_reason: "tool_calls"` and `message.tool_calls` (or `delta.tool_calls` in a stream); plain content with the
tool markup as text means the parser did not recognize the format, and the finish reason stays `stop`/`length`.
`tool_choice: "required"` is not enforced (`src/serve.rs`), so always inspect the result rather than relying on
it. **Render parity does not imply structured tool calls**: a byte-identical `/apply-template` prompt proves only
that the prompt matches the reference — the reply format is a separate contract.

### Parallel requests

The server answers one request at a time. `serve --parallel N` (GPU) decodes up to N together. Measured speeds are in
[HOSTING.md](HOSTING.md).

- `--spec-type` and `--mtp` still work with `--parallel > 1`; `--parallel` is lowered to the slots that fit in VRAM.
- A prompt prefills one chunk at a time before its reply decodes. Between chunks, and across the `sys`/`keep`/tail
  phases of a cached prompt and the text/image-span boundaries of an image prompt, the model thread yields to the
  ready decode and speculative work of the other already-held slots for roughly the time the previous prefill work
  unit took (an even share). The first forward of a prompt is never preempted, and the yield does not admit queued
  prompts or new chats: it services only slots that requests already hold. A batch of prompts admitted together
  yields between its batches the same way. The slice is cooperative and approximate, not a latency guarantee: one
  synchronous forward or speculative step can overrun it, and a held request without ready work can consume it in
  the scheduler's bounded waits. A single-slot request has no other held slot to service.
- For a model without experts each slot's KV cache starts at 512 tokens and doubles when needed, up to `--ctx`. A
  request whose cache cannot grow for lack of VRAM fails alone, or with `STRATA_KV_WINDOW=1` keeps a sliding window
  (see [K/V cache](#kv-cache)).
- From 4 requests decoding at once (16 for a model with experts), one batched forward runs them. Greedy output under
  load can then differ at near-ties from the same request run alone.
- An image request (`--mmproj`) takes a slot too. See [VISION.md](VISION.md).
- `STRATA_PIPE_DECODE=1` (off by default, experimental): on a `--device` split the cards decode for different requests at
  the same time, each request's step passing from card to card. Every request then runs the forward it would run alone,
  not the batched one.
  - It needs CUDA, a different card for each part of the split, `--parallel` above 1, and every expert in VRAM. It is not
    used with `--rpc`, dense streaming, a LoRA that stays on the host, a control vector, paged K/V, `STRATA_KV_HOST` or
    host-mapped experts. If the model cannot do it at load, a line says so and decode runs as without it.
  - It helps when two or more requests decode at once. While only one does, or an image request holds a slot, the steps
    run one after another.
  - If a card fails, the requests that were decoding get an error and their slots are cleared. If the cards cannot be
    brought back to a known state, the server ends with status 1.

### Models outside the main engine

Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 run on their own code path, with these limits. Per-model detail is
in [MODELS.md](MODELS.md).

- One request at a time. A streamed chat that waits gets its response head after 10 s in the queue, then
  `: keep-alive` every 15 s. A refusal after that head is one `data: {"error": ...}` line.
- Greedy. `logit_bias` and `grammar` work. Inkling 2 also samples (`temperature`, `top_k`, `top_p`, `min_p`, `seed`).
  A seed repeats its text only with `STRATA_FIXED_EXPERTS=1`.
- `/v1/chat/completions` only, no `/v1/messages`. Tool calls are sent at the end.
- The slot endpoints and `/v1/vram` answer 501. `calibrate` measures their prefill chunk only.

### Slot state files: save and restore

`serve --slot-save-path DIR` turns on explicit state files for the slots of a GPU model, with the routes of
llama.cpp's server. A file holds the whole state of one slot: prompt and generated tokens, KV rows, DeltaNet and MTP
state, the PLE/QSA rings, the owner, and the RoPE offset. After a restart the file restores that state and the next
prompt continues the conversation without prefilling it again. Save and restore are explicit admin actions; the
server never writes a slot on its own.

- `GET /slots` answers `{"slots": [...]}`, one entry per slot: `id`, `is_processing` (with `--parallel`, whether a
  request holds or is prefilling the slot; a single-slot server reports `false`), `n_ctx` (its KV capacity),
  `n_past` (tokens in its history) and `pinned` (a restored slot that unified KV must not reclaim). It needs a
  loaded model (`503` otherwise; a CPU model answers `400`) but no `--slot-save-path`.
- `POST /slots/{id}?action=save` with `{"filename": "qwen3.6-35b-2026-11-27-32k.slot"}` writes the slot and answers
  `id_slot`, `filename`, `n_saved` (tokens), `n_written` (bytes) and `timings.save_ms`.
- `POST /slots/{id}?action=restore` takes the same body, plus `&force=1` when unified KV has to reclaim another slot.
  It answers `id_slot`, `filename`, `n_restored` (tokens), `n_read` (bytes) and `timings.restore_ms`.
- `POST /slots/{id}?action=erase` clears the slot (KV, history, saved state) and answers
  `{"id_slot": 0, "n_erased": 1234}`. It takes no filename; the body is ignored, but the request still needs
  `Content-Type: application/json`.

The POST routes need `Content-Type: application/json` (others get `415`). Examples:

```sh
# save the 32k-token conversation in slot 0
curl -s -X POST -H 'Content-Type: application/json' \
    -d '{"filename":"qwen3.6-35b-2026-11-27-32k.slot"}' \
    'http://127.0.0.1:8080/slots/0?action=save'

# what the slots hold now
curl -s http://127.0.0.1:8080/slots

# after a restart, put it back into slot 1
curl -s -X POST -H 'Content-Type: application/json' \
    -d '{"filename":"qwen3.6-35b-2026-11-27-32k.slot"}' \
    'http://127.0.0.1:8080/slots/1?action=restore'
```

- `filename` is one component inside `--slot-save-path`: no `/` or `\`, not `.` or `..`, at most 255 bytes, no
  control characters or NUL. Subdirectories are not allowed. A suffix such as `.slot` is a convention, not a
  requirement. The final path is the directory joined with the name; a save writes a temp file there and renames it
  over the target.
- A restore checks the header and the fingerprint before changing the slot: model config and tensor table, KV layout
  and part split, and the YaRN/RoPE parameters, then the part count and that the token count fits `--ctx`. While
  reading it checks every buffer count and length and the footer payload length. A truncated, corrupt or foreign
  file answers `400`; a failure once the read has started resets the target slot rather than leaving a half-restored
  state.
- Saving a slot with no token history is a `400`; so is a filename that fails validation.
- Busy slot: save, restore and erase are deferred, not rejected. The request waits until the slot is idle (under
  `--parallel`, the control queue is retried after the next forward) and the model thread is blocked for the whole
  file copy. Other slots keep their state, but their forwards pause while the file streams. Erase of an idle slot
  clears it at once.
- With `--api-keys` the routes are admin-only: a customer key gets `403` (its allowed routes are the chat,
  model-list and tokenizer ones).
- Without `--slot-save-path`, the POST routes answer `501 Not Implemented` with this message; `GET /slots` still
  answers without a directory.

  ```
  This server does not support slots action. Start it with `--slot-save-path`
  ```

- `--kv-unified`: a restore grows the slot exactly to the restored token count (not by the proactive prefill step)
  and reclaims only inactive slots. If the growth needs a non-empty victim, this explicit restore answers `409`
  unless the request has `&force=1`; with force those idle victims are erased (best-effort RAM parking only, not the
  automatic archive rule). These manual preflight/eviction semantics are unchanged; automatic archive restore never
  uses `force=1` and follows the stricter exact L2-or-L3 preservation rule in
  [Conversation archive](#conversation-archive). A
  restored slot is pinned until a request uses it or `action=erase` clears it, so another slot's growth cannot take
  the restored KV. The next prompt from the same key that starts with the restored tokens reuses them
  (`cached_tokens > 0`) instead of prefilling from zero.
- Privacy: a file is plaintext. It holds the full token history (prompt, system prompt, tools and generated tokens)
  and the KV/recurrent state, not a compressed transcript. Its size is roughly the slot state (KV plus
  DeltaNet/MTP/PLE/QSA state plus 4 bytes per token of history); a 1M-token q8 slot is about 10.9 GB with the
  35B-A3B layout. Files are created `0600`. Keep the directory private and include it in your backup and retention
  policy, or exclude it deliberately.

### Conversation archive

`serve --slot-archive-dir DIR` turns slot state files into a cache the server manages itself. Before a slot
is reused for a prompt that does not extend its history, before `--kv-unified` reclaims it, and before an
automatic restore overwrites a free slot's conversation, the server preserves its state: outside unified or for
explicit checkpoints that is the archive in `DIR`; under `--kv-unified` the first-choice copy is the bounded
host-RAM L2 prompt cache (`--cache-ram`), with non-blocking asynchronous spill toward the archive when eligible. A
later request whose prompt starts with an archived history restores that state into an idle slot and prefills only
the new suffix. When `--kv-unified` automatic restore must overwrite a non-empty target or reclaim a non-empty idle
victim and no pinned exact-scope L2 copy is available, it may instead lease a **committed exact format-2 L3 archive
entry** for that slot's full stable saved boundary, with exact owner/conversation/fingerprint, full saved-token
equality (not a shorter prefix), zero RoPE offset and an unshifted/unwindowed state; the entry's `STRSTATE` header
and segment plan are validated before the lease is granted and the lease is held through the exact plan, shrink,
restore and reader join. Only committed entries qualify (never an uncommitted spill reservation), and normal request
admission and manual explicit restores remain L2-only/unchanged. The client keeps sending the full message list and sees the usual
`usage.prompt_tokens_details.cached_tokens`. No client change is required: without a conversation id everything
matches by tokens exactly as before.

A chat request may add a top-level string field `conversation_id` (`conversation` is accepted as an alias). Like a
llama.cpp session id, it scopes archive restore/save and RAM slot reuse (both the single-slot path and `--parallel`)
to that conversation: an entry, a slot's saved prefix or its live sequence is reused only by the conversation that
created it, even when two clients share a long system prompt. Without the field, reuse stays by token prefix within
the same API-key owner. Entries record the id and use it in their generated id; entries saved without one stay valid
and match only requests that also omit the field. Omitting `conversation_id` keeps the old behavior byte-for-byte.
Both v1 and v2 checkpoints persist the scope: a v2 `STRSTATE` file stores it alongside the token list, and the
manifest rebuild recovers it from that file, so a scoped request can still find its checkpoint after the manifest
is lost. `""` is a valid scope distinct from no id.

The match is exact on token ids, within the same model/KV/YaRN/split fingerprint and the same API-key owner. It is
not a text-similarity or message-hash cache. The archive is off by default and must be a different directory from
`--slot-save-path`; the server refuses to start when they resolve to the same one.

New checkpoints are **format-2 segmented entries**. The token list and the recurrent/DeltaNet/MTP/PLE/QSA state
live in a `STRSTATE` file; the attention K/V rows are split into 1024-token content-addressed segments under
`segments/<2 hex>/<id>.seg`, indexed by `segments.json`. A conversation that grows writes only its new segments,
and two conversations with the same system prompt/tools/chosen document share the prefix segments. Older
format-1 `STRATASLOT` entries remain listed and restorable.

- `--slot-archive-gb N`: logical budget for the state files, segment payloads and v1 slot files in GiB
  (1 GiB = 2^30 bytes), default 50. A segment shared with an older entry is not charged to the newer entry. A
  checkpoint that would exceed `budget - 1 GiB` first prunes unpinned ancestors beyond `--slot-archive-versions`,
  then evicts entries with a foreign fingerprint, then the least-recently-used unpinned entries. It never evicts a
  pinned entry; see `action=pin` below.
- `--slot-archive-min-tokens N`: do not archive a history shorter than this, default 256.
- `--slot-archive-min-delta N`: do not rewrite a lineage unless it grew by at least this many tokens since the
  longest archived prefix, default 16384. The filter applies to explicit checkpoints and to the automatic
  divergence/eviction triggers; the opt-in shutdown checkpoint bypasses it. No prefix and an exact duplicate also
  bypass it. See `docs/SLOT-ARCHIVE.md` §9.4.
- `--slot-archive-versions N`: keep up to N entries per lineage, default 1. Pruning is lazy: ancestors are removed
  only under budget pressure or when `POST /slots/archive/gc` runs, so a parent and a continuation coexist while
  there is room. A longer child cannot be rewound to its shorter parent, so raise N when earlier points matter for
  rollback.
- `--slot-archive-ttl DURATION`: delete unpinned entries unused for longer than this, for example `30d`, `12h`,
  `15m` or `45s`; a plain number is seconds, and `0` (default) turns the TTL off. The TTL is lazy:
  `POST /slots/archive/gc` applies it, and a checkpoint prefers expired entries when it needs room; there is no
  background timer, so an idle entry can outlive it until the next GC. Pinned entries never expire.
- `--slot-archive-per-key-gb N`: per-owner quota in GiB, default 0 (off). At a checkpoint the owner's least
  recently used unpinned entries are evicted first; the quota step never touches another owner's entries, and the
  global budget is enforced afterwards. Owner 0 (no `--api-keys`) is a single bucket. An entry larger than the
  quota is refused.
- `--slot-archive-pin-gb N`: cap on the bytes an admin may pin, in GiB. Absent, it is 10% of `--slot-archive-gb`
  (5 GiB at the default 50); `0` removes the cap. A pin that would exceed it answers `409`. The cap is a safety
  valve, not a target.
- `--slot-archive-gc-interval DURATION`: run the TTL/quota/LRU GC in the background at this interval, default
  `5m`; `0` disables the timer. `POST /slots/archive/gc` remains available.
- `--slot-archive-on-shutdown`: checkpoint the resident slots on a graceful stop, off by default;
  `--slot-archive-shutdown-timeout DURATION` (default `30s`) is an **admission** deadline, not a hard stop bound. It
  is checked between slots; a save already running is never interrupted and can finish after the deadline (the
  overrun is logged and reported in the summary, naming the slot and the elapsed time), while later slots are skipped
  and logged. The server never calls `process::exit` in this path: the accepted-request drain, the checkpoint and its
  summary run to completion. `systemd`'s `TimeoutStopSec` is the only hard stop (the installed units use 300 s) and
  covers the drain, the admission deadline and the largest in-flight save: size it
  `>= max_drain + deadline + largest_save_commit + expert_save (~3 s) + margin`. The drain has no fixed
  limit (every request accepted before SIGTERM is answered), so measure it from your traffic. `TimeoutStopSec=60s`
  assumes a short drain (~20 s), the default `30s` and a ~2 s save; for 10 GB states, a slow disk or a longer drain,
  size from the formula instead. If `TimeoutStopSec` is too small, systemd sends `SIGKILL` mid-save: the entry may not
  commit and the summary may never print.

`POST /slots/archive/gc` first drops unpinned entries older than `--slot-archive-ttl`, then rows whose file is
missing, then applies the same lineage pruning and LRU eviction when the archive is over the target. It has no
current-fingerprint argument, so foreign entries are ordinary LRU candidates there. TTL and lineage pruning are
lazy: GC applies them, and a checkpoint only prunes when it needs room. There is no timer, so an idle entry can
outlive its TTL until the next GC.

`GET /slots/archive` reports the directory, the budget, the bytes in use, the bytes held by pinned entries and one
row per entry. Optional `?limit=` (maximum rows), `?owner=` (API-key id) and `?fingerprint=` (hex) filter the
list; the response never contains token text or file paths.

```json
{
  "dir": "/var/lib/strata/archive",
  "budget_bytes": 53687091200,
  "used_bytes": 12345678901,
  "pinned_bytes": 0,
  "entries": [
    {"id": "a1b2c3d4e5f60718-0000000000000007-1058-9f3c2a1b4d5e6f70", "owner": 7,
     "n_tokens": 1058, "bytes": 77379688, "created_ms": 1795766400000,
     "last_used_ms": 1795766400000, "pinned": false, "reason": "divergence",
     "fingerprint": "a1b2c3d4e5f60718", "format": 2}
  ]
}
```

- `DELETE /slots/archive/{id}` deletes one entry and answers
  `{"id": "...", "deleted": true, "freed_bytes": 77379688}`. An entry leased by an in-flight restore answers
  `409`; retry after that restore completes.
- `POST /slots/archive/{id}?action=pin|unpin` with `{}` pins or unpins one entry and answers
  `{"id": "...", "pinned": true}`. A pin protects the entry from the TTL, the budget and lineage pruning, and it
  survives a restart. Pinning a missing id answers `404`; a pin that would exceed `--slot-archive-pin-gb` answers
  `409`. The route is admin-only, like the other archive routes.
- `POST /slots/archive/gc` runs the eviction policy on demand and answers
  `{"evicted": 3, "expired": 1, "freed_bytes": 123}`; `expired` counts the TTL removals included in `evicted`.
- `POST /slots/{id}?action=checkpoint` with `{}` saves the idle slot now, using the archive budget instead of a
  client filename, and answers `{"id_slot": 0, "id": "...", "n_saved": 1058, "n_written": 77379688,
  "timings": {"save_ms": 83.7}}`. It needs `--slot-archive-dir`, not `--slot-save-path`. Use it before building
  a compacted prompt or before a branch point.

```sh
curl -s http://127.0.0.1:8080/slots/archive
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
    'http://127.0.0.1:8080/slots/0?action=checkpoint'
curl -s -X DELETE 'http://127.0.0.1:8080/slots/archive/<id>'
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
    'http://127.0.0.1:8080/slots/archive/<id>?action=pin'
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
    'http://127.0.0.1:8080/slots/archive/<id>?action=unpin'
curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
    http://127.0.0.1:8080/slots/archive/gc
```

- **Conversation.** `conversation_id` scopes entries and slots like a session id: lookups, restores, checkpoints and
  RAM slot reuse (single slot and `--parallel`) only match the same id. Requests that omit it match only unscoped
  state and keep the old prefix-only behavior within the same owner; old entries without an id stay valid.
- **Owner.** An entry is matched only by a request with the same API-key owner, and a checkpoint records the
  conversation's owner, not the owner of the request that caused an eviction. Without `--api-keys` every request
  has owner 0, so the archive is shared by all clients. With keys, `GET /slots/archive`, `DELETE`,
  `POST /slots/archive/{id}?action=pin|unpin`, `POST /slots/archive/gc` and `POST /slots/{id}?action=checkpoint`
  are admin-only: a customer key gets `403`, like the explicit slot routes.
- **Unified KV.** Automatic restore uses an idle slot only (not held, prefilling, pinned, admitted in the batch,
  active in the model, queued, or carrying a conflicting pending KV/quota claim), never takes a protected slot,
  and never forces. Under `--kv-unified` it may reclaim an idle **non-empty** victim or overwrite a non-empty
  restore target only after preserving its exact-scope state before any shrink: preferably a confirmed, pinned
  host-RAM L2 `ParkedPool` handle (`--cache-ram`), or, when that is unavailable, a live lease on a committed exact
  format-2 L3 archive entry matching the slot's full stable, unshifted saved boundary (exact owner, optional
  `conversation_id`, fingerprint, complete token equality, zero RoPE offset, validated state header and segment
  plan). A handle-less/uncommitted asynchronous spill, a shorter prefix, a shifted/windowed state or a
  corrupt/incomplete entry cannot authorize a shrink. The L2 pins/leases and L3 leases for the target and every
  victim of both the prefix and whole-prompt plans are resolved before mutation; if the plan needs any
  protected/uncertain victim, the target state cannot be preserved, or neither exact backup exists, the server
  skips the archive hit, releases all temporary pins/leases and KV/quota claims, drops the archive lease and
  prefills normally; that is not a `409` (prefill may still fail with its own clean admission error if it cannot
  fit). A failed payload read during the async restore resets the target slot and follows the existing prefill
  fallback. Normal admission and manual `action=restore` (`force=1` semantics) are unchanged. A restored slot is
  pinned until the request is admitted or `action=erase` clears it, so a reclaim cannot take it between restore and
  admission.
- **Best effort.** A missing, corrupt, truncated, foreign or owner-mismatched entry is a cache miss, not a
  request error: the chat still runs and prefills from position 0. A read or write that fails at run time is
  logged and skipped (a lookup is a miss); a directory that cannot be opened at startup stops the server with
  the path in the error. The archive never changes the token stream or a greedy reply; it only changes how much
  is prefilled.
- **Compaction.** A compacted prompt is a summary plus recent messages, generally not a prefix of the old
  conversation, so it still needs a full prefill. The pre-compact entry is for rollback and audit; the compacted
  prompt is prefilled once and checkpointed as a new lineage, and that entry is the fast resume afterwards.
- **Storage and dedup.** A format-2 entry references its ordered segment chain; deleting the entry unrefs those
  segments, and a segment still referenced by another entry survives. `segments.json`, `segments/`, `manifest.log`
  and `segments.log` and the per-entry `<id>.meta.json` sidecars are managed by the server: do not edit them by hand. `touch` updates are batched and
  journaled, with adaptive compaction; `Archive::flush`/`compact` are the explicit forms. The budget counts a
  shared segment once; `bytes` for a new entry is its state file plus the segments it actually created.
- **Restart.** The manifest, `segments.json`, segment files and entries (including each `pinned` flag) survive a
  restart, and a continuation restores from disk without the old process. With `--slot-archive-on-shutdown` a
  graceful stop attempts to checkpoint the resident slots until the admission deadline (checked before each save,
  not inside one: an admitted save and the accepted-request drain before it can overrun); without it, only states
  checkpointed earlier survive, and `SIGKILL` cannot be covered. A lost `manifest.json` rebuilds v1 `.slot` entries and v2 entries from
  `STRSTATE` v2 + the segment chain; a legacy v1 `STRSTATE` (no refs) is left in place rather than guessed. A valid
  manifest plus `manifest.log` stays authoritative; for a file-only rebuild, each entry's `parent` and `pinned`
  come from its additive `<id>.meta.json` sidecar, which the server writes on commit/pin and heals from the
  manifest at open. An entry without one (an old archive, or a corrupt sidecar) is reported and recovers as
  unpinned with no parent, with times estimated from file mtime and `reason: recovered`; normal TTL/LRU/lineage GC
  may then evict it, and no lineage pruning is possible without a parent link. A recovered parent is kept only if
  its surviving payload has a matching owner, fingerprint and conversation and an exact strict token prefix;
  otherwise the link is logged and cleared. See `docs/SLOT-ARCHIVE.md` §7.3 for the full contract.
- **Privacy.** An entry is plaintext: a `STRSTATE` file plus `STRKVSEG` segment files (or a v1 `STRATASLOT` file),
  all created `0600` in a directory created `0700`. It holds the full token history (prompt, system prompt, tools
  and generated tokens) and the KV/recurrent state, not a compressed transcript. Segments are shared globally
  inside the archive directory while entries remain owner-scoped; another key cannot restore an entry it does not
  own. Treat the directory as a copy of the conversations, keep it off any HTTP-served path, and include it in (or
  deliberately exclude it from) backups and retention.

Without `--slot-archive-dir`, the archive routes answer `501` and the server behaves exactly as before.

## Prompt caching

When a request repeats the previous request's messages and adds new ones, only the new part is prefilled. The reply
reports it as `usage.prompt_tokens_details.cached_tokens`.

- Qwen3.6's template drops the think block of earlier replies, which forces a full prefill on each new user message.
  RustingStrata keeps those blocks by default. `--preserve-thinking false` follows the template.
- A request with another history, such as an agent's side request for a title, parks the conversation in host memory
  (`--cache-ram`). The next request that continues it takes it back.
- Under `--kv-unified` this bounded host-RAM pool is the first-level prefix cache for all slots. A diverging prompt
  parks its saved prefix instead of writing a 1–2 GB v2 archive checkpoint on the request path; a later same-owner
  request whose tokens continue that exact saved prefix restores it from RAM after an exact KV preflight. A parked
  entry keeps the owner and optional `conversation_id` that created it. A full or disabled pool is a cache miss,
  not a synchronous disk fallback: the prefix is simply re-prefilled. Unified reclaim of a non-empty idle slot
  saves and pins the exact-scope state in this pool before any shrink/overwrite (normal admission is L2-only); for
  automatic archive restore only, when that L2 copy is missing (including an oversized or disabled-pool state), the
  restore resolver may lease a committed exact format-2 L3 archive copy of the slot's full stable, unshifted saved
  boundary instead; if neither proof exists the slot is left untouched and admission fails cleanly or automatic
  restore falls back to prefill. `--cache-ram` bounds the copied payload bytes, with least-recently-parked
  eviction; token ids and scope metadata are not counted. Parked states are volatile and process-local unless
  `--prompt-cache` is set.
- `--prompt-cache PATH` keeps the last conversation and the newest 4 parked ones over a restart or model switch.
  Pass a file for a single model, or a directory (existing, or ending with `/`) to store one
  `<model>-<hash>.stratapc` file per model path so switching models keeps each model's cache. Each file is only read
  by the same model layout, `--ctx`, `--kv`, device split and drafts on or off; an incompatible or unreadable
  existing file is left untouched.
  Snapshot version 4 checks the GGUF headers and sizes, adapter weights and KV layout. Use a new path
  for older snapshots, or if you replace weights without changing the model headers or sizes.
  With `--cache-ram 0` it parks up to 2048 MB per model. The v2 `Scope` (owner + optional conversation id) and the
  history before a kept reply are preserved. Under `--kv-unified` the prefill/admission path only parks into RAM;
  the file is written only when the runner finishes (model unload or server stop, via `Runner::finish()`), never by
  serialising the pool during a prefill, and not by an explicit `action=checkpoint`. Without `--prompt-cache`, parked
  LRU entries are not durable across a restart — explicit checkpoints and `--slot-archive-on-shutdown` saves remain
  the durable options.
- `/metrics` (admin key only, like `/api/stats`) exports the parked prompt-cache pool while a model is loaded. All
  values are numeric and never contain prompt text, token ids, owner ids or conversation ids. Counters reset with
  the loaded model (a model load/unload starts a new counting period); the pool is global across slots, so there
  are no `/slots` fields for it. Counters: `strata_parked_cache_hits_total` (real prefill reuse of a parked prefix,
  not a scheduler or archive scoring probe), `strata_parked_cache_misses_total` (prefills that did not reuse a
  parked prefix), `strata_parked_cache_miss_reasons_total{reason="scope_mismatch|divergence_position|capacity|disabled"}`
  (the subset with a provable fixed reason; a cold or otherwise unprovable miss only increments the aggregate
  misses; `capacity` means a same-scope prefix candidate does not fit this slot/model's buffers),
  `strata_parked_cache_restores_total` (parked prefixes successfully installed into a slot) and
  `strata_parked_cache_evictions_total` (entries removed by the `--cache-ram` budget LRU, not restore consumption
  or prefix replacement). Gauges: `strata_parked_cache_capacity_bytes`, `strata_parked_cache_bytes` and
  `strata_parked_cache_entries`. With `STRATA_VERBOSE=1` a miss prints only one fixed reason or `aggregate`.
  Archive metrics (`strata_slot_archive_*`) remain separate and unchanged.
- With customer keys, each key reuses only its own cached conversations. See [HOSTING.md](HOSTING.md).
- A `conversation_id` on the request narrows slot reuse and archive hits further to that conversation; without it,
  reuse is by token prefix within the same API-key owner.

### Context checkpoints

A hybrid model (Qwen3.5, Qwen3.6, Qwen4, Qwen3-Next: DeltaNet and attention layers) keeps the text before a
position in its recurrent state, which cannot be rewound, only restored from where it was saved. A request that
rewrites or compacts its history so that only its first part remains therefore started over from the system prompt.
The engine saves the state at chunk boundaries, every `--checkpoint-min-step` tokens (4096) while a prompt is
prefilled, at most `--ctx-checkpoints` per slot (8), and such a request starts from the last checkpoint inside the
part it keeps. The answer is the same as without checkpoints. `--ctx-checkpoints 0` turns it off.

- A checkpoint is a copy of the recurrent state in host memory, without K/V rows (they stay in the slot's cache).
  It lives in `--cache-ram` with the parked conversations, which take precedence: when a parked conversation needs
  room, the oldest checkpoint goes first. A slot keeps at most `--ctx-checkpoints`; `--cache-ram 0` keeps none.
  `STRATA_VERBOSE=1` prints a `checkpoint:` line per checkpoint with its size and time.
- The checkpoints of a slot go with the K/V rows they name: when the slot is reset, when a parked conversation is
  taken back, and when a K/V window starts. Those past the position a request starts from go with it.
- Under `--parallel`, a request goes to the slot whose state it continues the furthest, a checkpoint included, so a
  rewritten or compacted request lands on its conversation's slot. Checkpoints are taken at chunk boundaries: a
  `--checkpoint-min-step` below `--chunk` gives one every chunk.
- Not with `--rpc`, a K/V window, image prompts, or a model split over two devices under `--parallel 1` (that
  pipelined prefill takes none). Not saved to disk (`--prompt-cache`, slot files) yet.

### Slot save and restore

`serve --slot-save-path DIR` turns on llama-server's slot endpoints. They need the admin key and the main engine on
the GPU. Without the flag they answer 501.

| Request | Result |
|---|---|
| `POST /slots/0?action=save` with `{"filename": "a.bin"}` | Writes slot 0's cached prompt to `DIR/a.bin`. Answers `n_saved`, `n_written`, `timings.save_ms`. |
| `?action=restore` with the same body | Reads it back. Answers `n_restored`, `n_read`, `timings.restore_ms`. |
| `?action=erase` | Drops it. Answers `n_erased`. |

The next request whose prompt starts with the restored tokens prefills only the rest, even after a restart. A file is
only read by the same model, `--kv` and device split. A file name is letters, digits, `-`, `_` and `.`, with no
folder. Under `--parallel` the slot ids are 0 to N-1, and a slot that is answering a request is refused.

### Lend VRAM

`POST /v1/vram` with `{"reserve_mib": N}` shrinks or grows the expert cache until N MiB of the card are free, counting
what every program holds. It needs the admin key and the main engine. `null` or `{}` goes back to the `--vram-margin`
the model loaded with.

- Experts that lose their slot run on the CPU, so answers go on, slower. When the cache grows again,
  the server drops reusable in-memory prefixes and checkpoints across all slots because CPU and GPU
  experts can round differently. Active replies continue. The next request recomputes its prefix.
- The answer has `status`, `reserve_mib`, `mapped`, `expert_slots`, `expert_slots_full`, `expert_cache_mib`,
  `expert_cache_full_mib`, `vram_free_mib` and a `devices` list, or 400 with the reason. Under `--kv-unified` each
  device entry also carries a `kv_quota` object (quota, live, reserved, protected, inflight, free, margin and known
  expert/scratch bytes); the expert cache is resized without touching the protected unallocated KV quota.
- `mapped: true` (`STRATA_MAP_EXPERTS`, see [HIP.md](HIP.md#integrated-gpus)) means the experts are read in place
  and there are no slots to resize: the call is a no-op and only reports the memory still free.
- The cache never goes below its floor, so check `vram_free_mib` against the reserve.
- An error after the old slots are freed leaves the cache unusable. Load the model again.
- With `--parallel` the request runs between two decode steps, otherwise after the reply being written. Models
  outside the main engine answer 501.
- The request follows PolyStrata's `POST /v1/vram`.

## Several GPUs

```bash
rustingstrata serve --model model.gguf --gpu --device 0,1 --split 30,70
```

`--device 0,1` splits the layers over the cards in proportion to their free VRAM, so more experts stay in VRAM. The
cards run one after the other: one request gets more memory, not twice the speed of one card.

- `--split 30,70` (or `STRATA_SPLIT`) sets the share of the layers per card by hand, in `--device` order. Use it when
  one card is slower or sits on a slow PCIe link. The load prints each card's layers and its host-to-VRAM copy rate.
- An index is the same card on both backends. NVIDIA cards come first, as CUDA counts them: by default the fastest
  first, which is not the order of `nvidia-smi`. Then the other Vulkan devices, dedicated before integrated. The load
  prints the card of every index (`cuda device 1: ...` or `vulkan device 1: ...`).
- The MTP head runs on the last device. EAGLE3 heads decode without drafts on a split.
- `--backend hip` runs one device and refuses `--device 0,1`.
- `--rpc HOST:PORT` runs the first layers on a GPU in another machine. See [RPC.md](RPC.md).
- `calibrate` ignores `--split` with a note. Each device order has its own file (`strata-<model>-dev0-1.json`,
  `-dev1-0.json`), so calibrate `--device 1,0` too to compare orders.
- AMD cards clock down while the other card works. The fix is in [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md#amd-gpus).

### Inkling 2 on several GPUs

`--device 0,1` is opt-in for Inkling 2: the default is one card, even on a machine with two. With two cards the 24
expert layers are placed as whole slabs, and the load line says how many and where. The attention and the tail stay on
GPU 0. The kernel switches are in the [variable list](dev/ENV-VARS.md).

## Page cache

Experts that do not fit in VRAM are read from the GGUF through the page cache.

| Case | What to do |
|---|---|
| ZFS with `primarycache=metadata` | Every run reads the experts from disk again. Use a file system that caches data, or a tmpfs copy. |
| btrfs with `compress` (the CachyOS default) | A model larger than RAM had about double the CPU expert time per token against XFS. The load prints a note. Copy the model into a folder marked `chattr +m` or `chattr +C` first, or onto another file system. |
| Network file system (SMB, NFS, a FUSE mount) | The file is not read ahead. `STRATA_PRELOAD=1` reads it ahead all the same. |
| Docker inside an LXC container | The memory limit is not visible. Give the Docker container its own `--memory`, or set `STRATA_PRELOAD=0` and, on ZFS, `STRATA_DIRECT_ROWS=1`. |

- Model files that fit in RAM with 4 GiB to spare are read into the page cache in the background from the start. On
  Linux the RAM is the cgroup's memory limit when that is lower: a container, or a systemd unit with `MemoryMax`.
- A file that holds only the Qwen3.8 Flash-Next n-gram table (27 GB) does not count toward the size. On ZFS, when the
  model does not fit in RAM, the rows of that table are read with `O_DIRECT`.
- `--ple-rows` sets where the rows of an n-gram table come from (Qwen4's last shard, Qwen3.8 Flash-Next's table).
  `auto` is the rule above. `ram` reads the table into the page cache in the background at load, when the model and the
  table fit with 4 GiB to spare. Otherwise rows load on demand. On Windows, `serve` starts warming the mapped
  table after GPU upload and warm-up. It checks available RAM every 16 MiB and stops if the remaining table
  would leave less than 4 GiB available. The table stays file-backed even with `--arena`. On Windows, both
  `auto` and `disk` use the file cache on demand. On Linux, `disk` uses `O_DIRECT` to bypass the page cache.
  `disk` costs a few percent against `ram` where the table fits; the measurement is in
  [results/qwen4-long-context-results.md](results/qwen4-long-context-results.md).
  To cache recently read rows, set `STRATA_PLE_CACHE_MB` to a budget in MiB per direct-read table, for example
  `STRATA_PLE_CACHE_MB=32`. The cache includes its metadata in the budget. Zero disables it.
  The models tab and `/api/load` (`ple_rows`) set it for the next load, a `--router` section for its model.
- A model that does not fit is not read ahead, so `serve` runs one untimed 512-token prefill at load for every model
  with routed experts. The log says `warm-up: ... s`.
- Leave `STRATA_HUGEPAGE=1` off for a model larger than RAM: it made decode slower there.

## Environment variables

For experiments and diagnostics, see the [developer reference](dev/ENV-VARS.md).

| Variable | What it does |
|---|---|
| `STRATA_VERBOSE=1` | Prints the developer lines: what the driver offers, memory details, worker counters. Add them to a bug report. |
| `STRATA_WARMUP=0` | Skips the warm-up prefill of `serve`. |
| `STRATA_PRELOAD` | `1` forces the background read of the model files, `0` turns it off. |
| `STRATA_KV_HOST=all`, `STRATA_KV_HOST=N` | The KV cache in host RAM: every attention layer, or those from block N on. The `--kv-host` flag overrides it. See [KV cache in host RAM](#kv-cache-in-host-ram). |
| `STRATA_PIPE_DECODE=1` | `--parallel` on a CUDA `--device` split: the cards decode for different requests at the same time. See [Parallel requests](#parallel-requests). |
| `STRATA_VISION_CPU=1` | Keeps the image encoder on the CPU with `--gpu`. See [VISION.md](VISION.md). |
| `STRATA_IMAGE_MIN_TOKENS=N`, `STRATA_IMAGE_MAX_TOKENS=N` | Image token budget. A smaller image is scaled up to at least N tokens, a bigger one down to at most N. See [VISION.md](VISION.md). |
| `STRATA_HUGEPAGE=1` | Asks for huge pages on the model map. |
