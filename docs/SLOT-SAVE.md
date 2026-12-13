# Slot save/restore

Explicit, per-slot persistence of the full inference state to disk, with a llama.cpp-compatible HTTP
surface. A slot file can be written while the server is idle, moved, and restored into any compatible slot
of a fresh process, so a long conversation does not have to be prefilled again.

This document is the implementation contract for the `feat/slot-save` branch (issue #8). It covers the
state that is saved, the `STRATASLOT` v1 file format, the save/restore algorithm, the HTTP API, the
scheduler behaviour, unified-KV safety, security, limits, and the test matrix.

**Status: implemented.** The branch carries the format module (`src/slot_file.rs`), the per-slot token
history, GPU streaming save/restore/erase (`src/gpu_model/slot.rs`), unified prefix reuse, the HTTP
control plane and `--slot-save-path` in `src/main.rs`, the unit/GPU tests and the E2E script
`tools/test_slot_save.sh`. The sections below describe the code as implemented on the branch, not a plan;
where an earlier design assumed a different shape, the text follows the code.

The automatic, budgeted layer above these explicit files is designed in
[SLOT-ARCHIVE.md](SLOT-ARCHIVE.md).

## 1. Goals and non-goals

### Goals

- Save a slot's **complete** state: prompt and generated tokens, KV rows, DeltaNet conv/scan state, MTP
  draft state, PLE/QSA rings, owner, and RoPE offset.
- Restore it into a slot in the same process or in a fresh process, and continue with the same greedy
  output as an uninterrupted run.
- Stream to and from disk in bounded chunks: a 1M-token q8 slot is about 10.9 GB and must not be held in
  host RAM.
- Match llama.cpp's slot HTTP API (`--slot-save-path`, `GET /slots`,
  `POST /slots/{id}?action=save|restore|erase`) and its response fields.
- Work with `--parallel N` and with `--kv-unified`, including safe growth and reuse of a restored slot.
- Reject incompatible files (model, KV type, YaRN, split) before changing a slot.

### Non-goals

- Binary compatibility with llama.cpp `.slot` files. The KV layout, quantization, and model identity
  differ. Only the HTTP API is compatible.
- Automatic/background snapshots. Save and restore are explicit admin actions.
- Encryption at rest. Slot files contain plaintext KV, i.e. prompt and reply content.
- Saving a slot mid-generation. A save/restore/erase for a busy slot is deferred until the slot is idle,
  as llama.cpp does.
- Image prompts, DFlash, and external draft models in the first version. They are rejected or documented
  as unsupported; text MTP, PLE, QSA, and DeltaNet are covered.

## 2. State model

A slot is the `GpuModel` view behind one `--parallel` id. The persistent state is split in two groups.

### Recurrent/auxiliary buffers (`GpuModel::slot()`)

- per recurrent layer: conv state and DeltaNet scan state (`Mixer::Delta { conv, s }`);
- the MTP draft head's hidden row (`saved_x`; `cur_g` for EAGLE3);
- the PLE ring and the last two PLE token ids (`saved_ple_prev`);
- the QSA ring (`qsa.saved`).

These are the slot's live recurrent state. `save_state()` copies it into the per-slot `saved` buffers, which back
`restore_state()` and the prompt-cache snapshot; a slot file or an archive checkpoint reads the live buffers into a
temporary host capture instead, so the saved snapshot survives the save (see section 4).

### Attention KV (`GpuModel::kv_bufs()`)

Per attention layer: K and V rows for the current slot, plus the QSA pool and any DFlash layer KV. The
buffer length divided by its row count is the bytes per token; rows are positions from 0 to `pos`.

### Token history

The full history lives in `GpuModel::history` for the current slot and in `Seq::history` for the other
slots; `use_slot` swaps the two. It is one token per KV row in use, prompt and generated tokens
included. `GpuModel::ids` remains the backend's small token-id buffer and is not the history.

Update rules:

| path | update |
|---|---|
| `prefill_cached`/`prefill_chunk` | appends the processed chunk tokens, then sets the history to the reused prefix plus that chunk; at the end `history.len() == pos` |
| `prefill_slots_run` | sets each job slot's history to its full prompt |
| `step`, `step_embed`, `step_rows` | appends the fed token after a successful forward |
| `verify_run` | appends all fed tokens; `rollback` truncates to `start + keep` |
| `prefill_image` | appends `p.ids[i]`; keeps `rope_offset` |
| `unpark`, `unstash`, `restore_slot_file` | sets the history from the saved/stashed token list |
| `reset`, `drop_slot_cache` | clears the history |
| `save_slot_file` | requires `history.len() == pos`; otherwise refuses with a clear error |

`slot_saved(s)` still returns `saved_ids` for prompt-cache admission. `slot_tokens(s)` returns the full
history and backs `GET /slots` and `n_saved`/`n_restored`/`n_erased`.

### What is not stored

- The n-gram/lookup drafter cache. It is rebuilt from the restored token list on demand; it does not change
  greedy output.
- The shortlist/adaptation counters. They are performance hints and reset to their defaults.
- Expert placement. It is stored in the existing expert profile, not in the slot file; a restored slot may
  swap experts on its first tokens.
- Sampling state (temperature, RNG). Sampling is per request, not per slot.

## 3. `STRATASLOT` v1 file format

All integers are little-endian. The format is designed for streaming: every buffer is framed by its length,
so a writer never needs the whole state in RAM.

### Header

| offset | size | field |
|---:|---:|---|
| 0 | 8 | magic `STRATASL` |
| 8 | 4 | version `1` |
| 12 | 4 | flags |
| 16 | 8 | fingerprint |
| 24 | 8 | `n_tokens` |
| 32 | 4 | `rope_offset` (i32) |
| 36 | 4 | reserved (0) |
| 40 | 8 | `owner` (API key id) |
| 48 | 4 | `n_parts` |
| 52 | 4 | reserved (0) |
| 56 | `4 * n_tokens` | token ids |

Flags:

- bit 0: image/M-RoPE slot (`rope_offset != 0`);
- bit 1: saved with `--kv-unified` (informational);
- bit 2: MTP/PLE/QSA buffers present (informational; the counts are authoritative);
- bits 3..31: reserved, must be 0 in v1.

### Parts

For each part, in model order (the root `GpuModel`, then `next`):

```
i64 ple_prev[2]          // the PLE n-gram state before the saved position
u32 n_slot
for each slot buffer:
    u64 len
    u8  len bytes
u32 n_kv
for each KV buffer:
    u64 row_bytes
    u8  row_bytes * n_tokens bytes
```

`n_slot` must equal the current `GpuModel::slot().len()`. Each length must equal the current buffer length.
For KV, `row_bytes` must equal the current buffer length divided by its row count, and `n_tokens` must not
exceed the row count. Any mismatch is a format/config error and is rejected before writing a slot.

### Footer

| size | field |
|---:|---|
| 8 | magic `STRATEND` |
| 8 | payload length: bytes from offset 0 to the footer |

A restore checks that the stored payload length matches the byte offset at which the footer starts; that
catches a truncated payload. The seekable preflight also requires end-of-file immediately after the footer,
so trailing garbage is rejected. A checksum is not required by v1; the framing and the exact buffer lengths
are enough to detect the common failure modes. A future version can add a checksum without breaking v1
readers.

### Fingerprint

A 64-bit hash of everything that makes two states incompatible:

- model config: arch, layers, embedding, vocab, heads, head dim, RoPE fields, expert fields, SSM fields,
  PLE/QSA/hyper-connection fields, DFlash presence;
- the full GGUF tensor table: name, dims, type, offset, shard (sorted; `BTreeMap` order);
- the effective KV layout per part: number of parts, per-part layer range, `kv_words`/`kv_words_v`, and
  each KV buffer's bytes per token;
- the auxiliary buffer layout: `slot()` lengths per part;
- YaRN/linear parameters from `RopeParams` (`base`, `freq_scale`, `ext_factor`, `corr`, `n_rot`);
- the M-RoPE sections, when present.

The current `prompt_cache_fingerprint` hashes only part of this and includes the current KV capacity, which
changes under `--kv-unified`. Slot files must use the new stable fingerprint. A file with a different
fingerprint is rejected with `400` and the slot is not touched.

### Upstream `STRATAPC` files are a different format

Upstream RustingStrata's explicit `/slots/...?action=save` writes a `STRATAPC` prompt-cache file, not a
`STRATASLOT` v1 file. The two formats share only the idea of storing KV state: `STRATAPC` starts with the
magic `STRATAPC`, then a `u32` version, a `u64` fingerprint and a list of token entries. It does not carry
the fork's slot header fields (owner, flags, `rope_offset`, `n_parts`, token-history framing) or the
`STRATEND` footer. An upstream explicit file therefore cannot be restored through this fork's explicit
`/slots` route, and this fork's explicit file cannot be restored by upstream's route.

This fork also writes and reads `STRATAPC` for its own **automatic** prompt-cache warm start
(`write_states` / `read_states` in `src/gpu_model.rs`). That is a separate internal path: the runtime
manages those files itself; they are never produced or consumed by the explicit `/slots` save/restore
API. The explicit route accepts only `STRATASLOT` v1.

Restoring an upstream `STRATAPC` file with `POST /slots/{id}?action=restore` stops at the first header
check and returns `400 Bad Request` with an `invalid_request_error` message of the form
`bad slot magic <hex bytes>, expected <hex bytes>`:

```
bad slot magic [53, 54, 52, 41, 54, 41, 50, 43], expected [53, 54, 52, 41, 54, 41, 53, 4c]
```

The first sequence is `STRATAPC`, the second is `STRATASL`; the diagnostic prints raw magic bytes rather
than format names. The same error applies to any other file whose first eight bytes are not `STRATASL`,
including this fork's own automatic prompt-cache files.

There is no importer and no conversion: renaming the file or rewriting its magic does not turn its
payload into a valid `STRATASLOT` stream. To rebuild the state, replay the conversation (the messages
that produced the prompt) through this fork with a matching model/GGUF, KV type and relevant flags, then
call `POST /slots/{id}?action=save` to write a fresh `STRATASLOT` v1 file from the live slot. The prompt
has to be prefilled again, and the new file holds the replayed token history (prompt plus any generated
tokens) rather than the upstream file's state. See section 5 for the restore contract.

## 4. Save algorithm

```
save_slot_file(path):
    require pos == history.len()
    require the slot is not held/prefilling (enforced by the scheduler)
    capture the live recurrent state into host memory
                                       # does not touch `saved`/`saved_pos`/`saved_ids`/`saved_scope`
    write header (fingerprint, n_tokens=history.len(), rope_offset, owner, n_parts)
    write history
    for each part:
        write slot buffer count and each captured buffer whole
                                       # the capture copied it, yielding after each buffer
        write KV buffer count, row_bytes and rows 0..n_tokens in 64 MB chunks
                                        # the writer yields after each part too
    write footer
    flush, fsync, rename temp -> path
```

- The temp file is created in the destination directory with `create_new` and a suffix made of the PID and
  a nanosecond timestamp; the target is replaced atomically by `rename`.
- On Unix the file mode is `0600`.
- A failed write removes the temp file and leaves the previous target intact.
- The model thread is blocked for the duration. A 1M q8 slot is ~10.9 GB: roughly 1 s of PCIe transfer
  and 10-20 s of disk at 0.5-1 GB/s. There is no progress log; the admin request returns when the stream
  and the rename are done.

The save writes the **live** state and leaves the prompt-cache snapshot alone. `saved_ids` therefore still
describes the state in `saved` (the prompt boundary of the last `prefill_cached`), not the full history of the
saved file: a later request that continues the conversation reuses the live sequence, and a prompt that only
rewrites the tail after a checkpoint still reuses the saved prefix. Moving the marker to the full history
would make `restore_state()` install the wrong recurrent state (issue #73).

A **file restore** differs from an in-memory checkpoint: the file carries only the live state, so the install
sets the restored slot's marker to the saved history (prompt + generated tokens). A later request that
continues that history reuses it; a request that repeats only the original prompt is shorter than the marker,
and a recurrent state cannot rewind to it, so it starts over. This is the intended `/slots` contract: the
explicit file is for continuing a conversation, not for using its prompt as a cache.

## 5. Restore algorithm

File restores are two-phase. The **preflight** reads only the framing (header, token list, every per-part
length, footer) and seeks over payload bytes; it validates the complete file, the fingerprint, the
dimensions, the footer payload length and that the file ends exactly after the footer. The only token-size
bound is `n_tokens <= --ctx`: the target's *current* per-slot KV capacity is deliberately not used, because
a valid restore may grow the target afterwards. The target slot is selected before the layout walk. Capacity
growth, eviction, the saved-buffer allocation (`ensure_saved_buffers`) and every in-place copy happen only after
the preflight succeeds.

```
restore_slot_file(path, allow_evict):
    open path
    select the target slot
    preflight: header, tokens, fingerprint, dimensions, every frame length, footer, exact EOF
    require n_tokens <= ctx
    seek to 0
    require the target slot is idle
    if unified and n_tokens > kv_cap[slot]:
        compute the victims kv_grow_unified would reclaim
        if any victim is non-empty and !allow_evict: error 409
    pin the target slot (scheduler)
    kv_need(slot, n_tokens)
    ensure_saved_buffers()             # allocate `saved` if needed; the file overwrites it
    for each part:
        read slot buffers into `saved`
        read KV rows into the slot's KV buffers
    saved_pos = n_tokens
    saved_ids = tokens
    history = tokens
    saved_owner = owner
    rope_offset = header.rope_offset
    restore_state()                    # recurrent buffers -> current, pos = n_tokens
    footer check
```

- A file rejected by the preflight — truncated payload, bad header/footer, wrong fingerprint or dimensions,
  or trailing bytes after the footer — leaves the target slot, the unified capacities and every other slot
  exactly as they were: nothing was grown, reclaimed or copied. `force=1` never evicts a victim for such a
  file.
- A read/GPU error **after** the preflight succeeds is a residual I/O failure (for example the file changed
  between the two passes). It clears only the target slot (`reset`/`drop_slot_cache`) and returns `400`; a
  partially restored slot is never left usable.
- `restore_slot_from` accepts a generic, non-seekable reader. It stages the stream to a temporary file and
  runs the same preflight on the staged copy before touching model state, so a partial or failing stream
  cannot publish a restore or destroy resident state. This needs a writable temporary directory and O(1)
  host memory (the bytes go to disk, not RAM). The async file restore preflights the path before starting
  its reader thread.
- Non-unified KV grows normally up to `--ctx`; a too-large file is rejected by `n_tokens > ctx`.
- Unified KV: see section 7.

## 6. HTTP API

The routes and fields mirror llama.cpp's server. They are admin-only, like `/api/load`.

### `GET /slots`

Returns a JSON object with a `slots` array:

```json
{
  "slots": [
    {"id": 0, "is_processing": false, "n_ctx": 262144, "n_past": 1234, "pinned": false},
    {"id": 1, "is_processing": true,  "n_ctx": 262144, "n_past": 42,   "pinned": false}
  ]
}
```

`n_past` is `history.len()`; `n_ctx` is the slot's current KV capacity (under `--kv-unified` it grows as
the slot is used); `pinned` is true for a slot whose restored state must not be reclaimed. On a server
without `--parallel` there is one slot and `is_processing` is always `false`.

### `POST /slots/{id}?action=save`

Body: `{"filename": "slot1.bin"}`

```json
{
  "id_slot": 1,
  "filename": "slot1.bin",
  "n_saved": 84,
  "n_written": 12345678,
  "timings": {"save_ms": 123.4}
}
```

### `POST /slots/{id}?action=restore`

Body: `{"filename": "slot1.bin"}`

```json
{
  "id_slot": 0,
  "filename": "slot1.bin",
  "n_restored": 84,
  "n_read": 12345678,
  "timings": {"restore_ms": 123.4}
}
```

### `POST /slots/{id}?action=erase`

```json
{"id_slot": 1, "n_erased": 84}
```

### Errors

- no `--slot-save-path`: `501` with
  `This server does not support slots action. Start it with \`--slot-save-path\``;
- no model loaded: `503 "no model loaded"`;
- invalid slot id: `400 "Invalid slot ID"`;
- invalid filename: `400 "Invalid filename: ..."`;
- save of an empty slot: `400 "slot N has no token history to save"`;
- wrong magic, including an upstream `STRATAPC` file: `400` with
  `bad slot magic <hex bytes>, expected <hex bytes>` (see section 3); there is no explicit importer, so
  rebuild the state by replaying the conversation and saving a fresh `STRATASLOT` file;
- wrong fingerprint / truncated file / bad footer / trailing bytes / wrong part or buffer length: `400` with
  a specific message, leaving the target slot and every other slot unchanged (the preflight runs first);
- unified restore that would evict a non-empty slot: `409` with a message containing `evict`, unless
  `?force=1`; the route keys the status on the typed eviction error, never on the message text;
- other I/O and read/write errors: `400` with the OS error, and any slot-file failure is `400` even when the
  file path (or the `--slot-save-path` directory) contains `evict`.
- A busy slot is **deferred**, not rejected: the request waits until the slot is idle, as llama.cpp does.

`n_written` and `n_read` are total file bytes; `n_saved`, `n_restored` and `n_erased` are token counts.

### `--slot-save-path`

- New `serve` option: a directory that must exist and be a directory at startup.
- `filename` is a single path component, at most 255 bytes, valid UTF-8, no control characters, no `/`,
  `\`, `.` or `..`, no NUL. Subdirectories are not allowed in v1.
- The final path is `slot_save_path.join(filename)`. The temp file lives in the same directory.

## 7. Unified KV

`--kv-unified` makes `--ctx` a shared token budget. Slots start at `ctx / parallel` and grow by reclaiming
inactive slots down to one token. Growth rounds up to the next 1K chunk, clamped to `ctx` and to
`ctx - (parallel - 1)`, and the same plan yields the archive checkpoint victims and the restore preflight, so a
planned victim is always the one that is reclaimed. A request that still cannot fit after every idle slot is at
its one-token floor fails before any victim is dropped or resized. The existing `drop_slot_cache` clears a
victim's `pos`, `saved`, `saved_ids`, `sys`, and owners, so a reclaimed slot cannot silently reuse another slot's
rows.

### Save

Straightforward: the current slot's rows 0..`pos` are streamed. The file records the mode in flags bit 1,
but the format is identical; a file can be restored into a non-unified server if `n_tokens <= ctx` and the
fingerprint matches.

### Restore and growth

1. The scheduler pins the target slot before growing it. `Sched::active()` includes pinned slots, so
   `kv_grow_unified` will not choose the target as a victim.
2. If `n_tokens` fits in the current capacity, no growth and no victims.
3. Otherwise `kv_need` grows exactly as for a prompt. Compute the victims it would reclaim (inactive,
   non-pinned slots sorted by capacity, largest first). If any victim has `pos > 1` or a non-empty
   `history`/`saved_ids`, refuse with `409` unless the request has `force=1`. With `force=1` the victims
   are erased as part of the growth, but only after the file preflight has accepted the snapshot; a
   rejected file never reclaims another slot.
4. After a successful restore the slot stays pinned until it is used by a request or erased. Pinning
   prevents a later prompt in another slot from reclaiming the restored state while it is idle.
5. If a pinned slot is somehow reclaimed (should not happen), `drop_slot_cache` clears its state and the
   scheduler clears the pin; the next request prefills from zero.

### Reuse after restore

`prefill_cached_with` calls `cache_begin_unified` when the server runs with `--kv-unified`:

```
hit = saved_ids.len()
parked = longest Parked state with the same Scope whose ids are an exact token prefix
if parked > live and parked > (extends ? hit : 0):
       unpark_unified(parked)  # exact kv_plan_exact preflight, snapshot victims, then copy rows in
       reused = parked.len()
elif hit > 0 && hit <= keep && saved_owner == owner
   && tokens[..keep].starts_with(&saved_ids)
   && the slot still has its KV rows:
       restore_state()        # recurrent state, pos = hit
       reused = hit
elif live continues the prompt:
       park the outgoing saved state if the prompt does not extend it
       reused = live
else
       park the outgoing saved state in the bounded RAM pool
       reset()
       reused = 0
```

The bounded host-RAM pool is the L1 prefix cache for all slots (`--cache-ram`, LRU). It replaces the old "no parking in
unified mode" rule: a diverging prompt or a reclaimed victim parks its saved prefix (a GPU→host copy) rather than
dropping it or blocking on a multi-GB archive write. The scheduler retains planned victims before `kv_grow_unified`
shrinks them; `drop_slot_cache` then invalidates the old live slot. `unpark_unified` uses the exact growth plan,
snapshots its own victims before reclaiming them, and removes the parked candidate only after the copy is accepted.
A busy live slot is never a snapshot source: only an already-owned parked copy is installed. `conversation_id`
remains an optional namespace; same-owner unscoped requests still share by token prefix.

After prefilling the reusable prefix, `prefill_cached_with` saves the state as in the non-unified path
(`save_state`, `saved_ids = tokens[..keep]`, `saved_owner = owner`), so subsequent requests can reuse it.
The slot's KV rows 0..hit are valid because:

- growth with `keep=true` preserves the old rows;
- a victim's `drop_slot_cache` clears `saved_ids`, `history` and the pin, so it cannot be reused;
- `reset` clears the state.

This also enables ordinary prompt reuse under `--kv-unified`, which the first unified version deliberately
disabled. The tests cover both the restored-state path and the normal continuation path.

## 8. Scheduler and control plane

### `--parallel N`

The model thread owns the slots. The request threads send:

```
Job::Slot { action: SlotAction::Save { slot, path, owner } | Restore { slot, path, force } | Erase { slot }, back }
Job::Slots { back }
```

`Sched::take` queues them as `Control::Action(action, back)` or `Control::Info(back)` in a
`VecDeque<Control>`; `Sched` also keeps `pinned: Vec<bool>`.

- `Sched::active()` = held || prefill || pinned.
- A save/restore/erase for a slot with `held[slot] || prefill[slot]` is moved to the back of the queue
  and retried after the next forward; the HTTP thread waits.
- Info is answered immediately.
- Save/restore/erase run between forwards, with the model thread blocked.
- The target slot is validated (`0..n`). A restore selects it before the preflight and validates the file
  against the model layout and `--ctx`, not against the target's current KV capacity, so a valid snapshot
  that needs growth is still accepted. Growth and pinning happen after the preflight. A restore sets
  `pinned[slot] = true` before growing the slot and clears it if the restore fails; `erase` clears it. On
  admission of a chat to that slot the scheduler clears the pin, since the request now owns the state.
- `GET /slots` is answered on the model thread so `is_processing`, `pinned`, `n_ctx` and `n_past` are
  consistent with the slots.

### `--parallel 1` / no slots

`handle` owns `Runner::Gpu(g)` directly. The request is serialized with chats by the server's model lock;
save/restore/erase call the `GpuModel` methods directly. `GET /slots` reports the single slot 0 with
`is_processing: false` and `pinned: false`.

## 9. Security and privacy

- Slot endpoints are admin-only. Customer keys keep the existing `/v1/...` restrictions.
- Filename validation prevents path traversal, absolute paths, subdirectories, and symlink tricks; the
  temp file is created with `create_new` in the destination directory and renamed over the target.
- Files are created `0600` on Unix. They contain plaintext KV: prompt, system prompt, tools, and replies.
  Treat the directory as sensitive; do not expose it over HTTP.
- Stored `owner` is the API key id. A restored state is reused only by the same owner; another key's prompt
  will not match `saved_owner` and will reset. The admin can still copy files between slots deliberately.
- A preflight-rejected restore changes nothing. A read/GPU error after the preflight clears the target slot
  rather than leaving a half-written state; other slots are not touched.

## 10. Tests

### Unit / format (`src/slot_file.rs`, 15 tests)

- header/tokens/footer round-trip, including an empty token list;
- a literal `STRATASL` v1 header is accepted; a synthetic upstream `STRATAPC` header is rejected with the
  existing bad-magic diagnostic (both formats stay compatible with their own readers);
- wrong magic, version, flag, footer magic;
- footer payload-length mismatch and truncated footer;
- truncated token list and `n_tokens` over the rows before allocating;
- `n_tokens` mismatch between header and token list;
- filename matrix: empty, `.`, `..`, `../x`, `/abs`, `a/b`, control characters, >255 bytes, and accepted
  plain names.

### Preflight (`src/gpu_model/slot.rs`, CPU-only)

- a well-formed synthetic stream is accepted;
- truncated payload, bad footer magic, wrong stored footer length and trailing bytes are rejected;
- a wrong recurrent length, KV row size or buffer count is rejected before any copy.

### GPU round-trip

- `slot_save_restore_round_trip`: prefill + generate, save, erase, restore, continue; the continuation's
  next-token logits match an uninterrupted run (`|dlogit| 0.000e0`).
- `slot_history_tracks_prefill_step_verify_and_rollback`: the history covers prefill, `step`, `verify`
  and `rollback`, and stays equal to `pos`.
- `unified_cache_reuses_the_saved_prefix`: under `--kv-unified` a continuation reuses the saved prefix.
- `slot_restore_rejects_bad_file_without_touching_slots`: a truncated payload, a bad footer, trailing bytes
  and a non-seekable stream that fails mid-copy leave the target and other resident slots unchanged.
- `slot_restore_force_does_not_evict_for_a_rejected_file`: `force=1` plus a truncated file does not reclaim
  a non-empty unified victim.
- `slot_restore_grows_a_valid_unified_file`: a valid file larger than the target's base share is restored
  after `--kv-unified` growth; without `force` it refuses rather than evicting, with `force=1` it grows,
  restores all rows/tokens and evicts the non-empty victim.
- `checkpoint_keeps_the_prompt_snapshot`: a checkpoint taken while the live sequence is longer than the saved
  prompt boundary leaves `saved_ids` at the boundary; the next prompt that rewrites the tail of the last reply
  reuses exactly that prefix, for the v1 stream and the v2 segmented save, a single slot, two unified slots and
  an MTP configuration.
- `checkpoint_stream_is_the_live_state`: a v1 stream saved after the reply was decoded restores into another
  slot and continues like the uninterrupted slot (the payload is the live state, not the prompt boundary).
- The round-trip covers prompt + generated tokens, KV rows, DeltaNet/MTP/PLE state and `q8` KV.

### Cross-slot and restart (E2E)

- save slot 1, restore into slot 0, continue there (`tools/test_slot_save.sh`, `full`);
- stop the server, start a fresh process with the same model, restore the file and continue (`restart`);
- `truncated.bin` and `corrupt.bin` are rejected with `400` while the server stays healthy.

### Unified

- `unified_kv_budget_grows_one_slot` stays green;
- E2E `unified`: a slot grown past `ctx / parallel`, restored into another slot without `force` → `409`;
  with `force=1` → `200` and `n_restored == n_saved`; the restored slot reports `pinned: true`;
- `unified_cache_reuses_the_saved_prefix` covers the next-request prefix reuse;
- `drop_slot_cache` invalidates a reclaimed slot's history.

### API (E2E `tools/test_slot_save.sh`)

- `501` without `--slot-save-path`;
- `400` for bad slot, filename, missing/truncated/corrupt file and path traversal;
- save/restore/erase response fields and timings, including `n_saved`/`n_written` and
  `n_restored`/`n_read`;
- a busy slot defers the save and then succeeds (`busy`);
- admin-only: a customer key gets `403` (checked by the route guard; the E2E script runs as admin).

### Regression

- 179 lib tests;
- `prefill_matches_reference`;
- `unified_kv_budget_grows_one_slot`;
- the E2E script's 21 `full` checks, 21 restart/busy/unified checks and the `501` check.

## 11. Rollout

The branch lands the feature in reviewable commits:

1. `35e5a8d` — this design document.
2. `5be4ad4` — the `STRATASLOT` v1 format module and its 13 unit tests.
3. `cccf98e` — token-history tracking and `--kv-unified` prefix reuse.
4. `36beb76` — streaming GPU save/restore/erase.
5. `af43fe1` — the history, unified-reuse and round-trip tests.
6. `1677ba1` — the HTTP routes, scheduler control jobs, pinning and `--slot-save-path`.

The feature is opt-in: without `--slot-save-path` the server behaves exactly as before. Update a
production command only when the operator wants explicit slot files and has provisioned the directory.

## 12. Open decisions

- Whether to add a checksum in v1.1 (current plan: framing + exact lengths).
- Whether to support image/DFlash/external-draft slots in v2.
- Whether to expose saved-file listing and deletion over HTTP (`GET /slots/files`,
  `DELETE /slots/files/{name}`) in a follow-up.
- Whether to add a web-UI button; not part of the first PR.
