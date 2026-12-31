# Conversation archive

Disk-backed, automatic archiving of idle slot state, with transparent restore when a later request continues an
archived conversation. This is the next layer above [SLOT-SAVE.md](SLOT-SAVE.md): that document defines the
`STRATASLOT` v1 file and the explicit save/restore API; this one defines the **policy, index, budget and matching**
that make those files a cache the server manages on its own.

**Status: implemented (phase 1, the phase-2 subset, and the operational follow-ups described below).** New archive
entries are format-2 segmented entries with content-addressed KV segments; leases, TTL, per-key quota, pin/unpin,
the `manifest.log` journal, v2 rebuild after manifest loss and an opt-in shutdown checkpoint are implemented.
v1 entries remain readable. Automatic v2 saves/restores use a background writer/reader with scheduler yields;
request-level `saving`/`restoring` states and multi-version branching remain open. The original phase-2 design is
kept for history in [SLOT-ARCHIVE-PHASE2.md](SLOT-ARCHIVE-PHASE2.md); this document records the implemented status.
The phase-1 decisions still hold:

- restore is automatic, by **exact token-prefix match**, optionally scoped by a request's `conversation_id`; without
  that field no client change is needed;
- checkpoint triggers are **before a slot is freed**, **before a prompt diverges from the slot history**
  (which covers switching conversation and compacting), and, when `--slot-archive-on-shutdown` is set, on a graceful
  stop;
- a checkpoint on server shutdown was a phase-2 follow-up at design time and is now implemented as an opt-in flag
  (off by default; see §9.6).

The existing explicit `--slot-save-path` files remain unchanged. The archive is a second, opt-in directory.

## Implementation status

Phase-1 code:

- `src/slot_archive.rs`: directory and JSON manifest, startup load/rebuild and orphan adoption, prefix index,
  budget and GC, lazy lineage pruning, owner/fingerprint gates.
- `src/gpu_model/slot.rs`: `save_slot_file_as` with an explicit conversation owner, `slot_owner`,
  `slot_fingerprint`, and the existing validated restore.
- `src/gpu_model.rs`: slot accessors used by the triggers, `kv_plan`/`kv_plan_exact`, and their pure tests.
- `src/main.rs`: `--slot-archive-*` flags, the checkpoint triggers in single-slot and `--parallel` serving,
  `GET /slots/archive`, `DELETE /slots/archive/{id}`, `POST /slots/archive/gc`,
  `POST /slots/{id}?action=checkpoint`, and the archive metrics.

Phase-2 subset added:

- `src/slot_segments.rs`: content-addressed KV segment store (`segments.json`, `segments/<2 hex>/<id>.seg`),
  parent-chain ids, refs/unref, rebuild/reconcile and GC.
- `src/slot_archive.rs`: `save_segmented` / `restore_segmented`, the `STRSTATE` state file, `STRKVSEG`/`STRRSEG`
  payloads, per-entry `SegmentRef` lists, `Lease`, TTL, per-key quota, pin/unpin and `pinned_bytes`.
- `src/gpu_model/slot.rs`: `save_kv_segment` / `restore_kv_segment`, `save_recurrent_to` /
  `restore_recurrent_from`, `save_slot_to` / `restore_slot_from`, and the bounded async writer/reader
  (`save_slot_file_async_as`). The v1 async path is used for v1-format restores; the phase-2 v2 saves were
  synchronous (the current automatic path is described below).
- `src/main.rs`: `--slot-archive-ttl`, `--slot-archive-per-key-gb`, `--slot-archive-pin-gb`,
  `POST /slots/archive/{id}?action=pin|unpin`, `pinned_bytes`/`expired` output, the lease-aware `DELETE` `409`,
  and the v2 checkpoint/restore path.
- `tools/test_slot_archive_dedup.sh`: end-to-end cross-conversation segment sharing, delete-refcount and restart.

Implemented after the phase-2 subset:

- `src/main.rs`: `--slot-archive-on-shutdown` (off by default), `--slot-archive-shutdown-timeout` (default `30s`)
  and `--slot-archive-gc-interval` (default `5m`); `checkpoint_slots_on_shutdown` on a graceful stop
  (`reason = "shutdown"`, most recently used first, until the admission deadline; an in-flight save may overrun it)
  and the periodic GC timer.
- `src/slot_archive.rs`: `JOURNAL = "manifest.log"` with append/compact and journal replay at open; `rebuild_manifest`
  reconstructs v2 entries from `.state` files, including the version-3 conversation scope, after manifest loss.
- Automatic v2 saves/restores use `start_async_segmented_save_conv` / `start_async_segmented_restore` with bounded
  channels and scheduler yields between GPU copies; the explicit `action=checkpoint` route stays synchronous.

Historical results from the phase-2 integration branch (not re-run for this documentation update):

- `tools/test_slot_archive.sh`: **106/106** checks (28 single + 10 restart + 21 parallel + 15 parallel-restart +
  30 lifecycle + 2 no-flag). The parallel run confirms A/B in two slots, C evicting one conversation, the archive
  entry matching the evicted token count, and a restore from disk after a process restart. The lifecycle run
  covers TTL expiry, pin survival, unpin/expiry and `404` on a deleted id.
- `tools/test_slot_archive_dedup.sh`: **88/88** (63 full + 25 restart). Shared segment rows report `refs >= 2`;
  deleting one entry keeps the segments used by the other; the surviving entry still restores with
  `cached_tokens > 0`; a restart restores again.
- `tools/test_slot_save.sh`: **43/43**, unchanged explicit save/restore.
- Full lib suite: **252/252**, including 40 `slot_archive` and 12 `slot_segments` tests.
- GPU: `slot_archive_` 3/3, `slot_segment_` 2/2, `slot_` suite (async owner/equivalence included), `unified_`,
  `prefill_cached_reuses_history`, `prefill_matches_reference`.
- `STRATASLOT` flags are stable across saves (the AUX flag no longer depends on whether `saved` was allocated).

Not implemented at this revision (the original phase-2 list was wider — see §17 and
[SLOT-ARCHIVE-PHASE2.md](SLOT-ARCHIVE-PHASE2.md) for the historical wording): request-level `saving`/`restoring`
states and fuller scheduler interleaving (the current yield services decode steps of other held slots only, not
admission or prefill), multi-version branching, and checkpointing parked host state on LRU eviction. The background
v2 save/restore path and the shutdown/journal/rebuild work listed as future in that design are now implemented.

## 1. Goal

A server with 2-8 slots in VRAM should behave as if it had hundreds of conversations available:

- when a slot is about to be reused, its state is written to disk instead of being dropped;
- when a request continues that conversation, the state is restored into a free slot and only the new suffix is
  prefilled;
- disk usage is capped by a configurable budget (for example 200 GiB), with LRU eviction and no unbounded growth;
- a corrupt, foreign or missing archive file never fails a request: the server falls back to a normal prefill.

The target use cases are long agent sessions and long builds: switching away from a conversation, compacting its
context, or stopping work for the night should not throw away a prefill that took minutes.

## 2. Non-goals

- Binary compatibility with llama.cpp `.slot` files. Explicit `--slot-save-path` files stay `STRATASLOT` v1;
  new archive entries are format 2 (a `STRSTATE` state file plus `STRKVSEG` segments), and v1 archive entries
  remain readable.
- Encryption or compression in v1. Files are plaintext, like the explicit slot files.
- Saving a slot in the middle of a generation. A checkpoint requires an idle slot whose `pos == history.len()`.
- Moving a live slot to disk asynchronously **in the original wave** (historical). Automatic v2 checkpoints/restores
  now use a background writer/reader: the model thread copies one segment at a time and yields to the scheduler
  between copies (§10.3). The explicit `action=checkpoint` route is still synchronous.
- Cross-model or cross-KV restore. The fingerprint still decides compatibility.
- A UI for browsing or editing archive entries. The HTTP metadata/delete API is enough for v1.
- Sharing entries between API keys by default. Entries are owner-scoped (§15).
- Guaranteeing a restore when no eligible idle saved victim exists or its state cannot be preserved in host RAM.
  Automatic restore never uses `force=1`; an explicit admin restore keeps its documented `force=1` semantics.

## 3. Current baseline

Already in `main` from SLOT-SAVE:

- `src/slot_file.rs`: `STRATASLOT` v1 header, token list, framed buffers, footer, filename validation;
- `src/gpu_model/slot.rs`: streamed `save_slot_file`, `restore_slot_file`, `erase_slot`, stable fingerprint;
- `GpuModel::history` / `Seq::history`: full prompt + generated-token history;
- `cache_begin` / `cache_begin_unified`: prefix reuse from `saved_ids`, including after a restore;
- `Sched` control jobs, pinning, `--slot-save-path`, `GET /slots` and the explicit POST routes;
- tests: format, history, unified reuse, save/restore round-trip, 43-check E2E.

What phase 1 added:

- an index of saved states (`manifest.json` plus the token-prefix lookup) so a request can find one;
- automatic triggers: a checkpoint on divergence and on unified reclaim, and an explicit admin checkpoint;
- a logical budget with LRU eviction and lazy lineage pruning;
- owner-safe bookkeeping: a checkpoint records `slot_owner`, not the requesting key;
- `GET /slots/archive`, `DELETE`, manual GC, `POST action=checkpoint` and archive metrics;
- best-effort restore: a missing, corrupt, foreign or owner-mismatched entry falls back to normal prefill.

What the phase-2 subset added: format-2 segmented entries with content-addressed KV segments and shared prefixes
(§7.1, §7.2), entry leases/refcounts, TTL, per-key quota, and the admin pin/unpin route. Implemented later: the
background v2 save/restore path with bounded channels and scheduler yields, the manifest journal, v2 rebuild after
manifest loss, and the opt-in shutdown checkpoint. Still open: request-level `saving`/`restoring` states and
multi-version branching.

## 4. Terms

- **Working set**: the slots currently resident in VRAM (`GpuModel::slots()`), with their KV and recurrent state.
- **Archive entry**: one immutable file plus one manifest row. Format 1 is a `STRATASLOT` v1 file; format 2 is a
  `STRSTATE` state file plus an ordered list of KV segments.
- **Segment**: a 1024-token content-addressed KV range shared by entries that have the same prefix, stored under
  `segments/` with a row in `segments.json`.
- **Checkpoint**: writing the state of an idle slot to the archive.
- **Prefix match**: an entry's token history is an exact prefix of the request's prompt tokens.
- **Lineage**: entry B extends entry A when A's history is a prefix of B's history. B's `parent` is A.
- **Lease**: a transient reference held while a lookup/restore/save is in flight; `DELETE` answers `409` and GC
  skips a leased entry.
- **Hit**: a request whose prompt matches an entry and is restored from it.
- **Fallback**: the normal path, prefill from position 0 (or from whatever RAM prefix exists).

## 5. Why token-prefix matching

The KV rows and the recurrent state are a pure function of the token prefix, the model configuration and the KV
layout. They are not a function of a conversation id, a session cookie or a chat name. Two consequences:

1. Any request whose prompt starts with a saved history can reuse that state, even if it comes from another client
   that happens to share a long prefix (same system prompt, same tools, same document).
2. No client change is needed. OpenAI and Anthropic clients keep sending the full message list; the server
   tokenizes it and looks for the longest saved prefix.

**Optional conversation scoping.** A chat request may set a top-level `conversation_id` string (`conversation` is
accepted as an alias). It acts like llama.cpp's session id: archive lookups, checkpoints and saves only match entries
recorded for the **same** conversation, and a `--parallel` slot's saved prefix is only reusable by the conversation
that put it there. The id is stored with the manifest entry (and folded into the entry id), not compared as text
against the messages. Both v1 `.slot` snapshots and v2 segmented checkpoints persist the scope of the slot that is
checkpointed: v1 records it in the manifest row and the scoped entry id (the `.slot` file itself carries no
conversation id), while the v2 writer records it in the entry id, the manifest row and the `STRSTATE` header, and
scopes the lineage parent to the same conversation. Omitting the field keeps the old behavior exactly: `None`
matches unscoped entries only, and legacy unscoped entries stay valid, so token-prefix matching between requests
that send no id is unchanged. Clients that share a long system prompt can opt into separate conversations to keep
their hot KV apart; requests that name the same id get session-style isolation from other conversations without
changing the token stream. `Some("")` is a distinct scope from no id at all.

The match is **exact on token ids**, never on text similarity, embeddings or message hashes:

- the entry must be from the same model/KV/YaRN/split fingerprint;
- the entry must belong to the same owner (API key id) unless the server has no keys at all;
- the entry's conversation must equal the request's `conversation_id` (an absent id matches only unscoped entries);
- the entry's token list must equal the request's first `n` tokens;
- the entry's `n` must not exceed the request's `keep` or the current `--ctx`.

**Compact does not reuse the old prefix.** A compacted prompt is a summary plus recent messages: it is generally not
a prefix of the old conversation, so the old KV cannot accelerate it. The pre-compact entry is still valuable for
rollback and audit, and the post-compact prompt is prefilled once and then checkpointed as a new lineage. This
document does not pretend otherwise.

## 6. Architecture

```
             request
                |
          tokenize prompt
                |
      archive.lookup(owner, prompt[..keep], fingerprint)
          | hit                         | miss
          v                             v
  restore into a free slot       normal slot selection
          |                             |
  prefill only the suffix        prefill (cache_begin)
          \_____________________________/
                        |
                 generation starts

  slot idle and about to be reused / prompt diverges / unified reclaim / graceful stop (opt-in)
                        |
              archive.checkpoint(slot, reason)
                        |
          STRATASLOT v1 file (legacy) or format-2 state + segment chain
                        |
                 budget / GC check
```

Components:

- **`Archive`** (server side): directory, logical budget, manifest and prefix index, owner handling, GC, metrics.
  Owned by `Hosting` and shared with `Sched` (parallel) or `Runner::Gpu` (single slot).
- **`SegmentStore`**: content-addressed KV segments (`segments.json` + `segments/`), refs/unref, rebuild and GC.
  It is shared by v2 entries but never exposed over HTTP.
- **`Sched` / `Runner`**: decide when a slot is about to be lost, call `checkpoint`, and look up an entry before
  admission.
- **`GpuModel`**: exposes `slot_tokens`, `saved_owner`, `slot_fingerprint`; performs the GPU copies in
  `save_slot_file`/`restore_slot_file` (v1) and `save_kv_segment`/`restore_kv_segment` plus
  `save_recurrent_to`/`restore_recurrent_from` (v2).
- **Writer/reader threads**: used by the v1 async save/restore API and by automatic v2 saves/restores
  (`start_async_segmented_save_conv` / `start_async_segmented_restore`). The model thread performs bounded GPU
  copies with scheduler yields between them; the explicit v2 checkpoint route is synchronous. The server's
  `pending` list and 10 s drain remain for the v1 API.

The archive must not live inside `GpuModel`: the GPU code knows how to copy a slot, not where the cache directory
is, how much disk it may use or which slot to pick. Triggers and matching belong to the scheduler.

## 7. Archive layout and manifest

### 7.1 Files

```
<archive-dir>/manifest.json
<archive-dir>/manifest.json.tmp.<pid>.<nanos>
<archive-dir>/manifest.log             append-only manifest journal
<archive-dir>/manifest.json.bad.<ts>   corrupt manifest moved aside at open
<archive-dir>/manifest.log.bad.<ts>    unusable journal moved aside at open
<archive-dir>/segments.json
<archive-dir>/segments.json.tmp.<pid>.<nanos>
<archive-dir>/<2 hex>/<id>.slot        format 1 (legacy entries)
<archive-dir>/<2 hex>/<id>.state       format 2 state file
<archive-dir>/<2 hex>/<id>.meta.json   optional per-entry recovery metadata (parent, pinned)
<archive-dir>/<2 hex>/.<id>.<pid>.<nanos>.tmp
<archive-dir>/segments/<2 hex>/<id>.seg
<archive-dir>/segments/<2 hex>/.<id>.*.tmp
```

- The two-hex shard is the first byte of the entry id, so one directory does not hold tens of thousands of files.
- `id` is server-generated: `hex64(fingerprint) + "-" + hex64(owner) + "-" + n_tokens + "-" + hex64(prefix_hash)`,
  plus `-hex64(conversation_hash)` for a scoped entry. It is stable for the same state and scope, which makes
  entry-level dedupe trivial: two conversations with the same tokens get different ids but still share the
  content-addressed KV segments.
- New entries are format 2: an `id.state` file with the token list and recurrent snapshot, plus segment refs in
  the manifest. v1 `.slot` files remain listed and restorable.
- Each committed entry also gets a small `id.meta.json` sidecar in the same shard. It is additive: the payload
  bytes, their versions and the `manifest.json` row schema are unchanged. The sidecar is written on commit, on
  pin/unpin and backfilled/healed from the manifest at open; it is removed when its entry is deleted or evicted.
- A format-2 entry can no longer be copied into `--slot-save-path` as one file, because its KV lives in segments.
  The explicit v1 files and their restore route are unchanged.
- Temp files are created `0600`; the directory and segment store are created `0700` if missing.

### 7.2 Manifest

`manifest.json` is a small JSON object rewritten atomically on change. A v1 row has `format: 1` and a `.slot`
file; a v2 row adds `state_file` and an ordered `segments` array:

```json
{
  "version": 1,
  "entries": [
    {
      "id": "a1b2c3d4e5f60718-0000000000000007-1058-9f3c2a1b4d5e6f70-7b58536a359e2ab1",
      "file": "a1/a1b2c3d4e5f60718-0000000000000007-1058-9f3c2a1b4d5e6f70-7b58536a359e2ab1.state",
      "state_file": "a1/a1b2c3d4e5f60718-0000000000000007-1058-9f3c2a1b4d5e6f70-7b58536a359e2ab1.state",
      "segments": [{"id": "0123456789abcdef", "start": 0, "end": 1024}],
      "bytes": 7354321,
      "n_tokens": 1058,
      "owner": 7,
      "conversation": "agent-a",
      "fingerprint": "a1b2c3d4e5f60718",
      "prefix_hash": "9f3c2a1b4d5e6f70",
      "created_ms": 1795766400000,
      "last_used_ms": 1795766400000,
      "parent": null,
      "pinned": false,
      "reason": "divergence",
      "format": 2
    }
  ]
}
```

Fields:

- `id`: stable identity; also the entry-level dedupe key.
- `file`: path relative to the archive directory; never accepted from a client. For v2 it points at the same
  state file as `state_file`.
- `state_file` (v2): the `STRSTATE` file with the token list and recurrent snapshot.
- `segments` (v2): ordered `{id, start, end}` refs covering `[0, n_tokens)` contiguously.
- `bytes`: apparent size used for the logical budget. For v2 it is the state file plus the segment bytes this
  entry created; shared segments are not charged again. `st_blocks` is not used.
- `n_tokens`: the entry's history length, i.e. the number of KV rows it restores.
- `owner`: the **conversation owner**, not the owner of the request that triggered the checkpoint (§9.5).
- `conversation` (optional): the conversation id of the slot that was checkpointed. Older rows omit it and are
  unscoped; `None` matches only unscoped requests, and `""` is a distinct scope. For v2 entries it is verified
  against the `STRSTATE` header on open and restore, and recovered from that header on rebuild.
- `fingerprint`: the stable `slot_fingerprint` from SLOT-SAVE.
- `prefix_hash`: a 64-bit hash of the full token history. It is only a candidate filter; the restore verifies the
  exact tokens, so a collision wastes a read but cannot select a wrong state.
- `created_ms`, `last_used_ms`: wall-clock milliseconds; LRU uses `last_used_ms`.
- `parent`: the longest entry whose history is a prefix of this one, if known; used for lineage pruning.
- `pinned`: admin protection from GC; set by `POST /slots/archive/{id}?action=pin|unpin`.
- `reason`: `divergence`, `evict`, `checkpoint` or `shutdown` (the last only from `--slot-archive-on-shutdown`);
  a manifest rebuild records `recovered`.
- `format`: `1` or `2`.

**Recovery metadata sidecar.** `<2 hex>/<id>.meta.json` is a versioned, per-entry JSON file:

```json
{"v": 1, "id": "<entry id>", "parent": null, "pinned": false}
```

It stores only `parent` and `pinned`: the two fields a payload rebuild cannot infer. `manifest.json` remains the
authoritative index; the sidecar exists so a file-only rebuild can restore those two fields after the manifest is
lost. A missing, unreadable, corrupt, wrong-version or wrong-id sidecar is ignored: the entry stays readable and
falls back to the legacy defaults. Because the sidecar is keyed by the stable entry id, a v1 `.slot` entry whose
scoped id cannot be reconstructed from its payload (§7.3) keeps that pre-existing recovery limit.

`used_bytes` is derived by summing `bytes`; it is not stored, to avoid a second source of truth. Segment rows in
`segments.json` carry their own `bytes`, `n_tokens`, `parent`, `refs` and timestamps.

### 7.3 Atomicity and startup

- File: the existing save writes a temp file in the destination directory, fsyncs it, then renames it over the
  target. The archive uses the same path but with a server-generated name; v2 segments do the same under
  `segments/`.
- Manifest: write `manifest.json.tmp.<pid>.<nanos>`, fsync, rename over `manifest.json`, fsync the directory on Unix
  (best effort elsewhere). `segments.json` uses the same temp+fsync+rename sequence.
- Journal: additions, deletions, pins and batched LRU touches are appended as fsynced JSON lines to `manifest.log`.
  A failed append is rolled back to the previous length; a truncated tail record is ignored on open. At open a valid
  `manifest.json` is loaded and the journal replayed over it; the journal is compacted into the snapshot when it
  reaches the snapshot's size or 4096 records, and eagerly for archives with at most 256 entries. If the snapshot is
  missing or corrupt, the journal is discarded (preserved as `manifest.log.bad.<ts>`) and the index is rebuilt from
  the files. The journal is a delta since compaction: its `pin` records and `add` rows depend on the snapshot they
  were applied to, so it is not a complete recovery log. With a valid snapshot the replayed rows are authoritative
  and per-entry sidecars are refreshed from them; a file-only rebuild uses the sidecars instead.
- Crash windows:
  - file renamed, manifest not updated: the file is an orphan. At startup a v1 `.slot` orphan is adopted by
    reading its header and token list, or deleted if invalid; a segment orphan is adopted with `refs = 1` and
    reconciled from the surviving v2 entries. A v2 `.state` orphan is **not** turned back into an entry;
  - manifest updated, file missing: the entry is dropped at startup;
  - temp file left: deleted at startup (no writer survives a restart).
- Startup validation parses the manifest, stats every file and (v1) reads the `STRATASLOT` header, or (v2) reads
  the `STRSTATE` header and checks that every referenced segment exists with matching tokens. For a v2 entry the
  header's conversation, owner, fingerprint and token count must also equal the manifest row. Full buffer/footer
  validation stays on restore.
- A corrupt or missing `manifest.json` is moved aside (`manifest.json.bad.<ts>`) when present and the index is
  rebuilt by scanning the shard files: v1 `.slot` files are adopted from their header, and v2 `.state` files carry
  their own ordered segment refs, so a v2 entry **is** reconstructed after manifest loss (the segment store's
  `segments.json` is likewise rebuilt from `.seg` files). A v1 `STRSTATE` file with no refs cannot be rebuilt; it
  is left on disk. A version-3 state file also carries the conversation scope, so a rebuilt entry keeps its id and
  answers only scoped lookups. Legacy version-1/2 state files have no scope and rebuild unscoped, with their
  original unscoped id — no scope is guessed.
- **Recovery limits.** A rebuilt entry reads `pinned`/`parent` from its `.meta.json` sidecar. Without one (a legacy
  archive predating the sidecar, or a corrupt sidecar) it is explicitly reported and defaults to unpinned/no
  parent; the log names the entry and states that file mtimes are used for `created_ms`/`last_used_ms` and the
  reason is `recovered`. Payload bytes, formats and versions are never changed. A recovered `parent` is accepted
  only when the parent entry survived and has the same fingerprint, owner and conversation scope and an exact,
  strict token-history prefix; a missing or incompatible parent is logged and its link cleared. Orphan sidecars
  (entries that did not survive validation) are removed. After such a recovery the normal TTL/LRU/lineage GC
  applies: a legacy entry is unpinned and may be evicted when idle or over budget, and without a parent link it
  cannot be lineage-pruned. A recovered pin behaves exactly like a manifest pin (§11).
- `STRSTATE` versions: version 1 (read-only, no segment refs), version 2 (unscoped checkpoints, still written so
  older binaries can read them) and version 3 (a length-prefixed optional conversation id, `None` distinct from
  `Some("")`, stored before the segment refs). Only scoped entries use version 3; downgrading a binary cannot read
  those entries, but unscoped archives stay readable.
- Entries with a foreign fingerprint are kept (they may be valid after switching back to that model). A save
  under budget pressure evicts them before the least-recently-used entries; manual GC has no current-fingerprint
  argument, so it treats them as ordinary LRU candidates.
- `manifest.json` rewriting is O(entries). At 10k entries it is about 3 MB; structural changes append to
  `manifest.log` (the journal is compacted on size/record thresholds) and LRU touches are batched. `segments.json`
  is a second full rewrite. Switching to SQLite remains open.

## 8. Matching and automatic restore

### 8.1 Lookup

```
lookup(owner, prompt, keep, fingerprint, ctx):
    n_max = min(keep, ctx)
    candidates = entries where
        owner == owner and fingerprint == fingerprint and n_tokens <= n_max
    for each distinct n_tokens, compute hash(prompt[..n_tokens])
    sort candidates by n_tokens descending
    for entry in candidates:
        if entry.prefix_hash == hash(entry.n_tokens)
           and entry file is readable
           and read_tokens(entry.file) == prompt[..entry.n_tokens]:
               return entry
    return none
```

- Hashing the request prefixes is linear in the prompt length, which tokenization already paid for.
- Candidates are usually few (tens to hundreds). A bucket by `(fingerprint, owner)` and sorted `n_tokens` keeps the
  scan small; a trie is unnecessary for v1.
- Exact verification reads only the token list at the start of the entry (`4 * n_tokens` bytes): the `STRATASLOT`
  header for v1, the `STRSTATE` header for v2, not the KV or segments.
- The file is opened read-only. `lookup_leased` returns a lease that `DELETE` and GC honor, so an entry cannot
  disappear between lookup and restore. The caller keeps the lease until the restore returns; dropping it early
  reopens the phase-1 race. The request's longest-prefix lookup is unchanged by the preservation gate below.
- **Exact L3 preservation lookup** (§8.3): automatic-restore preservation uses a separate ignored-by-metrics
  `lookup_exact_leased_conv(owner, conversation, tokens, fingerprint)` that matches only a committed format-2 entry
  whose **complete** saved history equals the slot's full saved boundary, with the exact owner, optional
  `conversation_id` bucket, model fingerprint and zero RoPE offset, after validating the `STRSTATE` header, ordered
  segment refs, content-addressed chain and segment files/rows (`segmented_restore_plan`). It never exposes an
  in-flight spill reservation (which is not in `entries`), and a shorter prefix, changed token, non-zero rope,
  foreign scope, corrupt/truncated state file or missing segment returns a miss. On a hit it touches the entry and
  returns a `Lease`; request hit/miss counters do not move. The payload bytes themselves are validated by the
  existing bounded async reader during the actual restore; a failed payload read resets the target slot and falls
  back to prefill.

### 8.2 Slot selection and prefill

1. Prefer an in-RAM state when it is at least as long as the archive entry: no disk read.
2. Otherwise pick an idle slot using the same narrow idle rule as victim selection, not `!held` alone: not held,
   prefilling, pinned, admitted in the batch, active in the model, or carrying queued step/spec work or a conflicting
   pending KV/quota claim. Prefer an empty slot; among non-empty idle slots, the least recently used.
3. If that slot holds another conversation, preserve it before the restore overwrites it. Outside unified KV this is
   the existing archive checkpoint; under `--kv-unified` it needs a pinned exact-scope host-RAM L2 copy (`ParkedPool`)
   or, only on this automatic-restore path, a live lease on a committed exact format-2 L3 copy of its full saved
   boundary (§8.3). A missing exact backup skips the restore and falls back to prefill. Then restore the entry. The
   existing restore validates fingerprint, counts, lengths, scope and footer before writing GPU rows; on failure it
   resets the slot.
4. Mark the slot pinned (existing behavior), admit the request, and let `cache_begin` / `cache_begin_unified`
   reuse the restored prefix. The request prefills only `prompt[reused..]`. The pin is cleared once the request
   holds the slot, so a later unified reclaim is not blocked by a restore that has already been admitted.
5. Report the restored length in `usage.prompt_tokens_details.cached_tokens` through the existing `reused` value.

If no slot is free, the request queues as it does today. Automatic restore never takes a slot that a request
holds or protects, and never uses the explicit `force=1`. The admin can still restore explicitly with `force=1`
where that behavior is wanted; its preflight and eviction contract are unchanged.

### 8.3 Unified KV

- A restored slot may need to grow. `GpuModel::kv_plan_exact(slot, n)` (§9.3) reports which slots would be
  reclaimed, now requiring both the shared token budget and the physical VRAM headroom to fit; an infeasible plan
  is an error before anything is mutated. On a trim-capable backend (CUDA), the growth precheck may credit the
  target's old buffers, the reclaimed victims' releases and the currently-unused allocator-pool bytes above the
  non-trimmable residual baseline (slack in backing allocations that still hold live buffers) that the staged
  growth's trim returns to the driver before its fresh allocation (`trim_pool()` there is the proof for the credit;
  the precheck itself stays read-only and never trims or allocates). Per-block pool sizes remain opaque and are
  never relied on for allocation fit; non-trim backends and non-trimming growth paths stay fail-closed.
- Separate from the point-in-time headroom check, the unified budget is a persistent per-device byte quota: the
  unallocated `quota - live` bytes are reserved from non-KV allocations, a pending whole-prompt reservation claims
  its net unallocated draw (and its victims) so another reservation cannot double-commit the same bytes, and a K/V
  resize spends only its admitted lease. Shrink/reset/rollback/rebuild release or restore the exact installed bytes;
  external allocations outside the process remain outside the ledger and can still trigger a clean headroom error.
- A failed unified resize keeps an explicitly accounted state: one rollback attempt restores the previous caches,
  or the target is rebuilt at base capacity; if that rebuild cannot fit, one bounded pass parks and reclaims
  coherent inactive slots down to one row each (never an active slot, the target, or model/expert weights) and
  retries the rebuild once. A target that still cannot fit stays `kv_invalid` with its placeholder bytes accounted
  and a later admissible request retries recovery before planning/unparking. A batched admission/resize failure is
  confined to its job; healthy co-batched jobs and active slot contexts are untouched.
- Automatic restore may overwrite a non-empty restore target or reclaim a non-empty idle victim only after
  resolving preservation for the selected target and every victim in **both** the prefix plan and the whole-prompt
  plan before any mutation. Per non-empty slot the resolver prefers pinning an exact-scope L2 `ParkedPool` handle
  (`--cache-ram`); when that is unavailable (an L2 miss or an over-cap state), it may instead take a live lease on a
  committed exact format-2 L3 archive entry matching the slot's **full** saved boundary: exact owner, optional
  `conversation_id` bucket, current fingerprint, complete saved-token equality (not a shorter prefix), a stable
  non-empty saved boundary (`saved_pos == saved_tokens.len()`), zero RoPE offset and an unshifted/unwindowed,
  non-RPC slot state, with its `STRSTATE` header and segment plan validated before the lease is returned. An
  uncommitted spill reservation, a shifted/image/windowed state, a corrupt/incomplete entry or a changed exact plan
  cannot authorize a shrink. The L3 lease is tied to the caller (not a boolean flag or the legacy `victims_parked`
  hint) and stays alive through exact-plan application, victim shrink, the async restore, reader join and failure
  cleanup; `DELETE` and GC leave it alone until dropped.
- Model-side restore-only seam: `GpuModel::kv_apply_archive_restore_plan` revalidates the exact stored plan (same
  target and victims), each caller proof against the slot's current saved boundary and the live archive lease,
  the narrow idle predicate, physical headroom, budget, quota accounting, shrink recovery and the one-row floor
  before any shrink; it never invents or re-pins an L2 copy and never replans silently. Regular
  `kv_apply_request`/`kv_grow_unified` admission remains **L2-only**, manual explicit `POST /slots/{id}?action=restore`
  keeps its own `force=1` contract unchanged, and normal prefill admission is not widened.
- Every victim in both plans must still pass the fail-closed narrow idle predicate: not the target, not admitted in
  this batch, `held`/`prefill`/`pinned` false, no queued step/spec work, fresh `GpuModel::active` false, no pending
  KV request or overlapping quota claim, above the one-row floor, coherent, not invalid, and not shifted/windowed.
  A protected/uncertain slot, missing exact backup, uncommitted reservation or changed plan releases every temporary
  L2 pin, archive lease and KV/quota claim before any shrink and leaves capacities/history untouched; automatic
  restore drops the incoming archive lease and falls back to ordinary prefill (or its existing clean admission
  error if prefill itself cannot fit). Automatic restore never uses `force` and never mutates a protected slot.
- Manual explicit `POST /slots/{id}?action=restore` keeps its own contract: without `force=1` it returns the typed
  `409` conflict for non-empty victims; with `force=1` it may evict idle victims (best-effort parking, not the
  automatic L2 proof requirement). Its preflight rejections still mutate nothing.
- The restored slot is pinned until the request holds it or `action=erase` clears it, so a later growth cannot take
  it between the restore and admission.
- `--ctx` changes: entries with `n_tokens > ctx` are skipped, never truncated; the KV layout fingerprint does not
  include the current capacity by design.

### 8.4 Failures

Every failure is best-effort:

- unreadable/corrupt/truncated entry: log, skip it, and fall back; phase 1 does not mark it bad, so an admin can
  delete it or a manifest rebuild can drop it;
- fingerprint mismatch: skip, never attempt;
- owner mismatch: skip, never attempt;
- L2/L3 preservation or victim eligibility failure: skip the restore before any shrink, release all temporary
  L2 pins, archive leases and KV/quota claims and leave capacities/history untouched, then use the ordinary
  prefill path (or its clean admission error);
- manifest row inconsistent with its file at startup: drop the row and rewrite the manifest;
- restore I/O error after GPU writes started: the existing restore resets the target slot, and the chat falls back
  to a normal prefill;
- archive directory or a single read/write failing at run time: log and skip the operation (a lookup is a miss);
  the chat keeps serving. A directory that cannot be opened at startup stops the server with the path in the error.

The HTTP request must never receive a `4xx`/`5xx` because the cache missed or broke.

## 9. Checkpoint triggers

### 9.1 A prompt diverges from the slot history

This is the "switch conversation" and "compact" trigger. The scheduler knows the slot that will receive a chat and
the request's tokens/`keep`. Before the prefill:

```
let h = g.slot_tokens(slot);
let extends = !h.is_empty() && keep >= h.len() && ids[..keep].starts_with(h);
if !extends { archive.checkpoint(slot, "divergence"); }
```

- `cache_begin` calls `park()`/`reset()` in this case. Under `--kv-unified` the automatic archive write is replaced
  by that RAM park: `cache_begin_unified` parks the outgoing saved prefix into the bounded `Parked` pool and the
  scheduler skips the synchronous `reason=divergence` checkpoint. The state is retained in host RAM for the next
  same-owner request whose tokens continue it; a full or disabled pool is a miss (re-prefill), not a disk fallback.
  Explicit `action=checkpoint` and graceful-shutdown saves still write to the archive.
- The trigger archives only if `h.len() >= --slot-archive-min-tokens`, and skips if the same history was already
  checkpointed (same `id`).
- A compacted prompt is just a diverging prompt: the pre-compact state is saved, then the compacted context is
  prefilled and, after the turn, checkpointed as a new lineage.
- If the agent wants a checkpoint *before* it builds the compacted prompt, `POST /slots/{id}?action=checkpoint`
  gives it that point explicitly. The automatic trigger covers the server-side view (the prompt arrives diverging).

### 9.2 A slot is about to be freed or reclaimed

- **Parallel admission**: the scheduler picks a free slot. If that slot holds another conversation and will be
  reset, checkpoint it first (same test as §9.1).
- **Unified growth**: outside a unified budget, before `kv_need`/`kv_grow_unified` drops the victims' caches,
  checkpoint each non-empty victim. Under `--kv-unified` the scheduler instead admits the complete prompt with
  `kv_admit_request` before archive lookup/restore, victim preservation or prefill; the returned exact `KvPlan`
  follows the same order and `fits` rule, and `kv_apply_request` grows the slot once to the whole-prompt target
  before the first forward. Before any planned shrink, the single save-first helper revalidates the unchanged plan
  and the narrow idle predicate, then saves each non-empty victim into an exact-scope L2 `ParkedPool` entry and pins
  that stable handle until the shrink/grow transaction ends. A handle-less/uncommitted async spill or an L2 miss
  aborts the transaction with no shrink: prior pins are released, the request claim is cleared, and admission
  returns its clean error (or automatic restore falls back to prefill). A post-release shrink failure immediately
  runs the existing baseline recovery while the saved L2 handle stays pinned and never consumes the copy. Pins are
  released on every success/error exit; S6 hit/restore counters do not move for parking/shrinking. This save-first
  admission path remains L2-only: L3 archive preservation is accepted only by the restore-only seam of §8.3. The
  reservation spans `sys`/`keep`/tail phases, short prompts, image rows, RAM unpark and automatic archive restore
  (which reuses the full target instead of growing only for its shorter prefix); a divergence/draft reset does not
  shrink below the reserved capacity, a failed restore that erases the target keeps the reservation for the
  normal-prefill fallback, and the guard is cleared on completion/error before decode.
  While the reservation covers a position (`upto <= prompt`), `kv_need_plan` does not apply the 90% proactive
  policy. If state changes during cache setup, the same full prompt length is revalidated/recomputed and every
  victim of a fresh plan goes through the same save-first helper before any shrink; if the preflighted plan's
  headroom no longer fits, growth fails before any victim is touched and the parked prefix stays in RAM. Decode
  proactive growth outside a reservation is best-effort while the position still fits the current capacity: a
  failed plan/growth is logged and skipped, and the request continues at the unchanged capacity (a position past
  the capacity still fails, and explicit plans stay fail-closed). The
  admission reservation also holds a ledger claim on the unallocated unified-KV quota: replanning replaces it,
  `kv_clear_request` or a completed growth releases it, and a second overlapping reservation is refused before
  parking or shrinking. Manual explicit `force=1` restores keep their exact-prefix planning and best-effort
  eviction contract (outside this automatic rule). Outside unified KV nothing changes.
- **Park/LRU eviction**: when `insert_parked` drops an old parked state to make room in `--cache-ram`, that state is
  simply evicted from the volatile pool (a cache miss, not a disk fallback). It is host-resident, so no GPU copy is
  involved; durable per-LRU-entry persistence would be a separate async-archive request.
- **`erase`**: an explicit admin erase means delete, not archive. Do not checkpoint.

The hook must stay **outside** `drop_slot_cache`/`kv_grow_unified`: those run deep inside the GPU code, sometimes
mid-forward, and adding file I/O there would be fragile and recursive. The scheduler computes the plan, archives,
then lets the model grow.

### 9.3 Reclaim plan

`GpuModel` has:

```rust
/// The rounded target and ordered victims for slot `s` to hold `n` tokens. Pure: reads capacities, active
/// flags, installed K/V buffer lengths and a `mem_info` snapshot; changes nothing.
pub fn kv_plan(&self, s: usize, n: usize) -> anyhow::Result<KvPlan>;
pub fn kv_plan_exact(&self, s: usize, n: usize) -> anyhow::Result<KvPlan>; // restore/whole prompt: no proactive step
pub fn kv_admit_request(&mut self, s: usize, n: usize) -> anyhow::Result<KvPlan>; // exact whole-prompt reservation
pub fn kv_apply_request(&mut self, s: usize, parked: bool) -> anyhow::Result<()>; // apply once before first forward
pub fn kv_clear_request(&mut self, s: usize); // clear on completion/error before decode
pub fn kv_plan_preflight(&mut self, s: usize, n: usize) -> anyhow::Result<KvPlan>; // alias of kv_admit_request
```

It shares the `reclaim_plan`/`reclaim_plan_physical` helpers with `kv_grow_unified`: victims satisfy both the
shared token budget and the physical VRAM headroom for the replacement K/V set, largest idle slot first, plus the
narrow idle predicate above. The scheduler admits an entire prompt with `kv_admit_request` (exact target for the
full logical prompt length) before archive lookup/restore, victim preservation and prefill, revalidates the plan
and predicate, saves/pins each non-empty victim's exact-scope L2 copy, then applies the reservation once with
`kv_apply_request` before the first forward; restore paths use `kv_plan_exact` for their prefix and reuse an active
reservation instead of growing separately. The plan is deterministic on the single model thread; no other job can
change capacities between planning and growing. A whole-prompt reservation is never replaced by a shorter phase's
`upto`; a changed capacity or idle set recomputes for the same full prompt length and saves/pins its victims
through the same helper before any shrink, while a plan whose headroom no longer fits or whose L2 copy is missing
fails before mutation. Admission also records the plan's net claim in the shared quota ledger (`KvQuota`) so
competing reservations cannot claim the same protected unallocated bytes; apply surrenders the claim to the resize
transaction, and clearing the reservation or rollback/rebuild returns the ledger to the actual installed K/V bytes.
Decode after `kv_clear_request` uses the proactive `kv_need` path, with best-effort growth while the token fits the
current capacity (a refused proactive plan/growth is logged and skipped, keeping the current capacity; explicit
plans and positions past the capacity stay fail-closed).

### 9.4 Minimum work

Avoid archiving noise:

- `--slot-archive-min-tokens 256`: do not archive tiny states;
- `--slot-archive-min-delta 16384`: do not rewrite a lineage unless it grew by at least this many tokens since the
  last checkpoint;
- skip if the current history is byte-identical to the newest entry for that lineage (same `id`);
- never archive a busy slot (`held[slot] || prefill[slot]`), a slot with `pos != history.len()`, or an empty slot.

The growth filter is evaluated **when a checkpoint is requested**, not on a timer. The three
triggers interact with it differently:

- **Automatic divergence** (`reason=divergence`, a prompt that no longer extends the resident
  history) and **automatic eviction/reclaim** (`reason=evict`, an idle victim under a unified KV
  budget) take the non-forced path, so a continuation that grew less than `--slot-archive-min-delta`
  past the longest archived prefix is skipped. The slot keeps its live history and the next
  opportunity is re-evaluated against the same prefix. **Under `--kv-unified` these two automatic
  triggers do not run at all:** a diverging or reclaimed prefix is parked in the bounded host-RAM
  pool instead, so no archive entry is written and the min-delta filter never sees them (§9.1, §9.2).
  Explicit checkpoints and graceful-shutdown saves still apply the filter as described below.
- **Explicit** `POST /slots/{id}?action=checkpoint` is synchronous and applies the same filter
  (and `--slot-archive-min-tokens`); a skipped request returns no new entry. The separate
  `action=save` / `--slot-save-path` file API is not an archive checkpoint.
- **Graceful shutdown** with `--slot-archive-on-shutdown` passes `force=true`: it ignores
  `--slot-archive-min-delta` because it is the last chance for that conversation, but still enforces
  `--slot-archive-min-tokens` and the shutdown deadline. `SIGKILL`/crash cannot be covered.
- An **exact duplicate** is touched rather than rewritten and bypasses the filter, as does a
  **first entry** with no archived prefix.

**Why the default is 16,384.** `tools/bench_archive_min_delta.sh` drives these two automatic triggers;
`tools/run_archive_min_delta_matrix.sh` runs a fixed 4-GiB, 3-repetition matrix over `--ctx`
32,768 / 65,536 / 131,072 and thresholds 1,024, 16,384 and `ceil(0.02 * ctx)`. With a multi-turn
divergence trace, 16,384 wrote 888 / 1,008 / 1,136 MiB against 1,006 / 1,123 / 1,357 MiB for both
1,024 and 2%, while the restored prefix was identical at every context (9,902 / 15,838 / 23,957
tokens). Restore cost (16,384 minus 2%) was +14.5 / -0.1 / -2.8 ms and decode p95 stayed within
1.2 ms. Under unified-KV reclaim all three policies wrote the same bytes and reproduced the same
prefix, with `reason=evict` checkpoints confirmed in every run. A percentage threshold therefore
does not combine 16k's write behaviour with 1k's recovery: the divergence trace grows a lineage by
768 tokens per turn, below the 1,311-token 2% threshold at 65,536, so it is the cumulative growth at
each checkpoint opportunity (not one increment) that crosses the small thresholds and 2% writes as
much as 1,024 at every context. The incumbent absolute 16,384 is
kept; the full per-cell table and the decision rule are recorded on issue #59. A deliberate
smaller threshold is still available per deployment via `--slot-archive-min-delta`.

### 9.5 Owner of a checkpoint

A checkpoint must record the owner of the **conversation**, not the owner of the incoming request that triggered
the eviction. Otherwise owner B could archive owner A's slot and later match it, leaking A's state.

`GpuModel::saved_owner` is the owner of the saved state. `GpuModel` exposes:

```rust
pub fn slot_owner(&self, s: usize) -> u64; // saved_owner for slot s
```

and the save call takes an explicit owner:

```rust
pub fn save_slot_file_as(&mut self, slot: usize, path: &Path, owner: u64) -> Result<u64>;
```

`save_slot_file` keeps its current signature and calls the new one with `self.owner`. `save_slot_file_as`
restores the caller's request owner on success, error and unwind. The archive always uses `slot_owner(slot)`, even
when the triggering request belongs to another key. Matching still compares the entry's owner with the
**request's** owner; a mismatch is a miss.

If the server runs without API keys, every request has owner 0 and the archive is effectively server-wide; document
this in HOSTING.

### 9.6 Shutdown (opt-in, implemented)

Phase 1 selected divergence and eviction, not shutdown; a checkpoint on a graceful stop was a phase-2 follow-up and
is now implemented. `--slot-archive-on-shutdown` is **off by default**; enable it for the overnight workflow so that
a stop does not lose a conversation which has not diverged or been evicted. The paired
`--slot-archive-shutdown-timeout DURATION` sets the deadline (default `30s`; units `d`, `h`, `m`, `s`, a bare number
is seconds; it must be at least 1 s when the flag is on).

On a graceful stop the server checkpoints every non-empty resident slot, most recently used first, before the model
is freed. Partial or image states are skipped; `--slot-archive-min-tokens` still applies, but the shutdown save
ignores `--slot-archive-min-delta` because it is the last chance for that conversation. The deadline is checked
between slots, not inside a save: a save already running finishes and is never cancelled, even when it overruns the
deadline (the overrun is logged and reported in the final summary with the slot and the elapsed time); later slots are
logged and skipped, and failures are counted rather than making shutdown fatal. Each entry keeps the slot's recorded
conversation scope (§5), and the save logs `reason=shutdown`.

Because an admitted save can overrun, the deadline is not a hard process-stop bound. The server has no self-exit
watchdog: the drain, the checkpoint and its summary run to completion. `systemd`'s `TimeoutStopSec` is the only hard
stop (the installed `rustingstrata.service` and `rustingstrata-qwen4.service` use 300 s); it covers the drain plus the
admission deadline plus the largest in-flight save. The drain also runs before the checkpoint deadline, so
`TimeoutStopSec` must satisfy
`TimeoutStopSec >= max_drain + deadline + largest_save_commit + expert_save (~3 s) + margin`. The drain has no fixed
limit (every request accepted before SIGTERM is answered), so measure it from your traffic. `TimeoutStopSec=60s`
assumes a short drain (~20 s), the default 30 s deadline and a 1-2 s state save; for 10 GB states, a slow disk or a
longer drain, use the formula. Too small a `TimeoutStopSec` means systemd sends `SIGKILL` mid-save: the entry may not
commit and the summary may never print. A skipped slot keeps its earlier checkpoint; a completed save is fully
recoverable.

`SIGKILL`/crash cannot be covered; the last triggered checkpoint remains the recovery point.

## 10. Save pipeline

### 10.1 Synchronous (phase 1 and the explicit v2 checkpoint)

1. The scheduler/model thread verifies the slot is idle, not partial and `n_tokens >= min`; an image prompt
   (`rope_offset != 0`) is skipped.
2. Compute the entry id and check for an existing identical entry; if present, touch `last_used_ms` and stop. If
   the history extends an archived entry by less than `--slot-archive-min-delta`, stop.
3. Reserve the shard path and stream the slot into a temp file there with the existing writer; fsync it and rename
   it over the final name.
4. `commit_save` validates the file's header, owner and token list, then enforces the budget: under pressure it
   prunes ancestors per `--slot-archive-versions`, evicts foreign-fingerprint entries before LRU entries, and
   removes the new file if it still cannot fit.
5. Insert the manifest row and rewrite `manifest.json` atomically; log
   `archive: saved slot N reason=... n=... bytes=... ms=...`.

The model thread is blocked for the disk copy, as with the explicit save. At 0.5-1 GB/s a 1 GB state costs 1-2 s;
a 10.9 GB 1M-token state costs 10-20 s. That is acceptable for an admin-style trigger but noticeable on every
conversation switch.

The explicit `POST /slots/{id}?action=checkpoint` v2 save (`save_segmented`) keeps this synchronous shape so its
response is deterministic: it writes the `STRSTATE` state file and the new segments under the archive lock. It walks
every 1024-token chunk and reuses an existing segment instead of rewriting it, so disk writes are limited to new
segment files, but the GPU copy still covers the whole history. Automatic v2 checkpoints use the background writer
instead (§10.3).

### 10.2 Dirty tracking and dedupe

- If the history is unchanged since the last checkpoint, do nothing.
- If the new history is an extension of an existing entry for the same lineage and the growth is below
  `--slot-archive-min-delta`, do nothing.
- Content-addressed entry ids make a repeated save of the same state a no-op (touch LRU, no disk write).
- A save that fails leaves the previous entry intact; the temp file is removed and v2 releases its segment refs.

### 10.3 Host staging

The GPU→host copy must stay on the model thread because the backend context is not thread-safe and the slot's
buffers are owned by `GpuModel`. The disk write does not:

1. On the model thread, copy the slot's recurrent and KV bytes into an owned host `Snapshot` (pinned memory if the
   backend supports it). This is PCIe-bound: about 0.1 s/GB at 10 GB/s.
2. Hand the `Snapshot` to a writer thread. The slot can immediately be reused; the snapshot is immutable.
3. The writer streams to disk, fsyncs, renames and updates the manifest.
4. On restore, read the file on a request/writer thread, then hand the bytes to the model thread for the H2D copy
   and state install.

**Status:** the v1 async save/restore API (`save_slot_to`/`restore_slot_from`, a four-chunk 64 MiB ring,
`save_slot_file_async_as`) is used for v1-format archive entries. The v2 path has its own bounded background
writer/reader: `start_async_segmented_save_conv` / `start_async_segmented_restore` own the disk work and take the
archive lock for their own phases, while the model thread copies one 1024-token segment at a time and yields between
copies (`Sched::yield_between` services decode steps of other held slots; it does not admit new requests or prefill). The
explicit `action=checkpoint` route remains synchronous. Request-level `saving`/`restoring` states are still not
exposed; `restoring` in the HTTP metadata is only a lease-derived approximation.

### 10.4 Failure and disk-full

- ENOSPC or another write failure: remove the temp/new file, log and skip. Phase 1 does not retry after GC; the
  next checkpoint can try again. Never fail the chat.
- Manifest write failure: the file stays on disk as an orphan; the next startup adopts or deletes it.
- A single entry larger than `budget - 1 GiB` is not archived (log once); it would evict everything and still not
  fit.
- The 1 GiB reserve (`RESERVE_BYTES`) keeps room for the temp file and the manifest below the logical budget.

## 11. Budget, GC and lineage

### 11.1 Budget

- `--slot-archive-gb N` is GiB (1 GiB = 2^30 bytes). The default is 50 GiB when the archive is enabled; 200 GiB
  is a reasonable large-server value.
- `used_bytes = sum(entry.bytes)`. The budget is logical, with 1 GiB (`RESERVE_BYTES`) kept free for the temp file
  and the manifest. The filesystem's free space is a second limit; the code relies on write/ENOSPC handling rather
  than a `statvfs` check.
- For v2, an entry's `bytes` is its state file plus the segment bytes that entry created; a segment shared with an
  older entry is not charged again. Segment space is released when its last reference goes, so `used_bytes` is a
  logical charge, not a filesystem `du`. Leave disk headroom above the budget.
- The budget includes the entry files and their segments; the manifests and temps are negligible but count in the
  reserve.

### 11.2 Eviction order

A checkpoint that would exceed `budget - 1 GiB` (`commit_save`) evicts in this order:

1. unpinned ancestors above `--slot-archive-versions`, for every lineage whose parent chain is not shared with
   another branch;
2. entries with a foreign fingerprint;
3. least recently used, oldest first.

It never evicts a pinned entry or the entry being written, and the lineage walk stops at a pinned ancestor rather
than evicting it or pruning the chain above it. Deleting a file is best-effort; if unlink fails, keep the entry and
try the next candidate, then rewrite the manifest after the batch.

`POST /slots/archive/gc` first drops unpinned entries older than `--slot-archive-ttl`, then rows whose file (or v2
segment) is missing, then, when the archive is still over the target, applies the same lineage pruning and LRU
eviction. GC has no current-fingerprint argument, so foreign-fingerprint entries are ordinary LRU candidates
there. A leased entry is skipped by GC; `DELETE` answers `409` and the caller retries. Deleting an entry releases
its segment refs, and the zero-ref segments are removed by the same GC (or at the next open).

### 11.3 Lineage caveat

A child is not a superset of the parent for **restore** purposes: the parent's KV/recurrent state is a snapshot at
an earlier position; the child cannot be rewound to the parent without a separate snapshot. Keeping only the child
is a disk/rollback trade-off:

- with `--slot-archive-versions 1`, pruning keeps the leaf and removes ancestors; smallest disk, no rollback to
  earlier points. Pruning is lazy: it runs only under budget pressure or in GC, so a parent and its continuation
  coexist while there is room;
- `--slot-archive-versions N`: keep up to N entries per lineage, pruned the same way;
- the `pinned` field protects a specific entry from GC and TTL, including lineage pruning when it is an ancestor;
  `POST /slots/archive/{id}?action=pin|unpin` sets it (admin-only, persisted in the manifest and its sidecar, so it
  also survives a manifest rebuild);
- explicit branch ids and multi-version management are still open; the pin route covers a pre-compact or branch
  point in the meantime.

If rollback matters more than disk, raise `N`; do not imply that a longer state can replace a shorter one for time
travel.

### 11.4 Sizing

With q8 KV on the 35B-A3B layout, SLOT-SAVE measures about 10.9 GB per 1M tokens, so:

| state | approximate file |
|---|---:|
| 8k tokens | ~90 MB |
| 32k tokens | ~350 MB |
| 100k tokens | ~1.1 GB |
| 256k tokens | ~2.8 GB |
| 1M tokens | ~10.9 GB |

- q8 is the KV figure. q4 halves it to ~5.8 GB/1M and q2 to ~3.9 GB/1M, with different numerics; the fixed
  ~66 MB recurrent/MTP/PLE/QSA state does not shrink with `--kv`.
- 200 GiB ≈ 18M archived tokens at q8, about 180 conversations of 100k tokens or 18 of 1M (roughly 34M/52M
  tokens at q4/q2 before the fixed state).
- The token history is 4 bytes/token (400 KB for 100k) and the recurrent state is a few MB per slot; both are small
  next to the KV.
- Lazy lineage pruning, `min-delta` and content-addressed segment sharing keep the archive close to "one latest
  snapshot per conversation" once it is under pressure, rather than one entry per switch. A shared prefix is
  written once and referenced by every entry with that prefix.

## 12. CLI and HTTP API

### 12.1 Flags

```
--slot-archive-dir DIR        enable the archive; created 0700 if missing
--slot-archive-gb N           logical budget in GiB (default 50; 1 GiB = 2^30 bytes)
--slot-archive-min-tokens N   do not archive states shorter than N (default 256)
--slot-archive-min-delta N    minimum growth since the last checkpoint (default 16384)
--slot-archive-versions N     keep N entries per lineage (default 1)
--slot-archive-ttl DURATION   expire unpinned entries idle longer than this (default 0, off)
--slot-archive-per-key-gb N   per-owner quota in GiB (default 0, off)
--slot-archive-pin-gb N       cap on pinned bytes (default 10% of the budget; 0 = no cap)
--slot-archive-on-shutdown    checkpoint every non-empty resident slot on a graceful stop (off by default)
--slot-archive-shutdown-timeout DURATION
                              deadline for the shutdown checkpoint (default 30s; at least 1s when enabled)
--slot-archive-gc-interval DURATION
                              run archive GC periodically (default 5m; 0 disables the timer)
```

`--slot-archive-min-delta` is a growth filter at checkpoint time, not a periodicity: explicit checkpoints and the
automatic divergence/eviction triggers apply it, while `--slot-archive-on-shutdown` deliberately bypasses it. See
§9.4 for the exact trigger matrix. A higher value reduces writes but can leave the newest archived prefix older,
which costs prefill on the next restore; the choice is measured by `tools/bench_archive_min_delta.sh` and the
54-cell matrix driver `tools/run_archive_min_delta_matrix.sh`.

There is no `--slot-archive-stage-mb` flag (the async ring size is fixed). The archive and `--slot-save-path` must
be different directories; the server refuses to start when they resolve to the same directory. Shard names are
server-controlled; no client-supplied filename reaches the archive.

### 12.2 Routes

All are admin-only, like `/api/load` and the explicit slot routes. Customer keys get `403`.

- `GET /slots/archive` → metadata:

  ```json
  {
    "dir": "/var/lib/strata/archive",
    "budget_bytes": 53687091200,
    "used_bytes": 12345678901,
    "pinned_bytes": 0,
    "entries": [
      {"id": "...", "owner": 7, "n_tokens": 1058, "bytes": 77379688,
       "created_ms": 1795766400000, "last_used_ms": 1795766400000,
       "pinned": false, "restoring": false, "reason": "divergence",
       "fingerprint": "...", "format": 2}
    ]
  }
  ```

  Optional `?limit=`, `?owner=` and `?fingerprint=` (hex) filter the list; no token contents and no file paths in
  the response. `format` tells v1 from v2. `restoring` is a lease-derived approximation (it can also be set by a
  lookup or save lease), not a request-level slot state.

- `DELETE /slots/archive/{id}` → `{"id": "...", "deleted": true, "freed_bytes": 77379688}`. A leased entry
  answers `409`; retry after the in-flight operation completes.
- `POST /slots/archive/{id}?action=pin|unpin` → `{"id": "...", "pinned": true}`. A pin protects the entry from
  the TTL, the budget and lineage pruning; a pin over `--slot-archive-pin-gb` answers `409`, and a missing id
  answers `404`.
- `POST /slots/archive/gc` → `{"evicted": 3, "expired": 1, "freed_bytes": 123}` (manual GC; see §11.2 for how it
  differs from the pressure path of a save).
- `POST /slots/{id}?action=checkpoint` → `{"id_slot": 0, "id": "...", "n_saved": 1058, "n_written": 77379688,
  "timings": {"save_ms": 83.7}}`. This is the explicit pre-compact/branch checkpoint; it uses the archive budget,
  not a client filename.
- The existing `POST /slots/{id}?action=save|restore|erase` keep their `--slot-save-path` semantics unchanged.

Route ordering matters: `GET /slots/archive` and the `/slots/archive/...` routes must be matched before the generic
`POST /slots/{id}` parser, otherwise `archive` fails to parse as an id.

### 12.3 Metrics and logs

Prometheus text at `/metrics`, JSON at `/api/stats` (under `archive`):

- `strata_slot_archive_entries`, `strata_slot_archive_bytes`, `strata_slot_archive_budget_bytes`,
  `strata_slot_archive_pinned_bytes`;
- `strata_slot_archive_hits_total`, `strata_slot_archive_misses_total`, `strata_slot_archive_restores_total`,
  `strata_slot_archive_evictions_total`, `strata_slot_archive_expired_total`,
  `strata_slot_archive_failures_total`.

There is no save/restore duration histogram, job/queue/staging metric or GC-reason label; the explicit checkpoint
response reports `timings.save_ms`, and the save/restore log lines report their own milliseconds.

Logs: a save line has `slot`, `reason`, `n`, `bytes` and `ms`; a restore line has `slot`, `n` and `ms`. Failures log
the reason but never the prompt text.

## 13. Single-slot and parallel

- **`--parallel N`**: `Sched` holds the archive handle. For every queued chat, before selecting a slot, look up an
  entry. Prefer an in-RAM match; else a free slot; else queue. The model thread performs the restore and prefill.
- **`--parallel 1` / direct `Runner::Gpu`**: one slot. `Runner::chat` checks the archive before
  `prefill_cached`; if the slot holds another conversation, checkpoint it, then restore the best entry if it fits.
  The server's model lock serializes this with other requests.
- **CPU / `Runner::Own`**: no GPU state to archive. The archive can still be configured and `GET /slots/archive`
  lists its metadata, but `POST /slots/{id}?action=checkpoint` answers `400` ("slot actions need a GPU model").
- **Image prompts**: v1 skips automatic archive because `rope_offset`/M-RoPE state is not a plain text prefix.
  The explicit save already supports image slots; archive support can come later with an image key.

## 14. Security and privacy

- The archive is **opt-in**. Enabling it means every checkpointed conversation's tokens and KV are written to disk.
- Files are plaintext, `0600`, in a `0700` directory. Use full-disk encryption if the host is not trusted.
- Owner-scoped by default: an entry is only matched by a request with the same API key id. The admin can list
  metadata and delete entries, but HTTP never serves file contents.
- Segments are **global within the archive directory**: two entries with the same exact prefix share KV bytes even
  if they belong to different owners. The entry rows and token lists remain owner-scoped, so the shared segment
  does not let one key restore another key's entry. There is no owner-namespaced dedup mode yet.
- A checkpoint records `saved_owner`, not the triggering request's owner (§9.5), so a cross-key eviction cannot
  re-label another key's conversation.
- Without API keys, owner 0 is shared by all requests; the archive is server-wide. Document this in HOSTING.
- `--slot-archive-gb` and `--slot-archive-min-tokens` bound disk use and the damage of a misbehaving client.
  TTL, per-key quota and pin/unpin are implemented.
- Manifest, segment ids and filenames are server-generated; no traversal surface. Deletion takes an entry id,
  never a path.
- Fingerprint checks keep a model/KV/YaRN/split change from restoring incompatible state.
- Backups: an archive is a copy of user conversations. Include it in retention/purge policy or exclude it
  deliberately, exactly as HOSTING says for explicit slot files.

## 15. Invariants

1. Never restore without an exact token-prefix match, the same fingerprint and the same owner.
2. Never touch a slot before the file's header, lengths and footer pass validation (v1), or before the state file
   and every referenced segment validate (v2).
3. Never fail an HTTP request because the archive missed, broke, is full or is unmounted.
4. Never checkpoint a busy slot, a partial state (`pos != history.len()`) or an empty slot.
5. Never evict a pinned or leased entry. A lease protects an entry between lookup and the end of its restore; the
   explicit v2 save holds the archive lock across its I/O, while the automatic one takes it only for each writer
   phase, never across a GPU copy.
6. File and manifest updates are atomic (temp + fsync + rename); a crash leaves the old entry usable.
7. A failed restore resets the target slot (existing behavior) and falls back to prefill.
8. Automatic restore never uses `force` and never takes a slot that a request holds. A non-empty free slot is
   checkpointed before the restore overwrites it; under `--kv-unified` an automatic restore requires either a pinned
   exact-scope L2 copy or a live lease on a committed exact format-2 L3 copy of each non-empty target/victim's full
   stable, unshifted saved boundary, validated before any shrink and released on every exit.
9. The archive and its segments are content-addressed; saving the same state twice does not duplicate the entry,
   and two entries with the same prefix share segment files.
10. The archive never changes the token stream or the greedy output; it only changes how much is prefilled.

## 16. Tests

### Unit (`src/slot_archive.rs`, 40 tests; `src/slot_segments.rs`, 12 tests)

- manifest round-trip and relative paths; rebuild from orphan `.slot` files; corrupt manifest moved aside and
  rebuilt; v2 rows and `STRSTATE` round-trip; segment refs reconstructed/reconciled;
- id stability/dedupe; `prepare_save` path and `min_tokens`; newest-used-first listing with a limit;
- longest exact-prefix lookup and a hash-only false candidate rejected;
- owner/fingerprint isolation; path escapes rejected; missing files or segments dropped at open;
- budget eviction and an entry that cannot fit; lazy `versions` lineage pruning; delete; GC of missing files then
  LRU; TTL, per-key quota, pin/unpin and pin cap;
- segment `put`/`get` dedupe, refcounts, parent-chain ids, corrupt/truncated rejection, temp cleanup and manifest
  rebuild;
- deleting a v2 entry releases only its own segment refs; a shared segment survives until its last entry; a
  manifest rebuild reconciles refs;
- recovery metadata: journal replay versus sidecar-backed file-only rebuild for pinned/unpinned v1 and v2 entries,
  missing and incompatible parents, corrupt/legacy sidecars, payload byte round-trip, sidecar cleanup on
  delete/GC, and a recovered pin surviving the next TTL/budget/lineage GC pass.

### GPU helpers and integration

- 9 pure `reclaim_plan` tests in `src/gpu_model.rs` (already fits, one victim, largest first, active excluded,
  cap-one excluded, target excluded, budget exhausted, exact boundary, no unified budget);
- `slot_save_as_records_explicit_owner`: `save_slot_file_as` writes the explicit owner to the header and saved
  state and restores the caller's request owner on success and failure;
- KV/recurrent segment header round-trips and rejects bad magic, versions, ranges, counts and lengths;
- async writer/reader equivalence and the 10 s shutdown drain tests.

### GPU regression

- `slot_archive_` 3/3, `slot_segment_` 2/2, the `slot_` suite (async owner/equivalence included), `unified_`,
  `prefill_cached_reuses_history` and `prefill_matches_reference`.

### E2E (`tools/test_slot_archive.sh`, 106/106 checks)

- single-slot divergence: chat A, switch to B, return to A; the divergence entry is listed and the continuation
  restores the archived prefix (`cached_tokens > 0`);
- explicit `POST /slots/0?action=checkpoint` response fields; `DELETE` removes an entry; manual GC;
- restart on the same archive directory keeps the entry and restores from disk;
- `--parallel 2`: A and B land in different slots, C evicts one conversation, the archive entry matches the
  evicted token count, and after a process restart the evicted continuation restores from disk (`cached_tokens >
  0`);
- lifecycle: TTL 1 s expires an unpinned entry; a pinned entry survives, then unpin + GC expires it; pinning a
  deleted id answers `404`; `pinned_bytes` is reported;
- no `--slot-archive-dir`: `GET /slots/archive` and `action=checkpoint` answer `501`.

### Dedup E2E (`tools/test_slot_archive_dedup.sh`, 88/88 checks)

- three conversations share a long system prompt; the archive ends with at least two format-2 entries;
- `segments.json` has a row referenced by both entries (`refs >= 2`), the unique segment count is below the sum
  of per-entry refs, every entry range is contiguous and resolves, and the stored refcount equals the number of
  referencing entries;
- both continuations return `cached_tokens > 0`; deleting the older entry leaves the shared segments and the
  survivor restores; a process restart restores again.

The E2E does not set API keys, so `403` for customer keys and cross-owner isolation are covered by the key guard
and the unit tests, not by this script. The budget/LRU behavior is covered by the unit tests, not by filling a
small archive over HTTP.

### Performance

No new benchmark numbers are claimed here. The phase-2 evaluation still needs 32k/100k/1M checkpoint and restore
timings (v1 and v2), model-thread stall, lookup cost at 1k/10k entries, manifest load, GC time, and confirmation
that the normal prefill path is unchanged when the archive is off.

## 17. Rollout

### Phase 0 — the design document

Done: matching rule, triggers, budget and owner semantics agreed.

### Phase 1 — MVP (done on `feat/slot-archive`)

- `--slot-archive-dir`, `--slot-archive-gb` (GiB), `--slot-archive-min-tokens`, `--slot-archive-min-delta`,
  `--slot-archive-versions`;
- manifest, startup load/rebuild, orphan adoption, LRU/budget GC;
- checkpoint on divergence, on automatic-restore eviction and on unified reclaim (via the planned victims of `kv_plan`);
- automatic longest-prefix restore into a free slot, owner/fingerprint gates, fallback;
- `GET /slots/archive` (with `?limit=`, `?owner=`, `?fingerprint=`), `DELETE`, `POST action=checkpoint`, metrics;
- synchronous save/restore, full snapshot, no compression;
- unit/GPU/E2E tests, docs in USAGE/HOSTING, no behavior change without the flag.

### Phase 2 — operational polish (subset done)

Detailed analysis, status and measured results: [SLOT-ARCHIVE-PHASE2.md](SLOT-ARCHIVE-PHASE2.md).

Done in the original phase-2 wave (historical):

- segment-level deduplication of shared prefixes (content-addressed KV segments, format-2 entries, v1 readable);
- entry leases/refcounts, `DELETE` 409 and GC skipping leased entries;
- TTL, per-key quota, admin pin/unpin and the pin cap;
- the split/async GPU core (`save_slot_to`/`restore_slot_from`, bounded writer/reader); v1 entries restore through
  the async reader;
- lifecycle/dedup E2E tests and docs.

Also implemented after this wave: the `manifest.log` journal, v2 rebuild after manifest loss, the opt-in shutdown
checkpoint (§9.6), and background v2 saves/restores with bounded channels and scheduler yields (§10.3).

Still open at this revision:

- request-level `saving`/`restoring` states and fuller scheduler interleaving (only decode steps of other held slots
  are serviced during a copy);
- multi-version branching and explicit branch ids;
- park/LRU eviction checkpoints; prompt-cache interaction on restart;
- dashboard/alerting beyond the existing metrics.

### Phase 3 — scale

- optional compression of the token history (KV is high-entropy; expect little; measured 6–8% on q8);
- shared archive across servers with the same fingerprint (network filesystem or object store);
- UI for browsing/deleting entries.

## 18. Open decisions

1. **Chosen: 50 GiB default.** 200 GiB is the large-server value; the flag is explicit either way.
2. **Chosen: never take a held slot and never use `force`.** A free slot's old conversation is preserved before
   the automatic restore overwrites it; under `--kv-unified`, a preserveable non-empty idle target/victim needs a
   pinned exact-scope L2 copy or (restore path only) a live lease on a committed exact format-2 L3 copy of its full
   stable unshifted saved boundary; if that proof is missing or any victim is protected the restore is skipped and
   the prompt prefills normally.
3. **Chosen: keep 1 entry per lineage by default, pruned lazily.** Raise `--slot-archive-versions` for more
   rollback points. The admin pin route is implemented.
4. **Chosen: JSON snapshot plus an append-only journal.** Structural changes are appended to `manifest.log` and
   folded into `manifest.json` on compaction; `segments.json` is a second full rewrite. SQLite at 10k+ entries
   remains open.
5. **Chosen: an optional `conversation_id` on the chat request.** It scopes archive entries and slot reuse like a
   session id (useful for listing/deletion UX and for keeping shared-prefix clients apart), but it is not required:
   token-prefix matching stays the default when the field is omitted.
6. **Chosen: opt-in shutdown checkpoint.** `--slot-archive-on-shutdown` exists but is off by default; it is
   recommended for the overnight workflow, with `--slot-archive-shutdown-timeout` (default `30s`) limiting when new
   saves start, not the total stop time (§9.6).
7. **Chosen: skip image/M-RoPE archive.** The explicit save path already handles image slots; archive support
   needs an image key.
8. **Chosen: owner-scoped entries with global segment sharing.** An owner-namespaced dedup mode could tighten
   isolation at a hit-rate cost; it is still open and not implemented.

## 19. Acceptance (phase 1 and phase-2 subset)

- With `--slot-archive-dir` and no client changes, a conversation that diverges (switch/compact) is checkpointed,
  and a later prompt that continues it is restored with only the suffix prefilled; `cached_tokens` reports the
  archived prefix.
- With `--kv-unified`, a restore grows the slot only when its plan is feasible and every non-empty target/victim is
  backed by a pinned exact-scope L2 copy or a live exact committed format-2 L3 lease of its full stable, unshifted
  saved boundary; a shorter prefix, foreign scope/conversation, foreign fingerprint, non-zero rope, shifted/windowed
  state, uncommitted spill reservation, corrupt/incomplete entry or missing proof skips the hit (not a `409`) and
  leaves capacities/history untouched. The restored slot is pinned until admission and reused.
- The archive never exceeds `--slot-archive-gb` (within one entry and the 1 GiB reserve); LRU and lineage pruning
  are tested.
- A missing/corrupt/foreign/owner-mismatched entry falls back to a normal prefill and the request succeeds.
- A checkpoint records the conversation owner, even when triggered by another key. A request's `conversation_id`
  scopes lookup, restore, RAM slot reuse and checkpoints to that conversation; without it the old prefix-only
  behavior holds and legacy unscoped entries remain usable.
- `GET /slots/archive` and `DELETE` work; customer keys get `403`; metrics expose bytes, entries, pinned bytes,
  hits, misses, restores, evictions, expiries and failures.
- Restart keeps the manifest and entries usable; a missing or corrupt manifest is rebuilt from the surviving `.slot`
  and `.state` files. A rebuilt v2 entry keeps the conversation scope recorded in its version-3 state header;
  legacy unscoped state files rebuild unscoped. A valid manifest is updated by replaying `manifest.log`.
- With `--slot-archive-on-shutdown`, a graceful stop checkpoints non-empty resident slots with `reason=shutdown`
  and keeps their conversation scope; a save already running is not interrupted by the deadline.
- Without `--slot-archive-dir`, the server behaves as before (the archive routes answer `501`).
- The slot and prefill regressions listed in §16 stay green, and the server behaves as before without
  `--slot-archive-dir`.

## 20. Compatibility with SLOT-SAVE

- Explicit `--slot-save-path` entries remain ordinary `STRATASLOT` v1 files.
- New archive entries use the format-2 layout (a `STRSTATE` state file plus `STRATSEG` segments); v1 archive
  entries remain readable and restorable.
- The explicit `--slot-save-path` routes, filename validation and response fields are untouched. A format-2
  archive entry cannot be copied into `--slot-save-path` as one file because its KV lives in segments.
- An operator can still copy a v1 archive entry into the explicit save directory and restore it by filename, or
  use the archive API; the fingerprint rules are the same.
- A future `STRATASLOT` v2 variant with a checksum or compression can be introduced behind the same manifest
  `format` field; this wave's format 2 is the segmented archive format, not a new explicit file format.
