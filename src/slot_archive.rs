//! Disk-backed archive of idle slot state (see `docs/SLOT-ARCHIVE.md`).
//!
//! This module owns the archive directory, the manifest and the prefix index. It does not touch the GPU: the
//! server asks for a path with [`Archive::prepare_save`], writes the slot with
//! `GpuModel::save_slot_file_as`, then commits the file with [`Archive::commit_save`]. A lookup returns the
//! longest entry whose token history is an exact prefix of the request; the server restores it with the existing
//! `restore_slot_file`.
//!
//! The files are ordinary `STRATASLOT` v1 slot files (see `src/slot_file.rs`); the manifest adds the index and
//! the budget. Owner is the conversation owner (`GpuModel::slot_owner`), not the request that triggered a
//! checkpoint.

use crate::gpu_model::{GpuModel, SegmentSink, SegmentSource};
use crate::slot_segments::{self, SegmentStore};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
#[cfg(test)]
use std::sync::{Condvar, TryLockError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// File name of the compacted manifest inside [`ArchiveConfig::dir`].
pub const MANIFEST: &str = "manifest.json";
/// File name of the append-only journal holding manifest mutations since the last compaction.
pub const JOURNAL: &str = "manifest.log";
/// Headroom kept free below the logical budget, so a save can always write a temp file and the manifest.
pub const RESERVE_BYTES: u64 = 1 << 30;
/// Manifest schema version written and understood by this module.
const MANIFEST_VERSION: u32 = 1;
/// Journal record schema version.
const JOURNAL_VERSION: u32 = 1;
/// Version of the optional per-entry recovery-metadata sidecar. Additive only: `STRATASLOT`/`STRSTATE`
/// payloads and `manifest.json` keep their existing formats and versions.
const RECOVERY_META_VERSION: u32 = 1;
/// Suffix of the per-entry sidecar used to recover `parent`/`pinned` after manifest loss.
const RECOVERY_META_SUFFIX: &str = ".meta.json";
/// Maximum number of pending LRU touches before they are appended to the journal.
const TOUCH_FLUSH_MAX: usize = 256;
/// Maximum interval between two forced touch flushes (60 s).
const TOUCH_FLUSH_INTERVAL_MS: u64 = 60_000;
/// Compact after this many journal records even when the journal is smaller than the snapshot.
const JOURNAL_COMPACT_RECORDS: usize = 4096;
/// Small archives compact on every structural write, so the compacted JSON stays useful to operators and
/// external tooling. Larger archives amortize the snapshot write through the journal.
const EAGER_COMPACT_ENTRIES: usize = 256;

/// Tokens per content-addressed KV segment (docs/SLOT-ARCHIVE-PHASE2.md §2.3 and §15).
pub const SEGMENT_TOKENS: usize = 1024;
/// Magic of a v2 entry state file (`STRSTATE`): the token list, segment refs and the recurrent snapshot.
pub const STATE_MAGIC: [u8; 8] = *b"STRSTATE";
/// Version of the `STRSTATE` format written by this module. Version 3 adds the optional conversation scope;
/// unscoped saves still write the legacy v2 layout, and version 1 files (no segment refs) stay readable.
pub const STATE_VERSION: u32 = 3;
/// Fixed v1 `STRSTATE` header length: magic, version, fingerprint, owner, rope offset, token count.
const STATE_V1_HEADER_LEN: u64 = 8 + 4 + 8 + 8 + 4 + 4;
/// Fixed v2 `STRSTATE` header length: the v1 fields plus the segment-ref count.
const STATE_HEADER_LEN: u64 = STATE_V1_HEADER_LEN + 4;
/// Length of the v3 conversation field: a 1-byte presence tag, a 4-byte length and the UTF-8 bytes.
const STATE_CONV_TAG_LEN: u64 = 1 + 4;
/// Wire length of one ordered segment reference: 16-byte id, start u64, end u64.
const STATE_SEGMENT_REF_LEN: u64 = 16 + 8 + 8;
/// Depth of the segmented-restore reader channel: at most this many validated payloads are staged (see
/// docs/SLOT-ARCHIVE-PHASE2.md §6).
const RESTORE_RING: usize = 4;
/// Granularity of one read call into a segment or state payload; a payload itself may be larger (the fixed
/// recurrent snapshot is about 64 MiB on the 35B test model).
const RESTORE_CHUNK: usize = 64 << 20;
/// `STRATSEG` v1 fixed header/footer lengths. Kept local to the restore reader: the format is validated here without
/// taking the archive/segment-store lock (see `slot_segments` for the authoritative writer).
const SEGMENT_HEADER_LEN: u64 = 40;
const SEGMENT_FOOTER_LEN: u64 = 16;
/// Longest accepted `STRATSEG` parent id, mirroring `slot_segments`.
const SEGMENT_MAX_PARENT_LEN: usize = 4096;
/// Sanity bound on the token list in a `STRSTATE` file (16M ids, 64 MiB), far above any `--ctx`.
const MAX_STATE_TOKENS: usize = 1 << 24;
/// Sanity bound on the segment-ref list (1M refs, 32 MiB). Real 1024-token histories use far fewer.
const MAX_STATE_SEGMENTS: usize = 1 << 20;
/// Sanity bound on a persisted conversation id. `serve.rs` has no length limit, so a corrupt length field must not
/// make the reader allocate an unbounded buffer.
const MAX_STATE_CONVERSATION_LEN: usize = 1 << 20;

/// Archive policy and location. Built from the `--slot-archive-*` flags.
#[derive(Clone, Debug)]
pub struct ArchiveConfig {
    pub dir: PathBuf,
    pub budget_bytes: u64,
    pub min_tokens: usize,
    pub min_delta: usize,
    pub versions: usize,
}

/// Deterministic latency injection at the archive I/O boundary, used only by the measurement fixtures in
/// `tests/archive_phase_bench.rs` and `src/main.rs` (`archive_commit_gap_profile`). Production code always uses
/// [`IoDelay::ZERO`], so a normal `Archive::open` has no injected sleep and no behavior change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoDelay {
    /// Added to each new KV segment write, inside the archive lock.
    pub segment_ms: u64,
    /// Added to the per-entry state-file write, inside the archive lock.
    pub state_ms: u64,
    /// Added to the journal/manifest commit, inside the archive lock.
    pub commit_ms: u64,
}

impl IoDelay {
    pub const ZERO: Self = Self { segment_ms: 0, state_ms: 0, commit_ms: 0 };

    fn apply(self, ms: u64) {
        if ms != 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    fn segment(self) { self.apply(self.segment_ms); }
    fn state(self) { self.apply(self.state_ms); }
    fn commit(self) { self.apply(self.commit_ms); }
}

/// One ordered KV segment of a v2 entry: the content-addressed segment id and the token range it covers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentRef {
    pub id: String,
    pub start: usize,
    pub end: usize,
}

/// One immutable archive entry and its manifest row.
///
/// Format 1 is a single `STRATASLOT` v1 file in [`ArchiveEntry::file`]. Format 2 is a `STRSTATE` state file in
/// [`ArchiveEntry::state_file`] plus an ordered list of content-addressed KV segments in
/// [`ArchiveEntry::segments`]; `file` points at the same state file so a v1-only reader still has a path, but it is
/// not a `STRATASLOT` file and must only be restored with [`Archive::restore_segmented`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveEntry {
    /// Stable content identity; also the dedupe key.
    pub id: String,
    /// Absolute path to the `.slot` file (v1) or to the `.state` file (v2). Never accepted from a client.
    pub file: PathBuf,
    /// v2 only: the `STRSTATE` file holding the token list and the recurrent snapshot.
    pub state_file: Option<PathBuf>,
    /// v2 only: the ordered KV segments, covering `[0, n_tokens)` contiguously.
    pub segments: Vec<SegmentRef>,
    /// Apparent file size, used for the logical budget.
    pub bytes: u64,
    /// Number of tokens in the saved history (also the number of restored KV rows).
    pub n_tokens: usize,
    /// Conversation owner (API key id), not the owner of the request that triggered the checkpoint.
    pub owner: u64,
    /// Optional conversation id. `None` is the legacy/unscoped bucket: it only matches lookups that also pass
    /// `None`, so two conversations sharing an API key cannot reuse each other's archived history.
    #[serde(default)]
    pub conversation: Option<String>,
    /// Stable model/KV/YaRN/split fingerprint from `GpuModel::slot_fingerprint`.
    pub fingerprint: u64,
    /// 64-bit hash of the full token history; a candidate filter, never the final proof.
    pub prefix_hash: u64,
    pub created_ms: u64,
    pub last_used_ms: u64,
    /// Longest entry whose history is a prefix of this one, when known.
    pub parent: Option<String>,
    /// Admin protection from GC.
    pub pinned: bool,
    /// `divergence`, `evict`, `checkpoint`, ...; for logs and diagnostics.
    pub reason: String,
    /// `STRATASLOT` version (1) or the segmented entry version (2).
    pub format: u32,
}

/// Aggregate counters for `/metrics` and `/api/stats`.
#[derive(Clone, Debug, Default)]
pub struct ArchiveStats {
    pub entries: usize,
    pub bytes: u64,
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub restores: u64,
    pub evictions: u64,
    /// Entries removed by the TTL policy (also counted in `evictions`).
    pub expired: u64,
    pub failures: u64,
}

/// What [`Archive::gc`] removed.
#[derive(Clone, Debug, Default)]
pub struct GcReport {
    pub evicted: usize,
    /// Entries removed by the TTL policy (a subset of `evicted`).
    pub expired: usize,
    pub freed_bytes: u64,
}

/// Result of [`Archive::prepare_save`] / [`Archive::prepare_save_conv`].
pub enum SaveSlot {
    /// An entry with the same content already exists; touch it and skip the GPU copy.
    Existing(ArchiveEntry),
    /// A new entry: write it to `path`, then call [`Archive::commit_save_conv`] with `id`, `path` and the
    /// returned `conversation` (pass `None` to [`Archive::commit_save`] instead).
    New { id: String, path: PathBuf, conversation: Option<String> },
}

impl SaveSlot {
    /// The conversation this save belongs to, for both new and reusable slots.
    pub fn conversation(&self) -> Option<&str> {
        match self {
            SaveSlot::Existing(entry) => entry.conversation.as_deref(),
            SaveSlot::New { conversation, .. } => conversation.as_deref(),
        }
    }
}

/// The archive: directory, manifest, prefix index and budget.
pub struct Archive {
    cfg: ArchiveConfig,
    entries: BTreeMap<String, ArchiveEntry>,
    /// Content-addressed KV segments shared by v2 entries; `<dir>/segments.json` + `<dir>/segments/`.
    segments: SegmentStore,
    stats: ArchiveStats,
    /// Transient in-flight references, keyed by entry id. Shared with [`Lease`] guards so a guard can release
    /// the lease after the `Archive` borrow has ended.
    leases: Arc<Mutex<BTreeMap<String, usize>>>,
    /// Lifecycle policy; all zero means off. Set with [`Archive::set_policy`], not persisted in the manifest.
    ttl_ms: u64,
    per_key_bytes: u64,
    pin_bytes: u64,
    /// LRU touches not yet appended to the journal. `touch` only updates memory and this map; the update is
    /// durable after [`Archive::flush`] (also called from `gc`, the next compaction and `Drop`).
    pending_touches: BTreeMap<String, u64>,
    /// Bytes and records currently in `manifest.log`, used to decide when to compact.
    journal_bytes: u64,
    journal_records: usize,
    /// Size of the last compacted snapshot, the amortization target for journal compaction.
    manifest_bytes: u64,
    /// When the pending touches were last flushed.
    last_touch_flush_ms: u64,
    /// In-flight asynchronous spill reservations, keyed by entry id. Each one protects its id from GC/DELETE
    /// and reserves its logical byte upper bound against competing saves; released on commit, abort and drop.
    spill_reservations: BTreeMap<String, SpillReservation>,
    /// Test-only deterministic I/O latency; `IoDelay::ZERO` for every production archive.
    io_delay: IoDelay,
    /// Test-only barrier inside the commit, armed by the deferred-finish visibility test. `None` for every
    /// production archive and every other test, so the commit path is unaffected outside that one test.
    #[cfg(test)]
    commit_gate: Option<Arc<CommitGate>>,
}

/// Test-only barrier inside the v2 commit. It pauses the writer after the in-memory row is staged but before the
/// journal is appended and synced, so a test can probe the reader-visible durability boundary without a sleep.
/// The type does not exist in non-test builds.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct CommitGate {
    state: Mutex<CommitGateState>,
    cv: Condvar,
}

#[cfg(test)]
#[derive(Default)]
struct CommitGateState {
    arrived: bool,
    released: bool,
}

#[cfg(test)]
impl CommitGate {
    /// Writer side: announce that the row is staged and block until the test releases the gate.
    fn arrive_and_wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.arrived = true;
        self.cv.notify_all();
        while !state.released {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Test side: block until the writer is paused at the gate. The deadline is only a liveness guard against a
    /// hang; no visibility assertion depends on elapsed time.
    fn wait_until_arrived(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(10);
        while !state.arrived {
            let (next, timeout) = self
                .cv
                .wait_timeout(state, deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|e| e.into_inner());
            state = next;
            if timeout.timed_out() {
                panic!("writer did not reach the pre-durability commit gate");
            }
        }
    }

    /// Test side: let the writer proceed with the durable commit.
    fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.released = true;
        self.cv.notify_all();
    }
}

/// Releases a [`CommitGate`] on drop, so a panicking assertion while the writer is paused cannot strand it.
#[cfg(test)]
pub(crate) struct CommitGateRelease<'a>(Option<&'a CommitGate>);

#[cfg(test)]
impl<'a> CommitGateRelease<'a> {
    fn new(gate: &'a CommitGate) -> Self {
        Self(Some(gate))
    }

    fn release(mut self) {
        if let Some(gate) = self.0.take() {
            gate.release();
        }
    }
}

#[cfg(test)]
impl Drop for CommitGateRelease<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0.take() {
            gate.release();
        }
    }
}

/// A transient reference to an archive entry, held while a restore or save is in flight.
///
/// [`Archive::delete`] refuses to remove a leased entry and [`Archive::gc`] skips it, so the file cannot
/// disappear between [`Archive::lookup_leased`] and the restore that reads it. Dropping the guard releases the
/// lease; a guard whose entry has already disappeared is harmless.
#[must_use = "the lease is released when the guard is dropped"]
pub struct Lease {
    id: String,
    leases: Arc<Mutex<BTreeMap<String, usize>>>,
}

impl Lease {
    /// The id of the leased entry.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether this guard's lease is still registered in its archive's lease table. A live guard always reports
    /// `true`; dropping it releases the count, so a stale/reconstructed reference reports `false`.
    pub fn is_live(&self) -> bool {
        self.leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&self.id)
            .copied()
            .unwrap_or(0)
            > 0
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // A poisoned lock only happens after a panic while the table was locked; Drop cannot panic, so recover
        // the guard and still release the lease.
        let mut table = self
            .leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(count) = table.get_mut(&self.id) else {
            // The entry disappeared while leased (or the lease was never registered): nothing to do.
            return;
        };
        *count = count.saturating_sub(1);
        if *count == 0 {
            table.remove(&self.id);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Admission policy shared by the single-slot and parallel restore paths
// ---------------------------------------------------------------------------------------------------------

/// Longest prefix of `tokens[..keep]` that a slot's resident state can actually reuse. `saved` is the in-scope
/// saved prefix; `live` is the in-scope `slot_live_match`, which already applies the model's rewind/snapshot
/// bounds. `full` is the raw resident history length and `full_cursor` says the sequence is unshifted and at its
/// end. A full, internally intact history that diverges from the new prompt is only reusable up to `live`:
/// treating `full` as the score is what lets a shorter exact disk hit be skipped (#46).
pub fn resident_reusable_prefix(saved: usize, live: usize, full: usize, full_cursor: bool) -> usize {
    debug_assert!(full >= live, "a reusable prefix cannot exceed the resident history");
    let _ = full_cursor; // an intact cursor is not evidence that the prompt matches the resident tail
    saved.max(live)
}

/// Whether a leased exact disk hit of `hit` tokens should be restored rather than reusing RAM. `keep` is the
/// prompt prefix length; a hit that does not fit in it is refused. Ties prefer RAM.
pub fn disk_hit_beats_resident(ram: usize, hit: usize, keep: usize) -> bool {
    hit <= keep && hit > ram
}

// ---------------------------------------------------------------------------------------------------------
// Asynchronous segmented restore: plan under a short lock, read on a worker, install on the model thread
// ---------------------------------------------------------------------------------------------------------

/// One ordered KV segment of a [`SegmentedRestorePlan`].
#[derive(Clone, Debug)]
pub struct SegmentedRestoreSegment {
    /// Content-addressed segment id (also used to validate the parent chain).
    pub id: String,
    /// First token position covered by this segment.
    pub start: usize,
    /// One past the last token position covered by this segment.
    pub end: usize,
    /// Absolute path of the `STRATSEG` file.
    pub path: PathBuf,
}

/// Everything a v2 restore needs to address the state file and the segment files, captured under a short archive
/// lock. It contains no payload bytes: the reader thread opens and validates the files.
#[derive(Clone, Debug)]
pub struct SegmentedRestorePlan {
    pub entry_id: String,
    pub owner: u64,
    pub fingerprint: u64,
    /// Exact token history, from the `STRSTATE` header; also the install length.
    pub tokens: Vec<u32>,
    /// Conversation scope validated against the state header; the model bridge needs it to install the history.
    pub conversation: Option<String>,
    pub rope_offset: i32,
    /// The `STRSTATE` file (token list plus the `STRRSEG` recurrent payload).
    pub state_path: PathBuf,
    /// Ordered KV segments, a contiguous cover of `[0, tokens.len())`.
    pub segments: Vec<SegmentedRestoreSegment>,
}

// Test-only per-thread counter of validated plan builds. It lives in debug/test builds so a setup seam can prove
// one plan serves a whole async restore; release binaries compile none of it and pay no runtime cost.
#[cfg(debug_assertions)]
thread_local! {
    static SEGMENTED_PLAN_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reset the test-only per-thread plan-build counter (a no-op in release builds).
pub fn reset_segmented_plan_build_count() {
    #[cfg(debug_assertions)]
    SEGMENTED_PLAN_BUILDS.with(|c| c.set(0));
}

/// Number of validated plans built on this thread since the last reset (0 in release builds).
pub fn segmented_plan_build_count() -> usize {
    #[cfg(debug_assertions)]
    {
        SEGMENTED_PLAN_BUILDS.with(std::cell::Cell::get)
    }
    #[cfg(not(debug_assertions))]
    {
        0
    }
}

/// One message from the restore reader thread. Payloads are complete validated `STRKVSEG`/`STRRSEG` streams; the
/// bounded channel is what limits how many are staged ahead of the model thread.
enum RestoreMsg {
    Segment { start: usize, end: usize, payload: Vec<u8> },
    State { payload: Vec<u8> },
}

/// The model-side end of the bounded restore channel: a [`SegmentSource`] over validated payloads.
///
/// The reader sends exactly the plan's segments in order, then the recurrent state. No archive lock is involved here,
/// and dropping this source aborts the reader (its next send fails) without leaving a temp file or partial entry.
pub struct ChannelSegmentSource {
    rx: Receiver<Result<RestoreMsg>>,
    expected_segments: usize,
    segments_seen: usize,
    state_seen: bool,
    error: Option<String>,
}

impl ChannelSegmentSource {
    fn recv(&mut self, what: &str) -> Result<RestoreMsg> {
        if let Some(error) = &self.error {
            bail!("segmented restore reader failed: {error}");
        }
        match self.rx.recv() {
            Ok(Ok(msg)) => Ok(msg),
            Ok(Err(err)) => {
                let message = format!("{err:#}");
                self.error = Some(message.clone());
                bail!("segmented restore reader failed while sending {what}: {message}");
            }
            Err(_) => {
                let message = format!("segmented restore reader ended before {what}");
                self.error = Some(message.clone());
                bail!("{message}");
            }
        }
    }
}

impl SegmentSource for ChannelSegmentSource {
    fn next(&mut self) -> Result<Option<(usize, usize, Vec<u8>)>> {
        if self.segments_seen >= self.expected_segments {
            return Ok(None);
        }
        match self.recv("a KV segment")? {
            RestoreMsg::Segment { start, end, payload } => {
                self.segments_seen += 1;
                Ok(Some((start, end, payload)))
            }
            RestoreMsg::State { .. } => {
                bail!(
                    "segmented restore sent the recurrent state after {} of {} KV segments",
                    self.segments_seen,
                    self.expected_segments
                )
            }
        }
    }

    fn state(&mut self) -> Result<Vec<u8>> {
        if self.state_seen {
            bail!("segmented restore requested the recurrent state twice");
        }
        if self.segments_seen != self.expected_segments {
            bail!(
                "segmented restore requested the recurrent state after {} of {} KV segments",
                self.segments_seen,
                self.expected_segments
            );
        }
        match self.recv("the recurrent state")? {
            RestoreMsg::State { payload } => {
                self.state_seen = true;
                Ok(payload)
            }
            RestoreMsg::Segment { start, end, .. } => {
                bail!("segmented restore sent an extra KV segment [{start}, {end}) after the plan")
            }
        }
    }
}

/// Handle for an in-flight segmented restore reader. The entry lease (when any) is held here so the files cannot be
/// deleted by `DELETE`/GC until the install has finished and the handle is joined or dropped.
pub struct AsyncSegmentedRestore {
    handle: Option<JoinHandle<Result<()>>>,
    _lease: Option<Lease>,
}

impl AsyncSegmentedRestore {
    /// Wait for the reader thread and expose any read/validation error it hit. Call this after the source has been
    /// consumed by [`GpuModel::restore_segmented_from`]; joining while the source still exists but is not consumed can
    /// wait for the model thread to drain the bounded channel.
    pub fn join(mut self) -> Result<()> {
        let Some(handle) = self.handle.take() else {
            bail!("segmented restore already joined");
        };
        match handle.join() {
            Ok(result) => result,
            Err(_) => bail!("segmented restore reader thread panicked"),
        }
    }
}

/// Build the immutable restore plan once under a short archive lock, then spawn a reader thread that owns the file
/// handles. The same `Arc<SegmentedRestorePlan>` is returned to the caller (for the model-side install metadata) and
/// moved into the reader, so no second validation pass is needed. The model thread installs payloads from the
/// returned [`ChannelSegmentSource`]; the archive mutex is not held during any disk read or host→GPU copy.
pub fn start_async_segmented_restore(
    archive: Arc<Mutex<Archive>>,
    entry: ArchiveEntry,
    lease: Option<Lease>,
) -> Result<(Arc<SegmentedRestorePlan>, ChannelSegmentSource, AsyncSegmentedRestore)> {
    let plan = Arc::new({
        let guard = archive.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.segmented_restore_plan(&entry)?
    });
    let expected_segments = plan.segments.len();
    let (tx, rx) = sync_channel::<Result<RestoreMsg>>(RESTORE_RING);
    let reader_plan = Arc::clone(&plan);
    let handle = std::thread::Builder::new()
        .name("slot-archive-restore".to_string())
        .spawn(move || restore_reader_thread(reader_plan, tx))
        .context("spawning the segmented restore reader")?;
    let source = ChannelSegmentSource {
        rx,
        expected_segments,
        segments_seen: 0,
        state_seen: false,
        error: None,
    };
    Ok((plan, source, AsyncSegmentedRestore { handle: Some(handle), _lease: lease }))
}

/// The reader thread body. A read/validation error is sent through the channel (so the model thread sees it at the
/// point it expected data) and returned so [`AsyncSegmentedRestore::join`] reports it too. A dropped receiver is a
/// clean abort: no error is surfaced and the thread exits without touching the archive.
fn restore_reader_thread(plan: Arc<SegmentedRestorePlan>, tx: SyncSender<Result<RestoreMsg>>) -> Result<()> {
    match read_restore_stream(&plan, &tx) {
        Ok(()) => Ok(()),
        Err(err) => {
            if send_restore(&tx, Err(anyhow!("{err:#}"))) {
                Err(err)
            } else {
                Ok(())
            }
        }
    }
}

/// Open and validate every segment file and the state file in plan order, sending one payload per message. Returns
/// `Ok(())` when the whole stream was sent; a send failure (receiver dropped) also ends cleanly.
fn read_restore_stream(
    plan: &SegmentedRestorePlan,
    tx: &SyncSender<Result<RestoreMsg>>,
) -> Result<()> {
    let mut parent: Option<String> = None;
    for segment in &plan.segments {
        let expected_tokens = &plan.tokens[segment.start..segment.end];
        let payload = read_segment_payload(
            &segment.path,
            plan.fingerprint,
            parent.as_deref(),
            expected_tokens,
            &segment.id,
        )
        .with_context(|| {
            format!("reading segment {} at [{}, {}) of {}", segment.id, segment.start, segment.end, plan.entry_id)
        })?;
        if !send_restore(
            tx,
            Ok(RestoreMsg::Segment { start: segment.start, end: segment.end, payload }),
        ) {
            return Ok(());
        }
        parent = Some(segment.id.clone());
    }

    let (header, state_segments, tokens, payload) = read_state_file(&plan.state_path)
        .with_context(|| format!("reading the state file of {}", plan.entry_id))?;
    if header.fingerprint != plan.fingerprint {
        bail!(
            "state file fingerprint {:016x} does not match the plan {:016x}",
            header.fingerprint,
            plan.fingerprint
        );
    }
    if header.owner != plan.owner {
        bail!("state file owner {} does not match the plan {}", header.owner, plan.owner);
    }
    if header.rope_offset != plan.rope_offset {
        bail!(
            "state file rope offset {} does not match the plan {}",
            header.rope_offset,
            plan.rope_offset
        );
    }
    if header.n_tokens != plan.tokens.len() || tokens != plan.tokens {
        bail!(
            "state file token history ({} tokens) does not match the plan ({} tokens)",
            tokens.len(),
            plan.tokens.len()
        );
    }
    // A legacy v1 state file has no refs and relies on the manifest row; the plan already validated that row.
    if !state_segments.is_empty() {
        if state_segments.len() != plan.segments.len() {
            bail!(
                "state file has {} segment refs, the plan has {}",
                state_segments.len(),
                plan.segments.len()
            );
        }
        for (found, planned) in state_segments.iter().zip(&plan.segments) {
            if found.id != planned.id || found.start != planned.start || found.end != planned.end {
                bail!("state file segment {:?} does not match the plan", found.id);
            }
        }
    }
    if !send_restore(tx, Ok(RestoreMsg::State { payload })) {
        return Ok(());
    }
    Ok(())
}

fn send_restore(tx: &SyncSender<Result<RestoreMsg>>, msg: Result<RestoreMsg>) -> bool {
    tx.send(msg).is_ok()
}

/// Read a segment payload on the reader thread, validating the complete `STRATSEG` v1 framing (magic, version, flags,
/// length, parent, token range, content-addressed id and footer). This mirrors the writer in `slot_segments` and never
/// takes the segment-store lock.
fn read_segment_payload(
    path: &Path,
    fingerprint: u64,
    parent: Option<&str>,
    tokens: &[u32],
    id: &str,
) -> Result<Vec<u8>> {
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = file.metadata().with_context(|| format!("stat {}", path.display()))?;
    ensure_regular(&meta, path)?;

    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).with_context(|| format!("reading the segment magic of {}", path.display()))?;
    if magic != slot_segments::MAGIC {
        bail!("bad segment magic {magic:02x?} in {}", path.display());
    }
    let version = crate::slot_file::read_u32(&mut r).context("reading the segment version")?;
    if version != slot_segments::VERSION {
        bail!("unsupported segment version {version} in {}", path.display());
    }
    let flags = crate::slot_file::read_u32(&mut r).context("reading the segment flags")?;
    if flags != 0 {
        bail!("unknown segment flags {flags:#x} in {}", path.display());
    }
    let stored_fingerprint = crate::slot_file::read_u64(&mut r).context("reading the segment fingerprint")?;
    if stored_fingerprint != fingerprint {
        bail!(
            "segment {} fingerprint {:016x} does not match the plan {:016x}",
            path.display(),
            stored_fingerprint,
            fingerprint
        );
    }
    let n_tokens = crate::slot_file::read_u32(&mut r)? as usize;
    if n_tokens == 0 || n_tokens > slot_segments::MAX_TOKENS {
        bail!("segment {} has {n_tokens} tokens, outside 1..={}", path.display(), slot_segments::MAX_TOKENS);
    }
    let parent_len = crate::slot_file::read_u32(&mut r)? as usize;
    if parent_len > SEGMENT_MAX_PARENT_LEN {
        bail!(
            "segment {} parent id is {parent_len} bytes, the limit is {SEGMENT_MAX_PARENT_LEN}",
            path.display()
        );
    }
    let payload_len = crate::slot_file::read_u64(&mut r).context("reading the segment payload length")?;
    if payload_len == 0 || payload_len > slot_segments::MAX_PAYLOAD_BYTES as u64 {
        bail!(
            "segment {} has a {payload_len}-byte payload, outside 1..={}",
            path.display(),
            slot_segments::MAX_PAYLOAD_BYTES
        );
    }
    let total = SEGMENT_HEADER_LEN
        .checked_add(parent_len as u64)
        .and_then(|n| n.checked_add(4 * n_tokens as u64))
        .and_then(|n| n.checked_add(payload_len))
        .and_then(|n| n.checked_add(SEGMENT_FOOTER_LEN))
        .context("segment length overflow")?;
    if meta.len() != total {
        bail!("segment file {} is {} bytes, the header describes {total}", path.display(), meta.len());
    }

    let stored_parent = if parent_len == 0 {
        None
    } else {
        let mut buf = vec![0u8; parent_len];
        r.read_exact(&mut buf).context("reading the segment parent id")?;
        let parent = String::from_utf8(buf).context("segment parent id is not UTF-8")?;
        if !valid_segment_id(&parent) {
            bail!("invalid parent segment id {parent:?} in {}", path.display());
        }
        Some(parent)
    };
    if stored_parent.as_deref() != parent {
        bail!(
            "segment {} parent {:?} does not match the planned {:?}",
            path.display(),
            stored_parent,
            parent
        );
    }
    let mut saved_tokens = Vec::with_capacity(n_tokens);
    for index in 0..n_tokens {
        saved_tokens
            .push(crate::slot_file::read_u32(&mut r).with_context(|| {
                format!("reading segment token {index} of {n_tokens} from {}", path.display())
            })?);
    }
    if saved_tokens != tokens {
        bail!("segment {} does not contain the planned token range", path.display());
    }
    let computed = slot_segments::segment_id(fingerprint, parent, tokens);
    if computed != id {
        bail!("segment {} contains segment {computed}, not {id}", path.display());
    }

    let payload = read_chunked(&mut r, payload_len, path)?;
    let mut footer = [0u8; SEGMENT_FOOTER_LEN as usize];
    r.read_exact(&mut footer).with_context(|| format!("reading the footer of {}", path.display()))?;
    let mut footer_magic = [0u8; 8];
    footer_magic.copy_from_slice(&footer[..8]);
    if footer_magic != slot_segments::FOOTER_MAGIC {
        bail!("bad segment footer magic {footer_magic:02x?} in {}", path.display());
    }
    let stored = u64::from_le_bytes(footer[8..16].try_into().expect("8 bytes"));
    let expected = total - SEGMENT_FOOTER_LEN;
    if stored != expected {
        bail!(
            "segment {} footer length {stored} does not match the {expected} bytes before it",
            path.display()
        );
    }
    Ok(payload)
}

/// Read exactly `len` bytes, in at most [`RESTORE_CHUNK`]-sized calls. The full payload is assembled for the model
/// thread; the bounded channel limits how many assembled payloads are staged.
fn read_chunked<R: Read>(r: &mut R, len: u64, path: &Path) -> Result<Vec<u8>> {
    let len = usize::try_from(len).context("segment payload does not fit in memory")?;
    let mut out = vec![0u8; len];
    let mut done = 0usize;
    while done < len {
        let n = (len - done).min(RESTORE_CHUNK);
        r.read_exact(&mut out[done..done + n])
            .with_context(|| format!("reading {} bytes of {}", n, path.display()))?;
        done += n;
    }
    Ok(out)
}

/// A v2 segmented save in progress, created by [`Archive::begin_segmented`].
///
/// The phases are split so a writer thread can perform the disk work while the model thread only copies payloads:
///
/// 1. [`Archive::begin_segmented`] validates the history, resolves the entry id and (when the same content is
///    already archived) touches the reusable entry.
/// 2. [`Archive::put_segment`] stores each 1024-token KV segment and takes its reference.
/// 3. [`Archive::put_state`] writes the `STRSTATE` file with the ordered refs and the recurrent snapshot.
/// 4. [`Archive::finish_segmented`] applies the budget/lineage policy and commits the manifest row.
///
/// The type deliberately holds no GPU or file handle: it is the archive-side state of one save. Dropping an
/// unfinished save does not clean up by itself (there is no archive borrow in `Drop`); call
/// [`Archive::abort_segmented`], which releases the refs taken so far and removes the state file. Both
/// [`Archive::save_segmented`] and the async writer do this on every error.
pub struct SegmentedSave {
    id: String,
    tokens: Vec<u32>,
    owner: u64,
    /// The conversation scope of this save. Snapshotted here so the state file, the manifest row and the lineage
    /// all agree even if the caller's scope changes between the phases.
    conversation: Option<String>,
    fingerprint: u64,
    prefix_hash: u64,
    rope_offset: i32,
    reason: String,
    refs: Vec<SegmentRef>,
    /// Segment ids this save took a reference on, released by `abort_segmented`.
    taken: Vec<String>,
    /// Bytes of segment files this save created (existing segments are shared, not charged again).
    new_bytes: u64,
    /// The last segment id, the parent of the next `put_segment`.
    parent: Option<String>,
    /// Tokens covered by `put_segment` so far; also proves the chain is contiguous.
    next_start: usize,
    /// Same content already archived: the save only touches that entry and does no file writes.
    reusable: Option<ArchiveEntry>,
    /// A valid same-id v1 checkpoint held back from removal until this v2 save commits. `abort_segmented` restores
    /// it; a successful commit removes only its `.slot` file (the v2 Add record supersedes the old manifest row).
    replaced_v1: Option<ArchiveEntry>,
    state_path: Option<PathBuf>,
    /// True when this save holds a spill-side reservation (`begin_spill_segmented_conv`). Its commit checks
    /// proven headroom without evicting archive rows and must fit the reserved byte upper bound.
    spill_reserved: bool,
    finished: bool,
    aborted: bool,
}

/// An in-flight spill-side archive reservation: the target entry id and its reserved logical-byte upper bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillReservation {
    pub id: String,
    pub owner: u64,
    pub bytes: u64,
}

impl SegmentedSave {
    /// The stable content id this save will use (also the id of a reusable entry).
    pub fn id(&self) -> &str { &self.id }
    /// Number of tokens in the full history.
    pub fn n_tokens(&self) -> usize { self.tokens.len() }
    /// Whether [`Archive::begin_segmented`] found a complete, reusable entry (the save becomes a touch).
    pub fn is_reusable(&self) -> bool { self.reusable.is_some() }
    /// The last segment id, which is the parent of the next segment.
    pub fn parent(&self) -> Option<&str> { self.parent.as_deref() }
}

impl Archive {
    /// Open (or create) `cfg.dir`, load `manifest.json`, replay `manifest.log`, and rebuild the index from the
    /// shard files when the compacted manifest is missing or corrupt. Creates the directory with mode 0700 on Unix
    /// when it does not exist.
    ///
    /// Recovery order:
    /// 1. a valid compacted manifest is loaded, then the journal is replayed over it (a truncated last record is
    ///    ignored and the journal is compacted);
    /// 2. a missing/corrupt manifest is rebuilt from the surviving v1 `.slot` files and v2 `.state` files, using
    ///    `segments.json` (itself rebuilt from `.seg` files) to validate every v2 segment reference. The journal is
    ///    discarded in this case because the files, not the lost snapshot, are the source of truth. Entry `pinned`
    ///    and `parent` are recovered from the optional per-entry `.meta.json` sidecar; without one the documented
    ///    safe defaults (unpinned, no parent, mtime-based times, `reason: recovered`) apply.
    ///
    /// With a valid manifest the resolved rows are authoritative: per-entry sidecars are backfilled/healed from
    /// them so a later manifest loss stays recoverable, and orphan sidecars are removed.
    pub fn open(cfg: ArchiveConfig) -> Result<Self> {
        Self::open_with_io_delay(cfg, IoDelay::ZERO)
    }

    /// Open an archive with deterministic latency injected at the I/O boundary. This is a measurement fixture
    /// hook: production code only calls [`Archive::open`], which passes [`IoDelay::ZERO`] and is unchanged.
    pub fn open_with_io_delay(cfg: ArchiveConfig, io_delay: IoDelay) -> Result<Self> {
        let mut cfg = cfg;
        if !cfg.dir.is_absolute() {
            cfg.dir = std::env::current_dir()
                .context("resolving the relative slot archive directory")?
                .join(&cfg.dir);
        }
        ensure_dir(&cfg.dir)?;
        remove_stale_temps(&cfg.dir);

        // The segment store is needed to validate rebuilt v2 entries, so open it first. Its own manifest is
        // likewise loaded or rebuilt from the `.seg` files.
        let mut segments = SegmentStore::open(cfg.dir.clone())?;

        let manifest = cfg.dir.join(MANIFEST);
        let mut journal_bytes = 0u64;
        let mut journal_records = 0usize;
        let mut journal_repaired = false;
        let (mut entries, rebuilt) = match load_manifest(&cfg.dir) {
            Ok(entries) => {
                let (records, repaired, bytes, count) = load_journal(&cfg.dir)?;
                journal_bytes = bytes;
                journal_records = count;
                journal_repaired = repaired;
                let mut entries = entries;
                for record in records {
                    if let Err(err) = apply_journal(&cfg.dir, &mut entries, record) {
                        crate::say!("slot archive: ignoring a bad manifest journal record: {err:#}");
                        journal_repaired = true;
                    }
                }
                (entries, false)
            }
            Err(err) if slot_segments::classify_segment_read(&err).is_io() => {
                // An operational manifest read/validation error is not a corrupt manifest: do not move it aside
                // or rebuild, because a rebuild could omit entries whose read was inconclusive.
                return Err(err).context("reading the archive manifest; retry startup");
            }
            Err(err) => {
                if manifest.exists() {
                    let bad = cfg.dir.join(format!("{MANIFEST}.bad.{}", now_ms()));
                    match fs::rename(&manifest, &bad) {
                        Ok(()) => crate::say!(
                            "slot archive: {err:#}; moved the manifest to {} and rebuilding",
                            bad.display()
                        ),
                        Err(rename_err) => crate::say!(
                            "slot archive: {err:#}; could not move the manifest aside: {rename_err:#}; rebuilding"
                        ),
                    }
                } else {
                    crate::say!("slot archive: {err:#}; rebuilding the manifest from the archive files");
                }
                // The compacted manifest is the base of the journal; without it the journal cannot be replayed
                // safely, and the surviving files are authoritative.
                discard_journal(&cfg.dir, "the compacted manifest is unusable");
                (rebuild_manifest(&cfg.dir, &segments)?, true)
            }
        };

        // Startup validation: stat every file and compare the header with the manifest row. Missing or
        // inconsistent entries are dropped (the file, if any, stays on disk for a later rebuild). A v2 entry is
        // dropped when its state file or any referenced segment is missing/inconsistent.
        let mut changed = rebuilt || journal_repaired;
        let ids: Vec<String> = entries.keys().cloned().collect();
        for id in ids {
            let entry = entries[&id].clone();
            if let Err(err) = validate_entry(&entry, &segments) {
                if slot_segments::classify_segment_read(&err).is_io() {
                    // An inconclusive read must not publish an index that omitted this entry: fail so startup is
                    // retried with the row and its segment bytes still on disk.
                    return Err(err).with_context(|| format!("validating archive entry {id}; retry startup"));
                }
                crate::say!("slot archive: dropping {id}: {err:#}");
                entries.remove(&id);
                changed = true;
            }
        }

        // Recovery metadata is refreshed from the authoritative rows: journal replay keeps the snapshot's
        // parent/pin values, and a file-only rebuild keeps the validated values read from the sidecars. Missing
        // sidecars are backfilled and stale ones healed, so a later manifest loss is still recoverable.
        reconcile_recovery_metadata(&cfg.dir, &entries)?;

        // The surviving v2 entries are the source of truth for segment refcounts: a rebuilt manifest adopts orphan
        // files with `refs = 1`, and a dropped entry may have released or lost references. Reconciling makes a
        // shared segment survive the deletion of one of its entries.
        let mut refs: BTreeMap<String, u64> = BTreeMap::new();
        for entry in entries.values().filter(|entry| entry.format == 2) {
            for segment in &entry.segments {
                *refs.entry(segment.id.clone()).or_insert(0) += 1;
            }
        }
        if let Err(err) = segments.sync_refs(&refs) {
            crate::say!("slot archive: segment refcount reconciliation failed: {err:#}");
        }
        // Orphan segment files from a crashed save or a dropped entry are not referenced by any valid entry.
        if let Err(err) = segments.gc() {
            crate::say!("slot archive: segment cleanup at open failed: {err:#}");
        }

        let manifest_bytes = fs::metadata(&manifest).map(|meta| meta.len()).unwrap_or(0);
        let mut archive = Archive {
            cfg,
            entries,
            segments,
            stats: ArchiveStats::default(),
            leases: Arc::new(Mutex::new(BTreeMap::new())),
            ttl_ms: 0,
            per_key_bytes: 0,
            pin_bytes: 0,
            pending_touches: BTreeMap::new(),
            journal_bytes,
            journal_records,
            manifest_bytes,
            last_touch_flush_ms: now_ms(),
            spill_reservations: BTreeMap::new(),
            io_delay,
            #[cfg(test)]
            commit_gate: None,
        };
        if changed {
            archive.compact()?;
        }
        Ok(archive)
    }

    pub fn config(&self) -> &ArchiveConfig {
        &self.cfg
    }

    /// Arm the test-only pre-durability barrier. Only the deferred-finish visibility test calls this.
    #[cfg(test)]
    pub(crate) fn arm_commit_gate(&mut self, gate: Arc<CommitGate>) {
        self.commit_gate = Some(gate);
    }

    /// The content-addressed KV segment store (inspection/GC; never exposed by the HTTP API).
    pub fn segments(&self) -> &SegmentStore {
        &self.segments
    }

    /// Set the lifecycle policy; zero disables each limit. Not persisted: the server re-applies its flags on
    /// startup. `(ttl_ms, per_key_bytes, pin_bytes)`.
    pub fn set_policy(&mut self, ttl_ms: u64, per_key_bytes: u64, pin_bytes: u64) {
        self.ttl_ms = ttl_ms;
        self.per_key_bytes = per_key_bytes;
        self.pin_bytes = pin_bytes;
    }

    /// The current `(ttl_ms, per_key_bytes, pin_bytes)` policy.
    pub fn policy(&self) -> (u64, u64, u64) {
        (self.ttl_ms, self.per_key_bytes, self.pin_bytes)
    }

    /// Pin or unpin an entry for GC/TTL protection and persist the manifest.
    ///
    /// When `pin_bytes > 0`, pinning is refused if the pinned total would exceed the cap; unpinning always
    /// works. Pinning an already-pinned (or unpinning a non-pinned) entry is a no-op that still succeeds.
    pub fn set_pinned(&mut self, id: &str, pinned: bool) -> Result<()> {
        let entry = self
            .entries
            .get(id)
            .with_context(|| format!("slot archive: no entry {id} to pin"))?;
        if entry.pinned == pinned {
            return Ok(());
        }
        if pinned && self.pin_bytes > 0 {
            let after = self.pinned_bytes().saturating_add(entry.bytes);
            if after > self.pin_bytes {
                bail!(
                    "slot archive: pinning {id} would use {after} pinned bytes, over the {}-byte pin cap",
                    self.pin_bytes
                );
            }
        }
        let entry = self.entries.get_mut(id).context("entry disappeared while pinning")?;
        entry.pinned = pinned;
        let record = JournalOp::Pin { v: JOURNAL_VERSION, id: id.to_string(), pinned };
        if let Err(err) = self.append_journal(&record) {
            // Revert the in-memory change when it could not be journaled; the compacted snapshot still has the old
            // value, so the archive stays consistent.
            if let Some(entry) = self.entries.get_mut(id) {
                entry.pinned = !pinned;
            }
            return Err(err);
        }
        let parent = self.entries.get(id).and_then(|e| e.parent.clone());
        if let Err(err) = write_recovery_meta(&self.cfg.dir, id, parent.as_deref(), pinned) {
            crate::say!("slot archive: writing recovery metadata for {id}: {err:#}");
        }
        self.maybe_compact();
        Ok(())
    }

    /// Logical bytes held by pinned entries.
    pub fn pinned_bytes(&self) -> u64 {
        self.entries.values().filter(|e| e.pinned).map(|e| e.bytes).sum()
    }

    pub fn stats(&self) -> ArchiveStats {
        let mut s = self.stats.clone();
        s.entries = self.entries.len();
        s.bytes = self.entries.values().map(|e| e.bytes).sum();
        s.budget_bytes = self.cfg.budget_bytes;
        s
    }

    /// Entries newest-used first. `owner` filters by conversation owner; `limit == 0` means no limit.
    pub fn list(&self, owner: Option<u64>, limit: usize) -> Vec<ArchiveEntry> {
        let mut out: Vec<ArchiveEntry> = self
            .entries
            .values()
            .filter(|e| owner.is_none_or(|o| e.owner == o))
            .cloned()
            .collect();
        out.sort_by(|a, b| b.last_used_ms.cmp(&a.last_used_ms).then_with(|| a.id.cmp(&b.id)));
        if limit > 0 {
            out.truncate(limit);
        }
        out
    }

    /// Reserve an entry id and a final path for an unscoped (legacy) save. Equivalent to
    /// [`Archive::prepare_save_conv`] with `conversation = None`.
    pub fn prepare_save(&mut self, owner: u64, tokens: &[u32], fingerprint: u64, reason: &str) -> Result<SaveSlot> {
        self.prepare_save_conv(owner, None, tokens, fingerprint, reason)
    }

    /// Reserve an entry id and a final path, scoped to `conversation`. Returns [`SaveSlot::Existing`] only when
    /// the same content is already archived *for that same conversation*: entries of two conversations sharing
    /// `owner` never dedupe into each other, because the conversation hash is part of the generated id.
    pub fn prepare_save_conv(
        &mut self,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        fingerprint: u64,
        reason: &str,
    ) -> Result<SaveSlot> {
        let _ = reason;
        if tokens.len() < self.cfg.min_tokens {
            bail!(
                "slot archive: history of {} tokens is below the min_tokens limit {}",
                tokens.len(),
                self.cfg.min_tokens
            );
        }

        let id = entry_id_conv(fingerprint, owner, tokens, conversation);
        if let Some(entry) = self.entries.get_mut(&id) {
            if conversation_matches(entry, conversation) && entry.file.exists() {
                // Dedupe: the same content is already on disk. Update the in-memory LRU position; `touch`
                // (or the next manifest write) persists it.
                let used = now_ms();
                entry.last_used_ms = used;
                self.note_touch(&id, used);
                return self.entries.get(&id).cloned().map(SaveSlot::Existing).ok_or_else(|| {
                    anyhow::anyhow!("slot archive entry disappeared while preparing a save")
                });
            }
            // A stale row whose file disappeared (or a row with a mismatched conversation): forget it,
            // releasing v2 segment references, and let the caller write a new file.
            let stale = entry.clone();
            self.entries.remove(&id);
            let ids: Vec<String> = stale.segments.into_iter().map(|segment| segment.id).collect();
            self.release_segments(&ids);
            let missing = stale.state_file.as_deref().unwrap_or(&stale.file).to_path_buf();
            let _ = fs::remove_file(missing);
            remove_recovery_meta(&self.cfg.dir, &id);
        }

        let shard = id.get(..2).context("archive entry id is too short")?;
        let shard_dir = self.cfg.dir.join(shard);
        ensure_dir(&shard_dir)?;
        let path = shard_dir.join(format!("{id}.slot"));
        Ok(SaveSlot::New { id, path, conversation: conversation.map(str::to_string) })
    }

    /// Register the file written at `path`, enforce the budget/lineage policy, and persist the manifest.
    ///
    /// Lineage pruning is deliberately lazy: a commit never deletes an ancestor just because `versions`
    /// is 1. Ancestors are only removed by [`Archive::gc`] (or by the budget-pressure branch below), so a
    /// divergence entry and its continuation can coexist while the archive has room.
    pub fn commit_save(&mut self, id: &str, path: &Path, owner: u64, tokens: &[u32], fingerprint: u64, reason: &str) -> Result<ArchiveEntry> {
        self.commit_save_conv(id, path, owner, None, tokens, fingerprint, reason)
    }

    /// Conversation-scoped version of [`Archive::commit_save`]. `conversation` must be the same value passed to
    /// [`Archive::prepare_save_conv`]: it is validated against the generated id and recorded in the manifest row.
    pub fn commit_save_conv(
        &mut self,
        id: &str,
        path: &Path,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        fingerprint: u64,
        reason: &str,
    ) -> Result<ArchiveEntry> {
        if !path.starts_with(&self.cfg.dir) {
            bail!(
                "slot archive: refusing to register {} outside the archive directory {}",
                path.display(),
                self.cfg.dir.display()
            );
        }
        let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
        if !meta.is_file() {
            bail!("slot archive: {} is not a regular file", path.display());
        }
        let (header, file_tokens) =
            read_slot(path).with_context(|| format!("reading the header of {}", path.display()))?;
        if header.fingerprint != fingerprint {
            bail!(
                "slot archive: {} has fingerprint {:016x}, expected {:016x}",
                path.display(),
                header.fingerprint,
                fingerprint
            );
        }
        if header.owner != owner {
            bail!(
                "slot archive: {} has owner {}, expected {}",
                path.display(),
                header.owner,
                owner
            );
        }
        if header.n_tokens != tokens.len() as u64 {
            bail!(
                "slot archive: {} has {} tokens, expected {}",
                path.display(),
                header.n_tokens,
                tokens.len()
            );
        }
        if file_tokens != tokens {
            bail!("slot archive: {} token history does not match the archived tokens", path.display());
        }

        let prefix_hash = prefix_hash(tokens);
        let expected = id_for_conv(fingerprint, owner, tokens.len(), prefix_hash, conversation);
        if id != expected {
            bail!("slot archive: entry id {id} does not match its content ({expected})");
        }
        if self.spill_reservations.contains_key(id) {
            let _ = fs::remove_file(path);
            bail!("slot archive: entry {id} has an in-flight spill reservation; retry after it completes");
        }

        let bytes = meta.len();
        if let Err(err) = self.reserve_budget(id, owner, bytes, fingerprint, false) {
            let _ = fs::remove_file(path);
            return Err(err);
        }

        // Lineage is computed after budget enforcement, so it never points at an entry evicted above. It is
        // scoped to the same conversation: an entry of another agent sharing this owner is not our ancestor.
        let parent = self
            .longest_prefix_conv(owner, conversation, tokens, fingerprint)
            .filter(|e| e.n_tokens < tokens.len() && e.id != id)
            .map(|e| e.id);

        let now = now_ms();
        let (created_ms, pinned) = self
            .entries
            .get(id)
            .map_or((now, false), |e| (e.created_ms, e.pinned));
        let entry = ArchiveEntry {
            id: id.to_string(),
            file: path.to_path_buf(),
            state_file: None,
            segments: Vec::new(),
            bytes,
            n_tokens: tokens.len(),
            owner,
            conversation: conversation.map(str::to_string),
            fingerprint,
            prefix_hash,
            created_ms,
            last_used_ms: now,
            parent,
            pinned,
            reason: reason.to_string(),
            format: crate::slot_file::VERSION,
        };
        self.entries.insert(id.to_string(), entry.clone());
        let record = JournalOp::Add { v: JOURNAL_VERSION, entry: self.manifest_row(&entry) };
        if let Err(err) = self.append_journal(&record) {
            self.entries.remove(id);
            let _ = fs::remove_file(path);
            return Err(err);
        }
        if let Err(err) = write_recovery_meta(&self.cfg.dir, id, entry.parent.as_deref(), entry.pinned) {
            crate::say!("slot archive: writing recovery metadata for {id}: {err:#}");
        }
        self.maybe_compact();
        Ok(entry)
    }

    /// Reserve the spill-side entry id and logical-byte budget for a v2 spill save of `tokens`.
    ///
    /// `bytes` is a caller-computed upper bound on the committed entry's state file plus new segment files.
    /// This never evicts an archive row: when the global budget or the per-owner quota has no proven headroom for
    /// `bytes` on top of existing in-flight reservations, the spill is declined as a cache miss. The reservation
    /// protects `id` from GC/DELETE and is released by the spill writer on commit, abort and drop.
    pub fn reserve_spill(
        &mut self,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        fingerprint: u64,
        rope_offset: i32,
        bytes: u64,
    ) -> Result<SpillReservation> {
        if tokens.is_empty() {
            bail!("slot archive: a spill reservation has no token history");
        }
        if tokens.len() < self.cfg.min_tokens {
            bail!(
                "slot archive: spill history of {} tokens is below the min_tokens limit {}",
                tokens.len(),
                self.cfg.min_tokens
            );
        }
        let prefix_hash = prefix_hash(tokens);
        let id = id_for_conv(fingerprint, owner, tokens.len(), prefix_hash, conversation);
        if self.spill_reservations.contains_key(&id) {
            bail!("slot archive: entry {id} already has an in-flight spill reservation");
        }
        let existing = self.entries.get(&id).cloned();
        let reusable = match &existing {
            Some(entry) => {
                let matches = conversation_matches(entry, conversation)
                    && entry.format == 2
                    && entry.n_tokens == tokens.len()
                    && self.entry_data_present(entry)?
                    && entry.state_file.as_deref().is_some_and(|path| {
                        read_state_header(path).is_ok_and(|(header, saved)| {
                            header.fingerprint == fingerprint
                                && header.owner == owner
                                && header.n_tokens == tokens.len()
                                && header.conversation.as_deref() == conversation
                                && saved == tokens
                        })
                    });
                if matches {
                    // `begin_segmented_conv` touches a reusable entry without rewriting it. A state with a
                    // different rope offset is a different state for our caller: decline rather than reuse it.
                    let same_rope = entry.state_file.as_deref().is_some_and(|path| {
                        read_state_header(path).is_ok_and(|(header, _)| header.rope_offset == rope_offset)
                    });
                    if !same_rope {
                        bail!("slot archive: entry {id} is reusable with a different rope offset; refusing spill");
                    }
                    true
                } else {
                    if self.leases(&id) > 0 {
                        bail!("slot archive: entry {id} is leased; cannot reserve a spill replacement");
                    }
                    false
                }
            }
            None => false,
        };
        let needed = if reusable { 0 } else { bytes };
        let limit = self.cfg.budget_bytes.saturating_sub(RESERVE_BYTES);
        if needed > limit {
            bail!(
                "slot archive: spill of {needed} bytes does not fit in the {limit}-byte budget ({} bytes reserved)",
                RESERVE_BYTES
            );
        }
        let other_global: u64 = self
            .spill_reservations
            .values()
            .filter(|r| r.id != id)
            .map(|r| r.bytes)
            .sum();
        if self.used_bytes().saturating_add(other_global).saturating_add(needed) > limit {
            bail!(
                "slot archive: no spill headroom for {needed} bytes without evicting archive entries \
                 ({} used, {other_global} reserved, limit {limit})",
                self.used_bytes()
            );
        }
        if self.per_key_bytes > 0 {
            if needed > self.per_key_bytes {
                bail!(
                    "slot archive: a {needed}-byte spill exceeds the {}-byte per-owner quota",
                    self.per_key_bytes
                );
            }
            let owner_used: u64 = self
                .entries
                .values()
                .filter(|e| e.owner == owner && e.id != id)
                .map(|e| e.bytes)
                .sum::<u64>()
                .saturating_add(
                    self.spill_reservations
                        .values()
                        .filter(|r| r.owner == owner && r.id != id)
                        .map(|r| r.bytes)
                        .sum::<u64>(),
                );
            if owner_used.saturating_add(needed) > self.per_key_bytes {
                bail!(
                    "slot archive: owner {owner} has no spill headroom for {needed} bytes \
                     ({owner_used} used of {} without evicting)",
                    self.per_key_bytes
                );
            }
        }
        let reservation = SpillReservation { id: id.clone(), owner, bytes: needed };
        self.spill_reservations.insert(id, reservation.clone());
        Ok(reservation)
    }

    /// Release an in-flight spill reservation by entry id. Idempotent.
    pub fn release_spill(&mut self, id: &str) -> bool {
        self.spill_reservations.remove(id).is_some()
    }

    /// Number of in-flight spill reservations (for tests and diagnostics).
    pub fn spill_reservations_len(&self) -> usize {
        self.spill_reservations.len()
    }

    /// Sum of reserved spill bytes for owners other than `owner` and entry ids other than `id`.
    fn spill_reserved_by_owner_other(&self, id: &str, owner: u64) -> u64 {
        self.spill_reservations
            .values()
            .filter(|r| r.id != id && r.owner == owner)
            .map(|r| r.bytes)
            .sum()
    }

    /// Sum of reserved spill bytes for entry ids other than `id`.
    fn spill_reserved_other(&self, id: &str) -> u64 {
        self.spill_reservations
            .values()
            .filter(|r| r.id != id)
            .map(|r| r.bytes)
            .sum()
    }

    /// Enforce the per-owner quota and the global budget for a new entry of `bytes`.
    ///
    /// Spill commits (`spill = true`) only proceed under proven no-eviction headroom and never remove another row.
    /// Automatic saves keep their existing eviction policy, but account for in-flight spill reservations and never
    /// evict a reserved entry.
    fn reserve_budget(
        &mut self,
        id: &str,
        owner: u64,
        bytes: u64,
        fingerprint: u64,
        spill: bool,
    ) -> Result<()> {
        let limit = self.cfg.budget_bytes.saturating_sub(RESERVE_BYTES);
        if bytes > limit {
            bail!(
                "slot archive: a {bytes}-byte entry does not fit in the {limit}-byte budget ({} bytes reserved)",
                RESERVE_BYTES
            );
        }
        let other_reserved = self.spill_reserved_other(id);
        let other_owner_reserved = self.spill_reserved_by_owner_other(id, owner);
        if spill {
            let Some(reserved) = self.spill_reservations.get(id) else {
                bail!("slot archive: spill save {id} has no budget reservation");
            };
            if reserved.owner != owner {
                bail!(
                    "slot archive: spill save {id} owner {owner} does not match reservation owner {}",
                    reserved.owner
                );
            }
            if bytes > reserved.bytes {
                bail!(
                    "slot archive: spill save {id} needs {bytes} bytes, exceeding its {}-byte reservation",
                    reserved.bytes
                );
            }
            if self.per_key_bytes > 0 {
                if bytes > self.per_key_bytes {
                    bail!(
                        "slot archive: a {bytes}-byte entry exceeds the {}-byte per-owner quota",
                        self.per_key_bytes
                    );
                }
                let owner_used: u64 = self
                    .entries
                    .values()
                    .filter(|e| e.owner == owner && e.id != id)
                    .map(|e| e.bytes)
                    .sum::<u64>()
                    .saturating_add(other_owner_reserved);
                if owner_used.saturating_add(bytes) > self.per_key_bytes {
                    bail!(
                        "slot archive: spill save {id} does not fit owner {owner}'s {}-byte quota without eviction",
                        self.per_key_bytes
                    );
                }
            }
            let used = self.used_bytes().saturating_add(other_reserved);
            if used.saturating_add(bytes) > limit {
                bail!(
                    "slot archive: spill save {id} does not fit the {limit}-byte budget without eviction \
                     ({used} used/reserved incl. {other_reserved} other in-flight)"
                );
            }
            return Ok(());
        }

        // Per-key quota: evict this owner's own LRU entries first so one conversation cannot crowd every
        // other owner out. Pinned, leased and spill-reserved entries are protected, and another owner is never
        // touched here.
        if self.per_key_bytes > 0 {
            if bytes > self.per_key_bytes {
                bail!(
                    "slot archive: a {bytes}-byte entry exceeds the {}-byte per-owner quota",
                    self.per_key_bytes
                );
            }
            let mut owner_used: u64 = self
                .entries
                .values()
                .filter(|e| e.owner == owner && e.id != id)
                .map(|e| e.bytes)
                .sum::<u64>()
                .saturating_add(other_owner_reserved);
            if owner_used.saturating_add(bytes) > self.per_key_bytes {
                let mut candidates: Vec<(u64, String)> = self
                    .entries
                    .values()
                    .filter(|e| e.owner == owner && e.id != id && !e.pinned
                        && !self.spill_reservations.contains_key(&e.id))
                    .map(|e| (e.last_used_ms, e.id.clone()))
                    .collect();
                candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, candidate) in candidates {
                    if owner_used.saturating_add(bytes) <= self.per_key_bytes {
                        break;
                    }
                    if let Some(freed) = self.evict_entry(&candidate) {
                        owner_used = owner_used.saturating_sub(freed);
                    }
                }
                if owner_used.saturating_add(bytes) > self.per_key_bytes {
                    bail!(
                        "slot archive: owner {owner} is over its {}-byte quota and only pinned or leased \
                         entries remain to evict",
                        self.per_key_bytes
                    );
                }
            }
        }

        // Global budget: evict foreign (unusable for this fingerprint) files first, then expired entries,
        // then the oldest unpinned entries. In-flight spill reservations count against the headroom.
        let mut used = self.used_bytes().saturating_add(other_reserved);
        if used.saturating_add(bytes) > limit {
            // Only under pressure: apply the `versions` policy before the LRU pass.
            self.prune_all_lineages();
            let now = now_ms();
            used = self.used_bytes().saturating_add(other_reserved);
            let mut candidates: Vec<(u8, u64, String)> = self
                .entries
                .values()
                .filter(|e| !e.pinned && e.id != id && !self.spill_reservations.contains_key(&e.id))
                .map(|e| {
                    let rank = if e.fingerprint != fingerprint {
                        0
                    } else if self.ttl_expired(e, now) {
                        1
                    } else {
                        2
                    };
                    (rank, e.last_used_ms, e.id.clone())
                })
                .collect();
            candidates.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (rank, _, candidate) in candidates {
                if used.saturating_add(bytes) <= limit {
                    break;
                }
                if let Some(freed) = self.evict_entry(&candidate) {
                    used = used.saturating_sub(freed);
                    if rank == 1 {
                        self.stats.expired = self.stats.expired.saturating_add(1);
                    }
                }
            }
            if used.saturating_add(bytes) > limit {
                bail!(
                    "slot archive is full: a {bytes}-byte entry does not fit under the {limit}-byte limit \
                     even after evicting every unpinned entry"
                );
            }
        }
        Ok(())
    }

    /// Start a v2 segmented save for `tokens` and return its phase state.
    ///
    /// This is the first half of [`Archive::save_segmented`] split out for a writer thread. It validates the history
    /// (non-empty and at least `min_tokens`), resolves the content id and, when a complete v2 entry with the same
    /// tokens already exists, touches it and marks the save reusable: the caller may then call
    /// [`Archive::finish_segmented`] directly and skip the segment/state writes. A stale or v1 row with the same id is
    /// removed; a leased entry is refused instead of replaced.
    ///
    /// The returned state holds no file handle and no GPU state. On failure before this returns, nothing is left
    /// behind.
    pub fn begin_segmented(
        &mut self,
        tokens: &[u32],
        owner: u64,
        fingerprint: u64,
        rope_offset: i32,
        reason: &str,
    ) -> Result<SegmentedSave> {
        self.begin_segmented_conv(tokens, owner, None, fingerprint, rope_offset, reason)
    }

    /// Conversation-scoped version of [`Archive::begin_segmented`]. The conversation is part of the entry id and
    /// is persisted in the state file, so a scoped save never dedupes into another conversation's entry. Passing
    /// `None` keeps the legacy unscoped id and layout.
    pub fn begin_segmented_conv(
        &mut self,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        fingerprint: u64,
        rope_offset: i32,
        reason: &str,
    ) -> Result<SegmentedSave> {
        if tokens.is_empty() {
            bail!("slot archive: a segmented save has no token history");
        }
        if tokens.len() < self.cfg.min_tokens {
            bail!(
                "slot archive: history of {} tokens is below the min_tokens limit {}",
                tokens.len(),
                self.cfg.min_tokens
            );
        }
        let prefix_hash = prefix_hash(tokens);
        let id = id_for_conv(fingerprint, owner, tokens.len(), prefix_hash, conversation);
        if self.spill_reservations.contains_key(&id) {
            bail!("slot archive: entry {id} has an in-flight spill reservation; retry after it completes");
        }
        let mut save = SegmentedSave {
            id: id.clone(),
            tokens: tokens.to_vec(),
            owner,
            conversation: conversation.map(str::to_string),
            fingerprint,
            prefix_hash,
            rope_offset,
            reason: reason.to_string(),
            refs: Vec::new(),
            taken: Vec::new(),
            new_bytes: 0,
            parent: None,
            next_start: 0,
            reusable: None,
            replaced_v1: None,
            state_path: None,
            spill_reserved: false,
            finished: false,
            aborted: false,
        };

        // Same content is already archived: touch it. Only a complete v2 entry counts; a stale or v1 row with the
        // same id is removed and replaced (a lease blocks the replacement, never the touch of a live v2 entry).
        if let Some(existing) = self.entries.get(&id).cloned() {
            // A 64-bit conversation hash is part of the id; require the full text to agree in both the manifest
            // row and the state header so a hash collision cannot reuse another conversation's entry.
            let reusable = conversation_matches(&existing, conversation)
                && existing.format == 2
                && existing.n_tokens == tokens.len()
                && self.entry_data_present(&existing)?
                && existing.state_file.as_deref().is_some_and(|path| {
                    read_state_header(path).is_ok_and(|(header, saved)| {
                        header.fingerprint == fingerprint
                            && header.owner == owner
                            && header.n_tokens == tokens.len()
                            && header.conversation.as_deref() == conversation
                            && saved == tokens
                    })
                });
            if reusable {
                self.touch(&id);
                save.reusable = Some(
                    self.entries
                        .get(&id)
                        .cloned()
                        .context("slot archive entry disappeared while touching it")?,
                );
                return Ok(save);
            }
            if self.leases(&id) > 0 {
                bail!("slot archive: entry {id} is leased; cannot replace it with a segmented save");
            }
            if existing.format == 1 && self.entry_data_present(&existing)? {
                // Keep a valid prior v1 checkpoint indexed until the v2 entry commits: a concurrent DELETE/GC
                // compaction must serialize it into manifest.json, and a writer that never aborts must leave a
                // durable row behind. `finish_segmented` hides its bytes only for the budget check (the v2 entry
                // replaces it) and removes its `.slot` file only after the v2 commit succeeds.
                save.replaced_v1 = Some(existing);
            } else {
                // A stale row or a non-reusable v2 entry protects no checkpoint; keep the old immediate removal.
                self.delete(&id)?;
            }
        }
        Ok(save)
    }

    /// Spill-side variant of [`Archive::begin_segmented_conv`]: requires an active reservation for the resolved
    /// entry id and marks the save so its commit uses the no-eviction reserved-budget path.
    pub fn begin_spill_segmented_conv(
        &mut self,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        fingerprint: u64,
        rope_offset: i32,
        reason: &str,
    ) -> Result<SegmentedSave> {
        if tokens.is_empty() {
            bail!("slot archive: a segmented save has no token history");
        }
        if tokens.len() < self.cfg.min_tokens {
            bail!(
                "slot archive: history of {} tokens is below the min_tokens limit {}",
                tokens.len(),
                self.cfg.min_tokens
            );
        }
        let id = id_for_conv(fingerprint, owner, tokens.len(), prefix_hash(tokens), conversation);
        // Temporarily hide our own reservation so `begin_segmented_conv` may replace a stale/v1 same-id row;
        // the archive mutex is held for the whole call, so no other operation can interleave.
        let Some(reservation) = self.spill_reservations.remove(&id) else {
            bail!("slot archive: spill save {id} has no active reservation");
        };
        let result = self.begin_segmented_conv(tokens, owner, conversation, fingerprint, rope_offset, reason);
        self.spill_reservations.insert(id, reservation);
        let mut save = result?;
        save.spill_reserved = true;
        Ok(save)
    }

    /// Store one KV segment of an in-progress save.
    ///
    /// `parent` must be the id returned by the previous call (or `None` for the chain root) and `tokens` must be
    /// the next contiguous slice of the save's full history. The id is content-addressed exactly as
    /// [`SegmentStore::put`] computes it and is returned for the next call. A reusable save (same content already
    /// archived) validates the chain but writes nothing.
    ///
    /// On any error the save is aborted: references taken so far are released and the state file, if already
    /// written, is removed. Callers may still call [`Archive::abort_segmented`] (it is idempotent).
    pub fn put_segment(
        &mut self,
        save: &mut SegmentedSave,
        parent: Option<&str>,
        tokens: &[u32],
        payload: &[u8],
    ) -> Result<String> {
        if save.aborted || save.finished {
            bail!("slot archive: segmented save {} is no longer accepting segments", save.id);
        }
        if tokens.is_empty() || tokens.len() > SEGMENT_TOKENS {
            let err = anyhow::anyhow!(
                "slot archive: a segment of {} tokens is outside [1, {SEGMENT_TOKENS}]",
                tokens.len()
            );
            self.abort_segmented(save);
            return Err(err);
        }
        if parent != save.parent.as_deref() {
            let err = anyhow::anyhow!(
                "slot archive: segment parent chain mismatch at token {}",
                save.next_start
            );
            self.abort_segmented(save);
            return Err(err);
        }
        let start = save.next_start;
        let end = start + tokens.len();
        if save.tokens.get(start..end) != Some(tokens) {
            let err = anyhow::anyhow!(
                "slot archive: segment [{start}, {end}) does not match the saved history"
            );
            self.abort_segmented(save);
            return Err(err);
        }

        let expected_id = slot_segments::segment_id(save.fingerprint, parent, tokens);
        let id = if save.reusable.is_some() {
            // The entry already owns this exact chain; only keep the cursor moving.
            expected_id
        } else {
            let existed = self.segments.contains(&expected_id);
            if !existed {
                self.io_delay.segment();
            }
            let segment = match self.segments.put(save.fingerprint, parent, tokens, payload) {
                Ok(segment) => segment,
                Err(err) => {
                    self.abort_segmented(save);
                    return Err(err);
                }
            };
            if segment.id != expected_id {
                let err = anyhow::anyhow!(
                    "slot archive: segment store returned id {}, expected {expected_id}",
                    segment.id
                );
                self.abort_segmented(save);
                return Err(err);
            }
            if !existed {
                save.new_bytes = save.new_bytes.saturating_add(segment.bytes);
            }
            save.taken.push(segment.id.clone());
            save.refs.push(SegmentRef { id: segment.id.clone(), start, end });
            segment.id
        };
        save.parent = Some(id.clone());
        save.next_start = end;
        Ok(id)
    }

    /// Write the per-entry `STRSTATE` file for an in-progress save.
    ///
    /// `tokens` must be the full history passed to [`Archive::begin_segmented`], and every segment must already have
    /// been put. The file is written temp + fsync + rename with the current segment refs. A reusable save writes
    /// nothing.
    pub fn put_state(
        &mut self,
        save: &mut SegmentedSave,
        tokens: &[u32],
        payload: &[u8],
    ) -> Result<()> {
        if save.aborted || save.finished {
            bail!("slot archive: segmented save {} is no longer accepting state", save.id);
        }
        if tokens != save.tokens.as_slice() {
            let err = anyhow::anyhow!(
                "slot archive: state token list does not match the segmented save"
            );
            self.abort_segmented(save);
            return Err(err);
        }
        if save.next_start != save.tokens.len() {
            let err = anyhow::anyhow!(
                "slot archive: state written after {} of {} tokens of segments",
                save.next_start,
                save.tokens.len()
            );
            self.abort_segmented(save);
            return Err(err);
        }
        if save.reusable.is_some() {
            return Ok(());
        }
        if save.state_path.is_some() {
            let err = anyhow::anyhow!("slot archive: segmented save {} wrote its state twice", save.id);
            self.abort_segmented(save);
            return Err(err);
        }
        let path = match state_path(&self.cfg.dir, &save.id) {
            Ok(path) => path,
            Err(err) => {
                self.abort_segmented(save);
                return Err(err);
            }
        };
        let header = StateHeader {
            fingerprint: save.fingerprint,
            owner: save.owner,
            rope_offset: save.rope_offset,
            n_tokens: tokens.len(),
            conversation: save.conversation.clone(),
        };
        self.io_delay.state();
        if let Err(err) =
            write_state_file_atomic(&path, &header, &save.refs, &save.tokens, payload)
        {
            self.abort_segmented(save);
            return Err(err);
        }
        save.state_path = Some(path);
        Ok(())
    }

    /// Apply the budget/lineage policy and commit the manifest row for an in-progress save.
    ///
    /// For a reusable save this only returns the touched entry. Otherwise the state file must have been written by
    /// [`Archive::put_state`]; its bytes plus the new segment bytes are the entry's charge. On any error the state
    /// file and the references taken by this save are removed, so no entry is left and no segment stays referenced.
    pub fn finish_segmented(&mut self, save: &mut SegmentedSave) -> Result<ArchiveEntry> {
        if save.aborted {
            bail!("slot archive: segmented save {} was aborted", save.id);
        }
        if save.finished {
            bail!("slot archive: segmented save {} was already finished", save.id);
        }
        if let Some(entry) = save.reusable.take() {
            save.finished = true;
            if save.spill_reserved { self.release_spill(&save.id); }
            return self
                .entries
                .get(&entry.id)
                .cloned()
                .context("slot archive entry disappeared before the save finished");
        }
        let state_path = match save.state_path.clone() {
            Some(path) => path,
            None => {
                let err = anyhow::anyhow!(
                    "slot archive: segmented save {} finished before its state file was written",
                    save.id
                );
                self.abort_segmented(save);
                return Err(err);
            }
        };
        if save.next_start != save.tokens.len() {
            let err = anyhow::anyhow!(
                "slot archive: segmented save {} covers {} of {} tokens",
                save.id,
                save.next_start,
                save.tokens.len()
            );
            self.abort_segmented(save);
            return Err(err);
        }
        let bytes = match fs::metadata(&state_path) {
            Ok(meta) if meta.is_file() => meta.len().saturating_add(save.new_bytes),
            Ok(_) => {
                let err = anyhow::anyhow!(
                    "slot archive: {} is not a regular file",
                    state_path.display()
                );
                self.abort_segmented(save);
                return Err(err);
            }
            Err(err) => {
                self.abort_segmented(save);
                return Err(err).with_context(|| format!("stat {}", state_path.display()));
            }
        };

        // The deferred v1 row stays in `entries` so any concurrent compaction persists it. For the budget check
        // only, hide its bytes: the v2 entry replaces it, so charging both would reject a valid replacement. The
        // archive mutex is held for this phase, so no other operation observes the temporary removal.
        if let Some(old) = &save.replaced_v1 {
            self.entries.remove(&old.id);
        }
        let reserved = self.reserve_budget(&save.id, save.owner, bytes, save.fingerprint, save.spill_reserved);
        if let Some(old) = &save.replaced_v1 {
            if old.file.exists() {
                self.entries.insert(old.id.clone(), old.clone());
            }
        }
        if let Err(err) = reserved {
            self.abort_segmented(save);
            return Err(err);
        }

        // Lineage is computed after budget enforcement, so it never points at an entry evicted above. A different
        // conversation cannot become an ancestor, even with an identical owner and token prefix.
        let parent_entry = self
            .longest_prefix_conv(save.owner, save.conversation.as_deref(), &save.tokens, save.fingerprint)
            .filter(|e| e.n_tokens < save.tokens.len() && e.id != save.id)
            .map(|e| e.id);
        let now = now_ms();
        let entry = ArchiveEntry {
            id: save.id.clone(),
            file: state_path.clone(),
            state_file: Some(state_path.clone()),
            segments: save.refs.clone(),
            bytes,
            n_tokens: save.tokens.len(),
            owner: save.owner,
            conversation: save.conversation.clone(),
            fingerprint: save.fingerprint,
            prefix_hash: save.prefix_hash,
            created_ms: now,
            last_used_ms: now,
            parent: parent_entry,
            pinned: false,
            reason: save.reason.clone(),
            format: 2,
        };
        self.entries.insert(save.id.clone(), entry.clone());
        // Test-only: pause with the row staged in memory but not yet journaled, so the deferred-finish test can
        // probe the reader-visible boundary. Every production archive (and every other test) has no gate.
        #[cfg(test)]
        if let Some(gate) = self.commit_gate.as_ref() {
            gate.arrive_and_wait();
        }
        let record = JournalOp::Add { v: JOURNAL_VERSION, entry: self.manifest_row(&entry) };
        self.io_delay.commit();
        if let Err(err) = self.append_journal(&record) {
            self.entries.remove(&save.id);
            self.abort_segmented(save);
            return Err(err);
        }
        if let Err(err) =
            write_recovery_meta(&self.cfg.dir, &save.id, entry.parent.as_deref(), entry.pinned)
        {
            crate::say!("slot archive: writing recovery metadata for {}: {err:#}", save.id);
        }
        if let Some(old) = save.replaced_v1.take() {
            // The v2 Add record above supersedes the old v1 row in the journal/manifest, and the sidecar was just
            // rewritten for the same id. Only the old `.slot` file still has to go; its removal is best effort,
            // as elsewhere in cleanup, and a leftover orphan is harmless to a committed v2 entry.
            let _ = remove_file_if_present(&old.file, false);
        }
        self.maybe_compact();
        save.finished = true;
        save.taken.clear();
        save.state_path = None;
        if save.spill_reserved { self.release_spill(&save.id); }
        Ok(entry)
    }

    /// Abort an in-progress save: remove the state file, if written, and release every segment reference taken.
    ///
    /// Idempotent and harmless after a completed save. A reusable save (a touch of an existing entry) leaves the
    /// existing entry untouched.
    pub fn abort_segmented(&mut self, save: &mut SegmentedSave) {
        if save.finished || save.aborted {
            return;
        }
        save.aborted = true;
        if save.spill_reserved { self.release_spill(&save.id); }
        if let Some(path) = save.state_path.take() {
            let _ = fs::remove_file(path);
        }
        let taken = std::mem::take(&mut save.taken);
        save.refs.clear();
        self.release_segments(&taken);
        // The deferred v1 row normally stayed indexed throughout (so compaction persisted it). Restore it only if
        // a failed commit removed the replacement row from `entries`; never resurrect a row whose file is gone.
        if let Some(old) = save.replaced_v1.take() {
            if old.file.exists() {
                self.entries.entry(old.id.clone()).or_insert(old);
            }
        }
    }

    /// Save the idle slot `slot` as a v2 segmented entry: `SEGMENT_TOKENS`-sized content-addressed KV segments plus
    /// one `STRSTATE` file holding the token list and the recurrent snapshot.
    ///
    /// `owner` is the conversation owner (`GpuModel::slot_owner`), as in [`Archive::commit_save`]. The caller is
    /// responsible for the slot being idle and for holding whatever lock keeps it so; this method only validates the
    /// history (`pos == history.len()`, non-empty). The same content already archived is touched, not rewritten.
    ///
    /// This is the synchronous composition of [`Archive::begin_segmented`], [`Archive::put_segment`],
    /// [`Archive::put_state`] and [`Archive::finish_segmented`], so the bytes, manifest row and refcounts are the
    /// same as `save_segmented_to` with a collecting sink. On failure every reference taken by this call is released
    /// and the state file is removed. Segment bytes are counted per new file only; an entry that shares segments
    /// with an older entry does not pay for them again.
    pub fn save_segmented(
        &mut self,
        g: &mut GpuModel<'_>,
        slot: usize,
        owner: u64,
        reason: &str,
    ) -> Result<ArchiveEntry> {
        self.save_segmented_conv(g, slot, owner, None, reason)
    }

    /// Conversation-scoped version of [`Archive::save_segmented`]. `conversation` is recorded in the entry id,
    /// the manifest row and the `STRSTATE` header; `None` keeps the legacy unscoped behavior.
    pub fn save_segmented_conv(
        &mut self,
        g: &mut GpuModel<'_>,
        slot: usize,
        owner: u64,
        conversation: Option<&str>,
        reason: &str,
    ) -> Result<ArchiveEntry> {
        if slot >= g.slots() {
            bail!("slot archive: slot {slot} of {}", g.slots());
        }
        let tokens = g.slot_tokens(slot).to_vec();
        if tokens.is_empty() {
            bail!("slot archive: slot {slot} has no token history to save");
        }
        if g.slot_pos(slot) != tokens.len() {
            bail!(
                "slot archive: slot {slot}: pos {} but {} tokens in its history",
                g.slot_pos(slot),
                tokens.len()
            );
        }
        let fingerprint = g.slot_fingerprint();
        let rope_offset = g.slot_rope_offset(slot);
        let mut save =
            self.begin_segmented_conv(&tokens, owner, conversation, fingerprint, rope_offset, reason)?;
        if save.is_reusable() {
            return self.finish_segmented(&mut save);
        }

        let written = (|| -> Result<()> {
            let mut parent = save.parent().map(str::to_string);
            for (index, chunk) in tokens.chunks(SEGMENT_TOKENS).enumerate() {
                let start = index * SEGMENT_TOKENS;
                let end = start + chunk.len();
                let mut payload = Vec::new();
                g.save_kv_segment(slot, start, end, &mut payload)?;
                parent = Some(self.put_segment(&mut save, parent.as_deref(), chunk, &payload)?);
            }
            // The recurrent snapshot is the per-entry part; the token list and the header live in the same file.
            let mut state_payload = Vec::new();
            g.save_recurrent_to(slot, &mut state_payload)?;
            self.put_state(&mut save, &tokens, &state_payload)?;
            Ok(())
        })();
        if let Err(err) = written {
            self.abort_segmented(&mut save);
            return Err(err);
        }

        let entry = self.finish_segmented(&mut save)?;
        Ok(entry)
    }

    /// Build the immutable addressing plan for a v2 restore under a short archive lock.
    ///
    /// This validates the entry and its `STRSTATE` header/token list/segment refs against the archive row, proves the
    /// content-addressed segment chain, and resolves each segment id to its store path. It deliberately does not read
    /// the recurrent payload or any segment payload: [`start_async_segmented_restore`] gives that work to a reader
    /// thread so the archive mutex is never held across the disk reads or the model thread's host→GPU copies.
    pub fn segmented_restore_plan(&self, entry: &ArchiveEntry) -> Result<SegmentedRestorePlan> {
        #[cfg(debug_assertions)]
        SEGMENTED_PLAN_BUILDS.with(|c| c.set(c.get() + 1));
        if entry.format != 2 {
            bail!(
                "slot archive: entry {} is format {}, not a segmented (format 2) entry",
                entry.id,
                entry.format
            );
        }
        if entry.n_tokens == 0 {
            bail!("slot archive: entry {} has no tokens", entry.id);
        }
        let state_path = entry
            .state_file
            .as_deref()
            .context("segmented entry has no state file")?
            .to_path_buf();
        let (header, state_segments, tokens) = read_state_manifest(&state_path)
            .with_context(|| format!("validating the state file of entry {}", entry.id))?;
        if header.fingerprint != entry.fingerprint {
            bail!(
                "slot archive: {} header fingerprint {:016x} does not match the entry {:016x}",
                state_path.display(),
                header.fingerprint,
                entry.fingerprint
            );
        }
        if header.owner != entry.owner {
            bail!(
                "slot archive: {} header owner {} does not match the entry owner {}",
                state_path.display(),
                header.owner,
                entry.owner
            );
        }
        if header.conversation.as_deref() != entry.conversation.as_deref() {
            bail!(
                "slot archive: {} header conversation {:?} does not match the entry {:?}",
                state_path.display(),
                header.conversation,
                entry.conversation
            );
        }
        if header.n_tokens != entry.n_tokens || tokens.len() != entry.n_tokens {
            bail!(
                "slot archive: {} has {} tokens, the entry has {}",
                state_path.display(),
                tokens.len(),
                entry.n_tokens
            );
        }
        // A v2 state file carries the ordered refs; a legacy v1 state file does not, so the manifest row is used.
        if !state_segments.is_empty() && state_segments != entry.segments {
            bail!(
                "slot archive: {} segment refs do not match the manifest row",
                state_path.display()
            );
        }
        if !segments_cover(&entry.segments, entry.n_tokens) {
            bail!(
                "slot archive: entry {} segment ranges are not a contiguous cover of its history",
                entry.id
            );
        }
        validate_segment_chain(entry.fingerprint, &entry.segments, &tokens)
            .with_context(|| format!("validating the segment chain of {}", entry.id))?;

        let mut segments = Vec::with_capacity(entry.segments.len());
        for segment in &entry.segments {
            let row = self
                .segments
                .segment(&segment.id)
                .with_context(|| format!("segment {} is missing from the store", segment.id))?;
            if row.n_tokens != segment.end - segment.start {
                bail!(
                    "slot archive: segment {} has {} tokens, the entry range [{}, {}) needs {}",
                    segment.id,
                    row.n_tokens,
                    segment.start,
                    segment.end,
                    segment.end - segment.start
                );
            }
            let meta = fs::metadata(&row.file)
                .with_context(|| format!("stat {}", row.file.display()))?;
            if !meta.is_file() {
                bail!("slot archive: segment {} is not a regular file", row.file.display());
            }
            segments.push(SegmentedRestoreSegment {
                id: segment.id.clone(),
                start: segment.start,
                end: segment.end,
                path: row.file.clone(),
            });
        }

        Ok(SegmentedRestorePlan {
            entry_id: entry.id.clone(),
            owner: header.owner,
            fingerprint: header.fingerprint,
            tokens,
            conversation: header.conversation.clone(),
            rope_offset: header.rope_offset,
            state_path,
            segments,
        })
    }

    /// Restore a v2 entry into the idle slot `slot` and return the number of restored tokens.
    ///
    /// The entry's recorded `owner` (the conversation owner) is installed; the caller's request owner is not used.
    /// `allow_evict` is deliberately not a parameter: an automatic restore never evicts a non-empty slot under a
    /// unified budget. Any error clears the target slot before returning, so the server can fall back to prefill.
    pub fn restore_segmented(
        &mut self,
        g: &mut GpuModel<'_>,
        slot: usize,
        entry: &ArchiveEntry,
    ) -> Result<usize> {
        let result = self.restore_segmented_inner(g, slot, entry);
        if result.is_err() {
            // A partially installed state must never be used, and an automatic restore failure means prefill.
            if let Err(err) = g.erase_slot(slot) {
                crate::say!("slot archive: clearing slot {slot} after a failed segmented restore: {err:#}");
            }
        }
        result
    }

    fn restore_segmented_inner(
        &mut self,
        g: &mut GpuModel<'_>,
        slot: usize,
        entry: &ArchiveEntry,
    ) -> Result<usize> {
        if entry.format != 2 {
            bail!(
                "slot archive: entry {} is format {}, not a segmented (format 2) entry",
                entry.id,
                entry.format
            );
        }
        if entry.n_tokens == 0 {
            bail!("slot archive: entry {} has no tokens", entry.id);
        }
        if entry.n_tokens > g.ctx() {
            bail!(
                "slot archive: entry {} has {} tokens, --ctx is {}",
                entry.id,
                entry.n_tokens,
                g.ctx()
            );
        }
        let fingerprint = g.slot_fingerprint();
        if entry.fingerprint != fingerprint {
            bail!(
                "slot archive: entry {} fingerprint {:016x} does not match this model {:016x}",
                entry.id,
                entry.fingerprint,
                fingerprint
            );
        }
        let state_file = entry
            .state_file
            .as_deref()
            .context("segmented entry has no state file")?;
        let (header, state_segments, tokens, state_payload) = read_state_file(state_file)?;
        if header.fingerprint != entry.fingerprint {
            bail!(
                "slot archive: {} header fingerprint {:016x} does not match the entry {:016x}",
                state_file.display(),
                header.fingerprint,
                entry.fingerprint
            );
        }
        if header.owner != entry.owner {
            bail!(
                "slot archive: {} header owner {} does not match the entry owner {}",
                state_file.display(),
                header.owner,
                entry.owner
            );
        }
        if header.n_tokens != entry.n_tokens || tokens.len() != entry.n_tokens {
            bail!(
                "slot archive: {} has {} tokens, the entry has {}",
                state_file.display(),
                tokens.len(),
                entry.n_tokens
            );
        }
        // A v2 state file carries the ordered refs; a legacy v1 state file does not, so the manifest row is used.
        if !state_segments.is_empty() && state_segments != entry.segments {
            bail!(
                "slot archive: {} segment refs do not match the manifest row",
                state_file.display()
            );
        }
        if !segments_cover(&entry.segments, entry.n_tokens) {
            bail!("slot archive: entry {} segment ranges are not a contiguous cover of its history", entry.id);
        }
        validate_segment_chain(entry.fingerprint, &entry.segments, &tokens)
            .with_context(|| format!("validating the segment chain of {}", entry.id))?;

        // Capacity/unified growth first; never evicts (automatic restore). This does not touch the file.
        g.prepare_segmented_restore(slot, tokens.len(), false)?;
        for segment in &entry.segments {
            let payload = self.segments.get_checked(&segment.id, &tokens[segment.start..segment.end])?;
            let mut reader = &payload[..];
            g.restore_kv_segment(slot, segment.start, segment.end, &mut reader)?;
        }
        let mut payload = &state_payload[..];
        let consumed = g.restore_recurrent_from(slot, &mut payload)?;
        if consumed != state_payload.len() as u64 {
            bail!(
                "slot archive: {} recurrent payload is {} bytes, {} were consumed",
                state_file.display(),
                state_payload.len(),
                consumed
            );
        }
        g.finish_segmented_restore(slot, &tokens, entry.owner, entry.conversation.as_deref(), header.rope_offset)?;
        Ok(tokens.len())
    }

    /// Drop every reference in `ids`, logging (but not failing) a manifest write error: an over-counted ref is
    /// safe, a dangling entry is not.
    fn release_segments(&mut self, ids: &[String]) {
        for id in ids.iter().rev() {
            if let Err(err) = self.segments.unref(id) {
                crate::say!("slot archive: releasing segment {id}: {err:#}");
            }
        }
    }

    /// Longest entry whose token history is an exact prefix of `tokens[..keep]`, with the same owner and
    /// fingerprint and `n_tokens <= ctx`. Increments the hit/miss counters.
    pub fn lookup(&mut self, owner: u64, tokens: &[u32], keep: usize, fingerprint: u64, ctx: usize) -> Result<Option<ArchiveEntry>> {
        let found = self.lookup_match(owner, tokens, keep, fingerprint, ctx)?;
        if found.is_some() {
            self.stats.hits += 1;
        } else {
            self.stats.misses += 1;
        }
        Ok(found)
    }

    /// Same exact lookup as [`Archive::lookup`], but also takes a transient [`Lease`] on the match before
    /// returning it. The lease protects the entry from `DELETE` and GC until the guard is dropped.
    ///
    /// A miss increments the same counter as [`Archive::lookup`].
    pub fn lookup_leased(&mut self, owner: u64, tokens: &[u32], keep: usize, fingerprint: u64, ctx: usize) -> Result<Option<(ArchiveEntry, Lease)>> {
        self.lookup_leased_conv(owner, None, tokens, keep, fingerprint, ctx)
    }

    /// Conversation-scoped version of [`Archive::lookup_leased`]. Only entries whose manifest conversation is
    /// exactly `conversation` (including `None` matching only unscoped entries) can be returned.
    pub fn lookup_leased_conv(
        &mut self,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        keep: usize,
        fingerprint: u64,
        ctx: usize,
    ) -> Result<Option<(ArchiveEntry, Lease)>> {
        let Some(entry) = self.lookup_match_conv(owner, conversation, tokens, keep, fingerprint, ctx)? else {
            self.stats.misses += 1;
            return Ok(None);
        };
        self.stats.hits += 1;
        let lease = self.add_lease(&entry.id);
        Ok(Some((entry, lease)))
    }

    /// Exact full-boundary leased lookup for L3 preservation during an automatic archive restore.
    ///
    /// Unlike [`Archive::lookup_leased_conv`], which matches the longest saved prefix of an incoming request, this
    /// matches only a committed format-2 entry whose complete token history equals `tokens`, with the exact owner,
    /// optional conversation bucket, model fingerprint and a validated zero-rope `STRSTATE` state header plus
    /// segment plan. An in-flight spill reservation is never exposed (it is not in the committed `entries`), and a
    /// structurally corrupt/incomplete entry, non-zero rope offset or any mismatch returns `Ok(None)`. On a hit the
    /// entry is touched and a [`Lease`] is returned that blocks `DELETE`/GC until dropped. Request lookup hit/miss
    /// counters are not changed.
    pub fn lookup_exact_leased_conv(
        &mut self,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        fingerprint: u64,
    ) -> Result<Option<(ArchiveEntry, Lease)>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let hash = prefix_hash(tokens);
        let mut candidates: Vec<String> = self
            .entries
            .values()
            .filter(|e| {
                e.format == 2
                    && e.owner == owner
                    && e.fingerprint == fingerprint
                    && e.n_tokens == tokens.len()
                    && e.prefix_hash == hash
                    && conversation_matches(e, conversation)
            })
            .map(|e| e.id.clone())
            .collect();
        candidates.sort();
        for id in candidates {
            let Some(entry) = self.entries.get(&id).cloned() else { continue };
            let plan = match self.segmented_restore_plan(&entry) {
                Ok(plan) => plan,
                Err(err) => {
                    crate::detail!("slot archive: exact preservation lookup rejected {id}: {err:#}");
                    continue;
                }
            };
            if plan.owner != owner
                || plan.fingerprint != fingerprint
                || plan.conversation.as_deref() != conversation
                || plan.rope_offset != 0
                || plan.tokens.as_slice() != tokens
            {
                continue;
            }
            let used = now_ms();
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.last_used_ms = used;
                let cloned = entry.clone();
                self.note_touch(&id, used);
                let lease = self.add_lease(&id);
                return Ok(Some((cloned, lease)));
            }
        }
        Ok(None)
    }

    /// Take a lease on an existing entry. `None` when no entry with `id` is currently indexed.
    pub fn lease(&mut self, id: &str) -> Option<Lease> {
        if !self.entries.contains_key(id) {
            return None;
        }
        Some(self.add_lease(id))
    }

    /// Number of live leases on `id` (0 when the entry is unleased or unknown).
    pub fn leases(&self, id: &str) -> usize {
        self.lease_table().get(id).copied().unwrap_or(0)
    }

    fn lease_table(&self) -> MutexGuard<'_, BTreeMap<String, usize>> {
        self.leases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Register one lease. Drop ignores missing ids, so registering before the entry is inserted is harmless.
    fn add_lease(&self, id: &str) -> Lease {
        *self.lease_table().entry(id.to_string()).or_insert(0) += 1;
        Lease { id: id.to_string(), leases: Arc::clone(&self.leases) }
    }

    /// The shared body of [`Archive::lookup`] and [`Archive::lookup_leased`]: unscoped exact prefix match and
    /// LRU touch, without hit/miss accounting.
    fn lookup_match(&mut self, owner: u64, tokens: &[u32], keep: usize, fingerprint: u64, ctx: usize) -> Result<Option<ArchiveEntry>> {
        self.lookup_match_conv(owner, None, tokens, keep, fingerprint, ctx)
    }

    /// The shared body of the conversation-scoped lookups. `Some(id)` only matches entries with the same
    /// `Some(id)`; `None` only matches entries with no conversation.
    fn lookup_match_conv(
        &mut self,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        keep: usize,
        fingerprint: u64,
        ctx: usize,
    ) -> Result<Option<ArchiveEntry>> {
        let n_max = keep.min(ctx).min(tokens.len());
        let mut candidates: Vec<(usize, String)> = self
            .entries
            .values()
            .filter(|e| {
                e.owner == owner
                    && e.fingerprint == fingerprint
                    && e.n_tokens <= n_max
                    && conversation_matches(e, conversation)
            })
            .map(|e| (e.n_tokens, e.id.clone()))
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // Hash each distinct prefix length once; the hash is only a cheap candidate filter.
        let mut hashes: BTreeMap<usize, u64> = BTreeMap::new();
        for &(n, _) in &candidates {
            hashes.entry(n).or_insert_with(|| prefix_hash(&tokens[..n]));
        }

        for (n, id) in candidates {
            let Some(entry) = self.entries.get(&id) else { continue };
            if entry.prefix_hash != hashes[&n] {
                continue;
            }
            // Hash match: prove it with the saved token list (the file header for v1, the state file for v2).
            let exact = match read_entry_tokens(entry) {
                Ok(saved) => saved.len() == n && saved == tokens[..n],
                Err(err) => {
                    crate::say!("slot archive: cannot read the tokens of {}: {err:#}", entry.id);
                    false
                }
            };
            if !exact {
                continue;
            }
            let used = now_ms();
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.last_used_ms = used;
                let cloned = entry.clone();
                self.note_touch(&id, used);
                return Ok(Some(cloned));
            }
        }

        Ok(None)
    }

    /// Longest unscoped entry whose history is a hash-prefix of `tokens` (same owner/fingerprint). Hash only:
    /// used for the `min-delta` heuristic, never to authorize a restore.
    pub fn longest_prefix(&self, owner: u64, tokens: &[u32], fingerprint: u64) -> Option<ArchiveEntry> {
        self.longest_prefix_conv(owner, None, tokens, fingerprint)
    }

    /// Conversation-scoped version of [`Archive::longest_prefix`], also used for `commit_save_conv` lineage.
    pub fn longest_prefix_conv(
        &self,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        fingerprint: u64,
    ) -> Option<ArchiveEntry> {
        let mut hashes: BTreeMap<usize, u64> = BTreeMap::new();
        let mut best: Option<&ArchiveEntry> = None;
        for entry in self
            .entries
            .values()
            .filter(|e| {
                e.owner == owner
                    && e.fingerprint == fingerprint
                    && e.n_tokens <= tokens.len()
                    && conversation_matches(e, conversation)
            })
        {
            let hash = *hashes
                .entry(entry.n_tokens)
                .or_insert_with(|| prefix_hash(&tokens[..entry.n_tokens]));
            if entry.prefix_hash == hash
                && best.is_none_or(|b| entry.n_tokens > b.n_tokens)
            {
                best = Some(entry);
            }
        }
        best.cloned()
    }

    /// Mark an entry as used now (LRU). No-op when it disappeared.
    ///
    /// This is cheap: it updates memory and a bounded pending-touch map; the journal is written only when the
    /// batch fills, the flush interval elapses, or [`Archive::flush`]/[`Archive::compact`]/GC runs. A crash can
    /// therefore lose recent LRU hints, never an entry.
    pub fn touch(&mut self, id: &str) {
        let used = now_ms();
        let Some(entry) = self.entries.get_mut(id) else { return };
        entry.last_used_ms = used;
        self.note_touch(id, used);
    }

    /// Delete an entry, its state/slot file and (for v2) its segment references. Returns the freed logical bytes.
    ///
    /// An entry with live [`Lease`]s is not deleted: the caller gets an error and should retry after the restore
    /// or save that holds it completes. Missing files are tolerated; a state file that cannot be unlinked keeps the
    /// entry so a later GC can retry.
    pub fn delete(&mut self, id: &str) -> Result<u64> {
        let Some(entry) = self.entries.get(id).cloned() else { return Ok(0) };
        let held = self.leases(id);
        if held > 0 {
            bail!(
                "slot archive: entry {id} is leased by {held} in-flight operation(s); retry after it completes"
            );
        }
        if self.spill_reservations.contains_key(id) {
            bail!("slot archive: entry {id} has an in-flight spill reservation; retry after it completes");
        }
        self.remove_entry_data(&entry, true)?;
        let record = JournalOp::Delete { v: JOURNAL_VERSION, id: id.to_string() };
        if let Err(err) = self.append_journal(&record) {
            // The data is already gone; a stale journal row is harmless because startup validation drops it.
            crate::say!("slot archive: journaling the deletion of {id}: {err:#}");
        }
        self.entries.remove(id);
        self.maybe_compact();
        Ok(entry.bytes)
    }

    /// Evict unusable entries first, then (only when over the target) prune lineages per `versions` and evict
    /// unpinned LRU entries until `used_bytes <= budget - RESERVE_BYTES`.
    pub fn gc(&mut self) -> Result<GcReport> {
        let limit = self.cfg.budget_bytes.saturating_sub(RESERVE_BYTES);
        let mut report = GcReport::default();
        let mut changed = false;

        // TTL: remove unpinned idle entries before any budget work. Leased entries are skipped by
        // `evict_entry`; a future `last_used_ms` saturates to a zero age.
        if self.ttl_ms > 0 {
            let now = now_ms();
            let expired: Vec<String> = self
                .entries
                .values()
                .filter(|e| self.ttl_expired(e, now))
                .map(|e| e.id.clone())
                .collect();
            for id in expired {
                if let Some(freed) = self.evict_entry(&id) {
                    report.evicted += 1;
                    report.expired += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    self.stats.expired = self.stats.expired.saturating_add(1);
                    changed = true;
                }
            }
        }

        // Unusable: the manifest row points at a missing file (or, for v2, a missing segment). (Foreign
        // fingerprints are not identifiable without a current fingerprint argument, so they are only evicted by
        // the LRU pass.)
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        for id in ids {
            match self.entry_data_present(&self.entries[&id]) {
                Ok(true) => {}
                Ok(false) => {
                    if let Some(freed) = self.evict_entry(&id) {
                        report.evicted += 1;
                        report.freed_bytes = report.freed_bytes.saturating_add(freed);
                        changed = true;
                    }
                }
                Err(err) => {
                    // Inconclusive stat: keep the entry (and its segment refs) for a later GC.
                    crate::say!("slot archive: cannot verify {id}: {err:#}; keeping it for a later GC");
                }
            }
        }

        let mut used = self.used_bytes();
        if used > limit {
            // Lazy lineage policy: `versions` is applied only when the archive is over its target.
            let (pruned, pruned_bytes) = self.prune_all_lineages();
            if pruned > 0 {
                report.evicted += pruned;
                report.freed_bytes = report.freed_bytes.saturating_add(pruned_bytes);
                changed = true;
            }
            used = self.used_bytes();
            let mut candidates: Vec<(u64, String)> = self
                .entries
                .values()
                .filter(|e| !e.pinned)
                .map(|e| (e.last_used_ms, e.id.clone()))
                .collect();
            candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, id) in candidates {
                if used <= limit {
                    break;
                }
                if let Some(freed) = self.evict_entry(&id) {
                    report.evicted += 1;
                    report.freed_bytes = report.freed_bytes.saturating_add(freed);
                    used = used.saturating_sub(freed);
                    changed = true;
                }
            }
        }

        if changed || !self.pending_touches.is_empty() || self.journal_records > 0 {
            // GC is a natural compaction point: it settles the LRU touches and folds the journal into the snapshot.
            self.compact()?;
        }
        // Entry references are gone; drop the zero-ref segment files in the same pass. Rows still referenced by a
        // v2 entry stay, so a shared segment survives until its last entry goes.
        if let Err(err) = self.segments.gc() {
            crate::say!("slot archive: segment GC failed: {err:#}");
        }
        Ok(report)
    }

    pub fn note_restore(&mut self) {
        self.stats.restores += 1;
    }

    pub fn note_failure(&mut self) {
        self.stats.failures += 1;
    }

    fn used_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.bytes).sum()
    }

    /// True when `entry` is subject to an enabled TTL and has been idle longer than it. Pinned entries never
    /// expire; a `last_used_ms` in the future (clock skew) is treated as just used.
    fn ttl_expired(&self, entry: &ArchiveEntry, now: u64) -> bool {
        self.ttl_ms > 0
            && !entry.pinned
            && now.saturating_sub(entry.last_used_ms) > self.ttl_ms
    }

    /// Remove an entry, its file(s) and its v2 segment references. `None` when the state/slot file could not be
    /// unlinked (the entry is kept) or when the entry is leased (GC must never pull a file out from under an
    /// in-flight restore). Segment reference releases are best effort: an over-counted ref leaks disk but never
    /// leaves an entry pointing at a missing segment.
    fn evict_entry(&mut self, id: &str) -> Option<u64> {
        if self.leases(id) > 0 || self.spill_reservations.contains_key(id) {
            return None;
        }
        let entry = self.entries.get(id)?.clone();
        if let Err(err) = self.remove_entry_data(&entry, false) {
            crate::say!("slot archive: keeping {id}: {err:#}");
            return None;
        }
        self.entries.remove(id);
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        Some(entry.bytes)
    }

    /// Release a v2 entry's segment references, remove its state file, and then remove a v1 entry's slot file.
    ///
    /// For v2 the order is segments first, then the state file: a crash between the two leaves a state file
    /// without references (harmless, GC'd/adopted later), never an entry whose segments are already gone. A state
    /// file that cannot be unlinked is logged and left as an orphan; the entry is still removed, because it has
    /// already released its segment references and must not survive pointing at them. A v1 unlink error in `strict`
    /// mode (explicit DELETE) keeps the entry, as before.
    fn remove_entry_data(&mut self, entry: &ArchiveEntry, strict: bool) -> Result<()> {
        // The sidecar belongs to the entry, not to the payload: both explicit delete and GC must remove it so a
        // later rebuild cannot resurrect a pin/lineage for a file that is gone.
        remove_recovery_meta(&self.cfg.dir, &entry.id);
        if entry.format == 2 {
            for segment in entry.segments.iter().rev() {
                if let Err(err) = self.segments.unref(&segment.id) {
                    crate::say!("slot archive: releasing segment {} of {}: {err:#}", segment.id, entry.id);
                }
            }
            let path = entry.state_file.as_deref().unwrap_or(&entry.file);
            remove_file_if_present(path, false)?;
        } else {
            remove_file_if_present(&entry.file, strict)?;
        }
        Ok(())
    }

    /// True when every file an entry needs is present: its slot/state file and, for v2, each segment row and file.
    /// An operational stat error is returned as `Err` (inconclusive), so callers must not evict or replace the
    /// entry; a confirmed missing file is a definitive `Ok(false)`.
    fn entry_data_present(&self, entry: &ArchiveEntry) -> Result<bool> {
        #[cfg(test)]
        if slot_segments::test_fault::take(slot_segments::test_fault::Point::EntryStat) {
            return Err(slot_segments::test_fault::io_error());
        }
        let file = if entry.format == 2 {
            entry.state_file.as_deref().unwrap_or(&entry.file)
        } else {
            &entry.file
        };
        let meta = match fs::metadata(file) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(err).with_context(|| format!("stat {}", file.display())),
        };
        if !meta.is_file() {
            return Ok(false);
        }
        if entry.format == 2 {
            for segment in &entry.segments {
                let Some(row) = self.segments.segment(&segment.id) else { return Ok(false) };
                match fs::metadata(&row.file) {
                    Ok(meta) if meta.is_file() => {}
                    Ok(_) => return Ok(false),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                    Err(err) => {
                        return Err(err).with_context(|| format!("stat {}", row.file.display()));
                    }
                }
            }
        }
        Ok(true)
    }

    /// Apply the `versions` policy to the lineage of `leaf_id`.
    ///
    /// `versions <= 1` keeps only the leaf: walk up the parent chain and delete every ancestor that has no
    /// other child. For `versions > 1`, the newest `versions` entries of the lineage are kept and the chain
    /// above them is pruned the same way. The walk stops at the first ancestor that is shared with another
    /// branch, because deleting it would corrupt that branch's lineage, and at a pinned ancestor, which must
    /// never be evicted by any GC path.
    ///
    /// This is the lazy lineage policy: it runs only from [`Archive::gc`] and the budget-pressure branch of
    /// [`Archive::commit_save`], never from a normal commit. Returns the number of entries removed and their
    /// logical bytes.
    fn prune_lineage(&mut self, leaf_id: &str) -> (usize, u64) {
        let versions = self.cfg.versions.max(1);
        let mut evicted = 0usize;
        let mut freed = 0u64;
        let mut child = leaf_id.to_string();
        let mut next = self.entries.get(leaf_id).and_then(|e| e.parent.clone());
        let mut depth = 1usize;
        while let Some(parent_id) = next {
            let Some(parent) = self.entries.get(&parent_id) else { break };
            // A pin protects an entry from every GC path, including lineage pruning. Do not evict a pinned
            // ancestor and do not walk past it into its own ancestors: that would leave its lineage broken.
            if parent.pinned || self.spill_reservations.contains_key(&parent_id) {
                break;
            }
            next = parent.parent.clone();
            let shared = self
                .entries
                .values()
                .any(|e| e.id != child && e.parent.as_deref() == Some(parent_id.as_str()));
            if shared {
                break;
            }
            if depth >= versions {
                if let Some(bytes) = self.evict_entry(&parent_id) {
                    evicted += 1;
                    freed = freed.saturating_add(bytes);
                }
            }
            child = parent_id;
            depth += 1;
        }
        (evicted, freed)
    }

    /// Apply the `versions` policy to every lineage. Only used when the budget is under pressure.
    fn prune_all_lineages(&mut self) -> (usize, u64) {
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        let mut evicted = 0usize;
        let mut freed = 0u64;
        for id in ids {
            if self.entries.contains_key(&id) {
                let (count, bytes) = self.prune_lineage(&id);
                evicted += count;
                freed = freed.saturating_add(bytes);
            }
        }
        (evicted, freed)
    }

    /// Build one manifest row from an in-memory entry.
    fn manifest_row(&self, e: &ArchiveEntry) -> ManifestEntry {
        ManifestEntry {
            id: e.id.clone(),
            file: relative_string(&self.cfg.dir, &e.file),
            state_file: e
                .state_file
                .as_deref()
                .map(|path| relative_string(&self.cfg.dir, path)),
            segments: e.segments.clone(),
            bytes: e.bytes,
            n_tokens: e.n_tokens,
            owner: e.owner,
            conversation: e.conversation.clone(),
            fingerprint: format!("{:016x}", e.fingerprint),
            prefix_hash: format!("{:016x}", e.prefix_hash),
            created_ms: e.created_ms,
            last_used_ms: e.last_used_ms,
            parent: e.parent.clone(),
            pinned: e.pinned,
            reason: e.reason.clone(),
            format: e.format,
        }
    }

    /// Append one record to `manifest.log` and fsync it. A partial write is truncated back to the previous
    /// length, so a reader never sees a malformed record in the middle of the journal.
    fn append_journal(&mut self, op: &JournalOp) -> Result<()> {
        ensure_dir(&self.cfg.dir)?;
        let path = self.cfg.dir.join(JOURNAL);
        let mut line = serde_json::to_vec(op).context("serializing the archive journal record")?;
        line.push(b'\n');
        let existed = path.exists();
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let before = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        let write = (|| -> Result<()> {
            file.write_all(&line).context("writing the archive journal")?;
            file.sync_data().context("syncing the archive journal")?;
            Ok(())
        })();
        if let Err(err) = write {
            let _ = file.set_len(before);
            return Err(err);
        }
        drop(file);
        if !existed {
            fsync_dir(&self.cfg.dir);
        }
        self.journal_bytes = before.saturating_add(line.len() as u64);
        self.journal_records += 1;
        Ok(())
    }

    /// Truncate `manifest.log` after its records have been folded into `manifest.json`. Best effort: a failure
    /// leaves an idempotent journal behind, which a later open replays onto the new snapshot.
    fn clear_journal(&mut self) {
        let path = self.cfg.dir.join(JOURNAL);
        match fs::OpenOptions::new().write(true).truncate(true).open(&path) {
            Ok(file) => {
                if let Err(err) = file.sync_all() {
                    crate::say!("slot archive: syncing the cleared journal: {err:#}");
                }
                fsync_dir(&self.cfg.dir);
                self.journal_bytes = 0;
                self.journal_records = 0;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.journal_bytes = 0;
                self.journal_records = 0;
            }
            Err(err) => {
                crate::say!("slot archive: clearing the journal {}: {err:#}", path.display());
            }
        }
    }

    /// Compact when the journal has grown to the size of the snapshot, at a record cap, or eagerly for a small
    /// archive so operators and external tools see a current `manifest.json`. Errors are logged: the mutation is
    /// already durable in the journal, so a failed compaction must not fail the caller.
    fn maybe_compact(&mut self) {
        if self.entries.len() <= EAGER_COMPACT_ENTRIES || self.journal_is_large() {
            if let Err(err) = self.compact() {
                crate::say!("slot archive: manifest compaction failed: {err:#}");
            }
        }
    }

    /// True when the journal has grown to the snapshot size or the record cap. Used by the touch path, which
    /// must not rewrite the snapshot just because the archive is small.
    fn journal_is_large(&self) -> bool {
        self.journal_bytes >= self.manifest_bytes || self.journal_records >= JOURNAL_COMPACT_RECORDS
    }

    /// Make pending LRU touches durable by appending them to the journal. This does not rewrite `manifest.json`;
    /// the next structural compaction folds them into the snapshot.
    pub fn flush(&mut self) -> Result<()> {
        self.flush_touches(true)
    }

    /// Write the full compacted snapshot and clear the journal. This is the explicit "compact now" operation; it
    /// is also used by GC and by the adaptive policy in [`Archive::maybe_compact`].
    pub fn compact(&mut self) -> Result<()> {
        ensure_dir(&self.cfg.dir)?;
        let manifest = ManifestFile {
            version: MANIFEST_VERSION,
            entries: self
                .entries
                .values()
                .map(|entry| self.manifest_row(entry))
                .collect(),
        };
        let data = serde_json::to_vec(&manifest).context("serializing the archive manifest")?;
        write_atomic(&self.cfg.dir, &data)?;
        self.manifest_bytes = data.len() as u64;
        self.pending_touches.clear();
        self.last_touch_flush_ms = now_ms();
        self.clear_journal();
        // Keep the second manifest in step when the archive is compacted, so a direct reader sees recent segment
        // rows too. A failure here is logged: the segment journal is still replayable.
        if let Err(err) = self.segments.compact() {
            crate::say!("slot archive: segment manifest compaction failed: {err:#}");
        }
        Ok(())
    }

    /// Append the pending touch batch. `force` ignores the interval/count thresholds (used by `flush`, GC and
    /// `Drop`).
    fn flush_touches(&mut self, force: bool) -> Result<()> {
        if self.pending_touches.is_empty() {
            return Ok(());
        }
        let now = now_ms();
        if !force
            && self.pending_touches.len() < TOUCH_FLUSH_MAX
            && now.saturating_sub(self.last_touch_flush_ms) < TOUCH_FLUSH_INTERVAL_MS
        {
            return Ok(());
        }
        let touches: Vec<TouchRow> = self
            .pending_touches
            .iter()
            .map(|(id, last_used_ms)| TouchRow { id: id.clone(), last_used_ms: *last_used_ms })
            .collect();
        let op = JournalOp::Touch { v: JOURNAL_VERSION, touches };
        self.append_journal(&op)?;
        self.pending_touches.clear();
        self.last_touch_flush_ms = now;
        // A pure-touch workload must also have a bound: fold the journal in when it reaches the snapshot size.
        if self.journal_is_large() {
            if let Err(err) = self.compact() {
                crate::say!("slot archive: manifest compaction after touch flush failed: {err:#}");
            }
        }
        Ok(())
    }

    /// Cheap in-memory LRU update plus the bounded batch policy.
    fn note_touch(&mut self, id: &str, used: u64) {
        self.pending_touches.insert(id.to_string(), used);
        let due = self.pending_touches.len() >= TOUCH_FLUSH_MAX
            || used.saturating_sub(self.last_touch_flush_ms) >= TOUCH_FLUSH_INTERVAL_MS;
        if due {
            if let Err(err) = self.flush_touches(true) {
                crate::say!("slot archive: flushing LRU touches: {err:#}");
            }
        }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        // A clean shutdown should not lose recent LRU hints. Entries themselves are already durable.
        if let Err(err) = self.flush_touches(true) {
            crate::say!("slot archive: flushing LRU touches at shutdown: {err:#}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Async segmented saves
// ---------------------------------------------------------------------------------------------------------
//
// The model thread performs the GPU copies and sends opaque payloads over a bounded channel. A writer thread owns
// the archive: it takes the mutex only while one phase (begin/put/state/finish/abort) runs, never while the model
// thread is copying the next chunk. The sink therefore never touches the archive mutex or the disk. One automatic
// save at a time is assumed, as in the server design (docs/SLOT-ARCHIVE-PHASE2.md §5.3); two concurrent saves of the
// same content would both take segment references for the same entry.

/// Depth of the bounded model→writer channel: four payloads, so a slow disk stalls the model thread only after
/// roughly four segments are staged, exactly like the v1 async save ring.
const ASYNC_SEGMENT_RING: usize = 4;

/// The writer's failure, shared with the sink so every later `put`/`state`/`finish` reports the original error.
type SharedError = Arc<Mutex<Option<String>>>;

fn set_shared_error(shared: &SharedError, err: &anyhow::Error) {
    let mut slot = shared.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if slot.is_none() {
        *slot = Some(format!("{err:#}"));
    }
}

fn shared_error(shared: &SharedError) -> Option<anyhow::Error> {
    shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .map(|message| anyhow::anyhow!("{message}"))
}

// ---------------------------------------------------------------------------------------------------------
// Measurement-only profile of the automatic async segmented save. All of this lives behind an optional
// `Arc<Mutex<SaveProfile>>`: the production constructors pass `None`, so no timer or counter is allocated and the
// unsampled path skips the clock reads, branches and lock-free counter updates entirely. It is behaviourally
// identical to the pre-instrumentation save (the compiled bytes naturally differ). Only
// `start_async_segmented_save_profiled` opts in.
// ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum SavePhase { Begin, Segment, State, Finish, Abort }

#[derive(Clone, Copy, Debug)]
enum CmdKind { Begin, Segment, State, Finish }

/// Accumulated lock-acquire wait and lock-hold time for one phase.
#[derive(Clone, Debug, Default)]
pub struct PhaseStat {
    pub count: usize,
    pub wait_ns: u64,
    pub hold_ns: u64,
    pub wait_max_ns: u64,
    pub hold_max_ns: u64,
}

/// Accumulated producer-send time for one command type, including time blocked on a full ring.
#[derive(Clone, Debug, Default)]
pub struct SendStat {
    pub count: usize,
    pub send_ns: u64,
    pub blocked_ns: u64,
    pub full_events: usize,
    pub max_ns: u64,
    pub bytes: u64,
}

/// A snapshot of the measurement counters for one async save. Every field is zero unless the save was started
/// with `start_async_segmented_save_profiled`.
#[derive(Clone, Debug, Default)]
pub struct SaveProfile {
    pub begin: PhaseStat,
    pub segment: PhaseStat,
    pub state: PhaseStat,
    pub finish: PhaseStat,
    pub abort: PhaseStat,
    pub ch_begin: SendStat,
    pub ch_segment: SendStat,
    pub ch_state: SendStat,
    pub ch_finish: SendStat,
    /// Largest number of unprocessed commands observed in the four-message ring.
    pub high_water: usize,
    /// Number of commands currently staged (sends minus receives).
    pub in_flight: usize,
    /// Time from the start of `SegmentSink::finish` to the Finish command being queued.
    pub finish_send_ns: u64,
    /// Time blocked in `finish` waiting for the commit acknowledgement.
    pub ack_wait_ns: u64,
    /// Bytes and segment count of the committed entry.
    pub entry_bytes: u64,
    pub entry_segments: usize,
    /// Wall-clock instant when the Finish command was queued; paired with scheduler decode timestamps.
    pub commit_sent_at: Option<Instant>,
}

impl PhaseStat {
    fn add(&mut self, wait: Duration, hold: Duration) {
        let wait = wait.as_nanos() as u64;
        let hold = hold.as_nanos() as u64;
        self.count += 1;
        self.wait_ns = self.wait_ns.saturating_add(wait);
        self.hold_ns = self.hold_ns.saturating_add(hold);
        self.wait_max_ns = self.wait_max_ns.max(wait);
        self.hold_max_ns = self.hold_max_ns.max(hold);
    }
}

impl SendStat {
    fn add(&mut self, send: Duration, blocked: Duration, full: bool, bytes: usize) {
        let send = send.as_nanos() as u64;
        self.count += 1;
        self.send_ns = self.send_ns.saturating_add(send);
        self.blocked_ns = self.blocked_ns.saturating_add(blocked.as_nanos() as u64);
        self.full_events += usize::from(full);
        self.max_ns = self.max_ns.max(send);
        self.bytes = self.bytes.saturating_add(bytes as u64);
    }
}

type SharedProfile = Option<Arc<Mutex<SaveProfile>>>;

impl SaveProfile {
    fn phase(&mut self, phase: SavePhase, wait: Duration, hold: Duration) {
        match phase {
            SavePhase::Begin => self.begin.add(wait, hold),
            SavePhase::Segment => self.segment.add(wait, hold),
            SavePhase::State => self.state.add(wait, hold),
            SavePhase::Finish => self.finish.add(wait, hold),
            SavePhase::Abort => self.abort.add(wait, hold),
        }
    }
    fn send(&mut self, kind: CmdKind, send: Duration, blocked: Duration, full: bool, bytes: usize) {
        match kind {
            CmdKind::Begin => self.ch_begin.add(send, blocked, full, bytes),
            CmdKind::Segment => self.ch_segment.add(send, blocked, full, bytes),
            CmdKind::State => self.ch_state.add(send, blocked, full, bytes),
            CmdKind::Finish => self.ch_finish.add(send, blocked, full, bytes),
        }
        self.in_flight = self.in_flight.saturating_add(1);
        self.high_water = self.high_water.max(self.in_flight);
    }
    fn recv(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }
}

fn record_phase(profile: &SharedProfile, phase: SavePhase, wait: Duration, hold: Duration) {
    if let Some(p) = profile {
        p.lock().unwrap_or_else(|e| e.into_inner()).phase(phase, wait, hold);
    }
}

/// Take the archive lock, time how long that took and how long `f` held it, then record both under `profile`.
/// Production passes `None` and takes the unsampled fast path with no clock reads.
fn run_phase<T>(
    archive: &Arc<Mutex<Archive>>,
    profile: &SharedProfile,
    phase: SavePhase,
    f: impl FnOnce(&mut Archive) -> T,
) -> T {
    if profile.is_none() {
        return f(&mut *lock_archive(archive));
    }
    let t0 = Instant::now();
    let mut guard = lock_archive(archive);
    let wait = t0.elapsed();
    let t1 = Instant::now();
    let result = f(&mut *guard);
    let hold = t1.elapsed();
    drop(guard);
    record_phase(profile, phase, wait, hold);
    result
}

/// One command from the model thread to the segmented archive writer.
enum SaveCmd {
    Begin {
        tokens: Vec<u32>,
        owner: u64,
        fingerprint: u64,
        rope_offset: i32,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Segment {
        parent: Option<String>,
        tokens: Vec<u32>,
        payload: Vec<u8>,
    },
    State {
        tokens: Vec<u32>,
        payload: Vec<u8>,
    },
    Finish {
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Abort,
}

impl SaveCmd {
    /// Command class and payload bytes, used only by the profiled sink.
    fn measure(&self) -> (CmdKind, usize) {
        match self {
            SaveCmd::Begin { tokens, .. } => (CmdKind::Begin, tokens.len() * 4),
            SaveCmd::Segment { tokens, payload, .. } => (CmdKind::Segment, payload.len() + tokens.len() * 4),
            SaveCmd::State { tokens, payload } => (CmdKind::State, payload.len() + tokens.len() * 4),
            SaveCmd::Finish { .. } | SaveCmd::Abort => (CmdKind::Finish, 0),
        }
    }
}

/// The model-side [`SegmentSink`] for an async segmented save.
///
/// It only serializes the payload into the bounded channel and computes the content id of each segment (the same
/// deterministic id the archive store will use). It never locks the archive and never writes a file. Payload
/// sends block when the writer is [`ASYNC_SEGMENT_RING`] segments behind; that backpressure is deliberate.
///
/// Dropping the sink before [`SegmentSink::finish`] aborts the save: the writer removes the state file, releases the
/// segment references and commits no entry. After `finish` returns `Ok`, the entry is durable and can be restored
/// into a slot.
pub struct ChannelSegmentSink {
    tx: SyncSender<SaveCmd>,
    shared: SharedError,
    abort: Arc<AtomicBool>,
    fingerprint: u64,
    started: bool,
    finished: bool,
    /// Measurement-only; `None` for every production save.
    profile: SharedProfile,
}

impl ChannelSegmentSink {
    fn check(&self) -> Result<()> {
        if let Some(err) = shared_error(&self.shared) {
            return Err(err);
        }
        Ok(())
    }

    fn send(&mut self, cmd: SaveCmd) -> Result<()> {
        self.check()?;
        if self.profile.is_none() {
            if self.tx.send(cmd).is_err() {
                return Err(shared_error(&self.shared).unwrap_or_else(|| {
                    anyhow::anyhow!("segmented archive writer stopped")
                }));
            }
            return Ok(());
        }
        // Profiled path: detect a full ring with `try_send`, then fall back to the same blocking `send`.
        // Timing is taken at the sink only; it never touches the archive mutex.
        let (kind, bytes) = cmd.measure();
        let t0 = Instant::now();
        let mut blocked = Duration::ZERO;
        let mut full = false;
        let sent = match self.tx.try_send(cmd) {
            Ok(()) => true,
            Err(TrySendError::Full(cmd)) => {
                full = true;
                let tb = Instant::now();
                match self.tx.send(cmd) {
                    Ok(()) => {
                        blocked = tb.elapsed();
                        true
                    }
                    Err(_) => false,
                }
            }
            Err(TrySendError::Disconnected(_)) => false,
        };
        let send = t0.elapsed();
        if let Some(p) = &self.profile {
            p.lock().unwrap_or_else(|e| e.into_inner()).send(kind, send, blocked, full, bytes);
        }
        if sent {
            Ok(())
        } else {
            Err(shared_error(&self.shared).unwrap_or_else(|| {
                anyhow::anyhow!("segmented archive writer stopped")
            }))
        }
    }

    /// Queue the commit without waiting for its acknowledgement. The caller must join the
    /// [`AsyncSegmentedSave`] to observe the result; the multi-slot checkpoint uses this so the model thread can
    /// service other decode slots while the writer commits. The ordinary [`SegmentSink::finish`] behaviour is
    /// unchanged.
    pub fn finish_deferred(&mut self) -> Result<()> {
        if !self.started {
            bail!("slot archive: segmented sink finish before begin");
        }
        if self.finished {
            bail!("slot archive: segmented sink finish called twice");
        }
        self.check()?;
        let (reply, _ack) = sync_channel(1);
        self.finished = true;
        let t = Instant::now();
        if let Some(p) = &self.profile {
            p.lock().unwrap_or_else(|e| e.into_inner()).commit_sent_at = Some(t);
        }
        let sent = self.send(SaveCmd::Finish { reply });
        if let Some(p) = &self.profile {
            p.lock().unwrap_or_else(|e| e.into_inner()).finish_send_ns = t.elapsed().as_nanos() as u64;
        }
        sent
    }
}

impl SegmentSink for ChannelSegmentSink {
    fn begin(
        &mut self,
        tokens: &[u32],
        owner: u64,
        fingerprint: u64,
        rope_offset: i32,
    ) -> Result<()> {
        if self.started {
            bail!("slot archive: segmented sink begin called twice");
        }
        if self.finished {
            bail!("slot archive: segmented sink already finished");
        }
        self.check()?;
        let (reply, ack) = sync_channel(1);
        self.send(SaveCmd::Begin {
            tokens: tokens.to_vec(),
            owner,
            fingerprint,
            rope_offset,
            reply,
        })?;
        match ack.recv() {
            Ok(Ok(())) => {
                self.fingerprint = fingerprint;
                self.started = true;
                Ok(())
            }
            Ok(Err(err)) => Err(anyhow::anyhow!("{err}")),
            Err(_) => Err(shared_error(&self.shared).unwrap_or_else(|| {
                anyhow::anyhow!("segmented archive writer stopped during begin")
            })),
        }
    }

    fn put(&mut self, parent: Option<&str>, tokens: &[u32], payload: &[u8]) -> Result<String> {
        if !self.started {
            bail!("slot archive: segmented sink put before begin");
        }
        if self.finished {
            bail!("slot archive: segmented sink put after finish");
        }
        self.check()?;
        // The id is content-addressed and does not depend on the writer having processed the payload yet.
        let id = slot_segments::segment_id(self.fingerprint, parent, tokens);
        self.send(SaveCmd::Segment {
            parent: parent.map(str::to_string),
            tokens: tokens.to_vec(),
            payload: payload.to_vec(),
        })?;
        Ok(id)
    }

    fn state(&mut self, tokens: &[u32], payload: &[u8]) -> Result<()> {
        if !self.started {
            bail!("slot archive: segmented sink state before begin");
        }
        if self.finished {
            bail!("slot archive: segmented sink state after finish");
        }
        self.check()?;
        self.send(SaveCmd::State {
            tokens: tokens.to_vec(),
            payload: payload.to_vec(),
        })
    }

    fn finish(&mut self) -> Result<()> {
        if !self.started {
            bail!("slot archive: segmented sink finish before begin");
        }
        if self.finished {
            bail!("slot archive: segmented sink finish called twice");
        }
        self.check()?;
        let (reply, ack) = sync_channel(1);
        // Set `finished` before waiting: an error means the writer aborted, so Drop must not send another Abort.
        self.finished = true;
        let t = Instant::now();
        if let Some(p) = &self.profile {
            p.lock().unwrap_or_else(|e| e.into_inner()).commit_sent_at = Some(t);
        }
        let sent = self.send(SaveCmd::Finish { reply });
        let send = t.elapsed();
        if let Err(err) = sent {
            if let Some(p) = &self.profile {
                p.lock().unwrap_or_else(|e| e.into_inner()).finish_send_ns = send.as_nanos() as u64;
            }
            return Err(err);
        }
        let t = Instant::now();
        let result = match ack.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(anyhow::anyhow!("{err}")),
            Err(_) => Err(shared_error(&self.shared).unwrap_or_else(|| {
                anyhow::anyhow!("segmented archive writer stopped before the commit")
            })),
        };
        if let Some(p) = &self.profile {
            let mut g = p.lock().unwrap_or_else(|e| e.into_inner());
            g.finish_send_ns = send.as_nanos() as u64;
            g.ack_wait_ns = t.elapsed().as_nanos() as u64;
        }
        result
    }
}

impl Drop for ChannelSegmentSink {
    fn drop(&mut self) {
        if !self.started || self.finished {
            return;
        }
        // Prompt the writer even if the channel is full; it also checks the shared flag on every iteration.
        self.abort.store(true, Ordering::Relaxed);
        match self.tx.try_send(SaveCmd::Abort) {
            Ok(()) | Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {}
        }
    }
}

/// Handle for an in-flight async segmented save. [`Self::join`] waits for the writer's commit and returns the
/// committed entry.
///
/// Dropping the handle does not abort the save (the sink does). Do not hold the archive mutex while joining: the
/// writer needs it to finish.
pub struct AsyncSegmentedSave {
    handle: Option<JoinHandle<Result<ArchiveEntry>>>,
}

impl AsyncSegmentedSave {
    /// Whether the writer thread has exited, i.e. the commit (or abort cleanup) is done. A caller that can do useful
    /// work while the writer commits polls this instead of blocking in [`Self::join`].
    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| h.is_finished())
    }

    /// Wait for the writer thread and return the committed entry. Every writer or commit error is returned here, in
    /// addition to being surfaced through the sink.
    pub fn join(mut self) -> Result<ArchiveEntry> {
        let Some(handle) = self.handle.take() else {
            bail!("slot archive: async segmented save already joined");
        };
        match handle.join() {
            Ok(result) => result,
            Err(_) => Err(anyhow::anyhow!("slot archive: segmented writer thread panicked")),
        }
    }
}

/// Start an async segmented save writer for `archive`.
///
/// The returned [`ChannelSegmentSink`] implements [`crate::gpu_model::SegmentSink`] and is `Send`; pass it to
/// [`GpuModel::save_segmented_to`](crate::gpu_model::GpuModel::save_segmented_to). The writer thread takes the
/// archive mutex only while a phase runs and commits on `finish`; [`AsyncSegmentedSave::join`] returns that entry.
/// `owner` must match the owner passed to the GPU save; `reason` is stored in the entry.
///
/// Errors in any phase, including the commit, are retained in the sink (so later `put`/`state`/`finish` calls fail
/// with the original cause) and returned by `join`. Aborting (dropping the sink before `finish`, or a writer error)
/// removes the state file and releases the segment references, leaving no entry.
pub fn start_async_segmented_save(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    reason: &str,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave)> {
    start_async_segmented_save_conv(archive, owner, None, reason)
}

/// Conversation-scoped version of [`start_async_segmented_save`]. The scope is carried to the writer thread and
/// persisted in the state file and the manifest; passing `None` keeps the legacy unscoped behavior.
pub fn start_async_segmented_save_conv(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    conversation: Option<&str>,
    reason: &str,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave)> {
    start_async_segmented_save_inner(archive, owner, conversation, reason, None)
}

/// Measurement-only variant of [`start_async_segmented_save_conv`]. It returns the shared [`SaveProfile`] the sink
/// and writer fill in; production saves never call this function.
pub fn start_async_segmented_save_profiled(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    conversation: Option<&str>,
    reason: &str,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave, Arc<Mutex<SaveProfile>>)> {
    let profile = Arc::new(Mutex::new(SaveProfile::default()));
    let (sink, handle) = start_async_segmented_save_inner(
        archive, owner, conversation, reason, Some(Arc::clone(&profile)),
    )?;
    Ok((sink, handle, profile))
}

fn start_async_segmented_save_inner(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    conversation: Option<&str>,
    reason: &str,
    profile: SharedProfile,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave)> {
    start_async_segmented_save_with_profile(archive, owner, conversation, reason, profile, None)
}

fn start_async_segmented_save_with_profile(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    conversation: Option<&str>,
    reason: &str,
    profile: SharedProfile,
    spill: Option<SpillReservationGuard>,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave)> {
    let (tx, rx) = sync_channel(ASYNC_SEGMENT_RING);
    let shared: SharedError = Arc::new(Mutex::new(None));
    let abort = Arc::new(AtomicBool::new(false));
    let sink = ChannelSegmentSink {
        tx,
        shared: Arc::clone(&shared),
        abort: Arc::clone(&abort),
        fingerprint: 0,
        started: false,
        finished: false,
        profile: profile.clone(),
    };
    let reason = reason.to_string();
    let conversation = conversation.map(str::to_string);
    let handle = std::thread::Builder::new()
        .name("slot-archive-seg-save".into())
        .spawn(move || async_segmented_writer(archive, owner, conversation, reason, rx, shared, abort, profile, spill))
        .context("spawning the segmented archive writer")?;
    Ok((sink, AsyncSegmentedSave { handle: Some(handle) }))
}

/// Drop guard for a spill-side budget reservation. Closure runs under the archive mutex on commit, abort, writer
/// error or unwind; releasing an already absent reservation is harmless.
struct SpillReservationGuard {
    archive: Arc<Mutex<Archive>>,
    id: String,
    released: bool,
}

impl SpillReservationGuard {
    fn release(mut self) { self.release_now(); }
    fn release_now(&mut self) {
        if self.released { return; }
        self.released = true;
        let mut a = lock_archive(&self.archive);
        a.release_spill(&self.id);
    }
}

impl Drop for SpillReservationGuard {
    fn drop(&mut self) { self.release_now(); }
}

/// Start an asynchronous v2 segmented save for a prompt-cache spill.
///
/// The spill-side reservation ([`Archive::reserve_spill`]) is taken before any writer thread or file exists: no
/// archive headroom means no thread, no writes and no eviction. The writer then uses the same
/// `begin_spill_segmented_conv` → `put_segment` → `put_state` → `finish_segmented`/`abort_segmented` phases as an
/// automatic checkpoint, with a no-eviction commit that must fit the reserved byte upper bound. The reservation is
/// released on commit, abort, writer error and drop; the returned [`AsyncSegmentedSave`] must be joined to observe
/// the commit outcome.
pub fn start_async_segmented_spill_save(
    archive: Arc<Mutex<Archive>>,
    owner: u64,
    conversation: Option<&str>,
    reason: &str,
    tokens: &[u32],
    fingerprint: u64,
    rope_offset: i32,
    reserved_bytes: u64,
) -> Result<(ChannelSegmentSink, AsyncSegmentedSave)> {
    let reservation = {
        let mut a = lock_archive(&archive);
        a.reserve_spill(tokens, owner, conversation, fingerprint, rope_offset, reserved_bytes)?
    };
    let guard = SpillReservationGuard {
        archive: Arc::clone(&archive),
        id: reservation.id,
        released: false,
    };
    match start_async_segmented_save_with_profile(archive, owner, conversation, reason, None, Some(guard)) {
        Ok(x) => Ok(x),
        Err(err) => Err(err),
    }
}

fn lock_archive(archive: &Arc<Mutex<Archive>>) -> MutexGuard<'_, Archive> {
    archive.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn abort_segmented_locked(
    archive: &Arc<Mutex<Archive>>,
    save: &mut SegmentedSave,
    shared: &SharedError,
    err: anyhow::Error,
    profile: &SharedProfile,
) -> anyhow::Error {
    // The archive is locked only for the cleanup, never while waiting for the next payload.
    run_phase(archive, profile, SavePhase::Abort, |a| a.abort_segmented(save));
    set_shared_error(shared, &err);
    err
}

fn async_segmented_writer(
    archive: Arc<Mutex<Archive>>,
    expected_owner: u64,
    conversation: Option<String>,
    reason: String,
    rx: Receiver<SaveCmd>,
    shared: SharedError,
    abort: Arc<AtomicBool>,
    profile: SharedProfile,
    mut spill: Option<SpillReservationGuard>,
) -> Result<ArchiveEntry> {
    let release = |spill: &mut Option<SpillReservationGuard>| {
        if let Some(g) = spill.take() { g.release(); }
    };
    let (tokens, owner, fingerprint, rope_offset, begin_reply) = match rx.recv() {
        Ok(SaveCmd::Begin { tokens, owner, fingerprint, rope_offset, reply }) => {
            if let Some(p) = &profile {
                p.lock().unwrap_or_else(|e| e.into_inner()).recv();
            }
            (tokens, owner, fingerprint, rope_offset, reply)
        }
        Ok(_) => {
            let err = anyhow::anyhow!("segmented archive writer received a command before begin");
            set_shared_error(&shared, &err);
            release(&mut spill);
            return Err(err);
        }
        Err(_) => {
            let err = anyhow::anyhow!("segmented archive writer stopped before begin");
            set_shared_error(&shared, &err);
            release(&mut spill);
            return Err(err);
        }
    };
    if owner != expected_owner {
        let err = anyhow::anyhow!(
            "segmented archive writer: begin owner {owner} does not match the save owner {expected_owner}"
        );
        let _ = begin_reply.send(Err(format!("{err:#}")));
        set_shared_error(&shared, &err);
        release(&mut spill);
        return Err(err);
    }

    // `begin` may touch an existing entry; hold the lock only for that phase.
    let mut save = {
        let result = run_phase(&archive, &profile, SavePhase::Begin, |a| {
            if spill.is_some() {
                a.begin_spill_segmented_conv(
                    &tokens,
                    owner,
                    conversation.as_deref(),
                    fingerprint,
                    rope_offset,
                    &reason,
                )
            } else {
                a.begin_segmented_conv(
                    &tokens,
                    owner,
                    conversation.as_deref(),
                    fingerprint,
                    rope_offset,
                    &reason,
                )
            }
        });
        match result {
            Ok(save) => save,
            Err(err) => {
                set_shared_error(&shared, &err);
                let _ = begin_reply.send(Err(format!("{err:#}")));
                release(&mut spill);
                return Err(err);
            }
        }
    };
    let _ = begin_reply.send(Ok(()));

    loop {
        if abort.load(Ordering::Relaxed) {
            let err = anyhow::anyhow!("segmented archive save aborted");
            let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
            release(&mut spill);
            return Err(err);
        }
        match rx.recv() {
            Ok(cmd) => {
                if let Some(p) = &profile {
                    p.lock().unwrap_or_else(|e| e.into_inner()).recv();
                }
                match cmd {
                    SaveCmd::Segment { parent, tokens, payload } => {
                        let result = run_phase(&archive, &profile, SavePhase::Segment, |a| {
                            a.put_segment(&mut save, parent.as_deref(), &tokens, &payload)
                        });
                        if let Err(err) = result {
                            let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
                            release(&mut spill);
                            return Err(err);
                        }
                    }
                    SaveCmd::State { tokens, payload } => {
                        let result = run_phase(&archive, &profile, SavePhase::State, |a| {
                            a.put_state(&mut save, &tokens, &payload)
                        });
                        if let Err(err) = result {
                            let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
                            release(&mut spill);
                            return Err(err);
                        }
                    }
                    SaveCmd::Finish { reply } => {
                        let result = run_phase(&archive, &profile, SavePhase::Finish, |a| {
                            a.finish_segmented(&mut save)
                        });
                        match result {
                            Ok(entry) => {
                                if let Some(p) = &profile {
                                    let mut g = p.lock().unwrap_or_else(|e| e.into_inner());
                                    g.entry_bytes = entry.bytes;
                                    g.entry_segments = entry.segments.len();
                                }
                                release(&mut spill);
                                let _ = reply.send(Ok(()));
                                return Ok(entry);
                            }
                            Err(err) => {
                                release(&mut spill);
                                let _ = reply.send(Err(format!("{err:#}")));
                                set_shared_error(&shared, &err);
                                return Err(err);
                            }
                        }
                    }
                    SaveCmd::Abort => {
                        let err = anyhow::anyhow!("segmented archive save aborted");
                        let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
                        release(&mut spill);
                        return Err(err);
                    }
                    SaveCmd::Begin { .. } => {
                        let err = anyhow::anyhow!("segmented archive save received a second begin");
                        let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
                        release(&mut spill);
                        return Err(err);
                    }
                }
            }
            Err(_) => {
                let err = anyhow::anyhow!("segmented archive save aborted before it completed");
                let err = abort_segmented_locked(&archive, &mut save, &shared, err, &profile);
                release(&mut spill);
                return Err(err);
            }
        }
    }
}

/// Milliseconds since the Unix epoch, saturating to 0 before it.
pub(crate) fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// Join a manifest-relative file name to the archive directory, rejecting escapes.
pub(crate) fn entry_path(dir: &Path, file: &str) -> Result<PathBuf> {
    let p = Path::new(file);
    if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
        bail!("archive manifest contains an invalid path: {file}");
    }
    Ok(dir.join(p))
}

/// Read the token list at the start of a slot file without reading the KV. Used by lookup to turn a hash
/// candidate into an exact match.
pub(crate) fn read_tokens(path: &Path) -> Result<Vec<u32>> {
    let f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = BufReader::new(f);
    let (_header, tokens) = crate::slot_file::read_header(&mut r)?;
    Ok(tokens)
}

/// The token history of an entry: the `STRATASLOT` header for v1, the `STRSTATE` header for v2.
pub(crate) fn read_entry_tokens(entry: &ArchiveEntry) -> Result<Vec<u32>> {
    match entry.format {
        1 => read_tokens(&entry.file),
        2 => {
            let path = entry
                .state_file
                .as_deref()
                .context("segmented entry has no state file")?;
            read_state_tokens(path)
        }
        other => bail!("slot archive: entry {} has unsupported format {other}", entry.id),
    }
}

// ---------------------------------------------------------------------------------------------------------
// STRSTATE: the v2 entry's token list, segment refs and recurrent snapshot
// ---------------------------------------------------------------------------------------------------------
//
// Version 3 (written for a conversation-scoped entry):
// ```text
// magic[8]  = "STRSTATE"
// version: u32 = 3
// fingerprint: u64
// owner: u64
// rope_offset: i32
// n_tokens: u32
// conversation: u8 tag (0 = None, 1 = Some) [+ u32 len + len UTF-8 bytes when tag = 1]
// n_segments: u32
// segments: n_segments × { id[16], start u64, end u64 }
// tokens: n_tokens × u32
// state_len: u64
// state: state_len bytes (the `STRRSEG` payload from GpuModel::save_recurrent_to)
// ```
//
// Version 2 (still written for unscoped entries, so older binaries can read them) has the same layout without the
// `conversation` field. Version 1 (read-only compatibility) has the header through `n_tokens`, then `tokens` and
// the payload; it carries no segment refs and no conversation. Versions 1 and 2 are read as `conversation: None`.
//
// `None` and `Some("")` are distinct: the tag separates them from the length, so an empty conversation id is a
// valid scope of its own. There is no footer: the exact file length is checked, so a truncated or extended file is
// rejected. The segment refs are validated against the content-addressed chain over `tokens`, which lets `open`
// rebuild v2 entries from the state file alone.

/// The parsed `STRSTATE` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateHeader {
    pub fingerprint: u64,
    pub owner: u64,
    pub rope_offset: i32,
    pub n_tokens: usize,
    /// The conversation scope of the entry. `None` is the legacy unscoped bucket; a version 3 file is only written
    /// when this is `Some`, and versions 1/2 always read back as `None`.
    pub conversation: Option<String>,
}

fn read_state_preamble<R: Read>(
    r: &mut R,
) -> Result<(u32, StateHeader, Vec<SegmentRef>, Vec<u32>, u64)> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).context("reading the state file magic")?;
    if magic != STATE_MAGIC {
        bail!(
            "bad state file magic {magic:02x?}, expected {STATE_MAGIC:02x?}"
        );
    }
    let version = crate::slot_file::read_u32(r).context("reading the state file version")?;
    if version == 0 || version > STATE_VERSION {
        bail!("unsupported state file version {version}, expected 1, 2 or {STATE_VERSION}");
    }
    let fingerprint = crate::slot_file::read_u64(r).context("reading the state file fingerprint")?;
    let owner = crate::slot_file::read_u64(r).context("reading the state file owner")?;
    let mut rope = [0u8; 4];
    r.read_exact(&mut rope).context("reading the state file rope offset")?;
    let rope_offset = i32::from_le_bytes(rope);
    let n_tokens = crate::slot_file::read_u32(r).context("reading the state file token count")? as usize;
    if n_tokens == 0 || n_tokens > MAX_STATE_TOKENS {
        bail!("state file has {n_tokens} tokens, the expected range is 1..={MAX_STATE_TOKENS}");
    }

    // Version 3 stores the optional scope before the segment refs. The tag keeps `None` distinct from `Some("")`.
    let conversation = if version >= 3 {
        let mut tag = [0u8; 1];
        r.read_exact(&mut tag).context("reading the state conversation tag")?;
        match tag[0] {
            0 => None,
            1 => {
                let len = crate::slot_file::read_u32(r).context("reading the state conversation length")? as usize;
                if len > MAX_STATE_CONVERSATION_LEN {
                    bail!("state conversation is {len} bytes, above the {MAX_STATE_CONVERSATION_LEN}-byte limit");
                }
                let mut bytes = vec![0u8; len];
                r.read_exact(&mut bytes).context("reading the state conversation id")?;
                Some(String::from_utf8(bytes).context("state conversation id is not UTF-8")?)
            }
            other => bail!("invalid state conversation tag {other}, expected 0 or 1"),
        }
    } else {
        None
    };

    let mut segments = Vec::new();
    if version >= 2 {
        let n_segments =
            crate::slot_file::read_u32(r).context("reading the state segment count")? as usize;
        // Each segment covers at least one token, so the count cannot exceed the token count. The cap also
        // bounds the allocation for a malicious header.
        if n_segments == 0 || n_segments > n_tokens || n_segments > MAX_STATE_SEGMENTS {
            bail!(
                "state file has {n_segments} segment refs for {n_tokens} tokens, the expected range is 1..={}",
                n_tokens.min(MAX_STATE_SEGMENTS)
            );
        }
        segments.reserve(n_segments);
        for index in 0..n_segments {
            let mut id = [0u8; 16];
            r.read_exact(&mut id)
                .with_context(|| format!("reading state segment id {index} of {n_segments}"))?;
            let id = String::from_utf8(id.to_vec())
                .with_context(|| format!("state segment id {index} is not UTF-8"))?;
            if !valid_segment_id(&id) {
                bail!("invalid segment id {id:?} in the state file");
            }
            let start = crate::slot_file::read_u64(r)
                .with_context(|| format!("reading state segment {index} start"))?;
            let end = crate::slot_file::read_u64(r)
                .with_context(|| format!("reading state segment {index} end"))?;
            let start = usize::try_from(start).context("state segment start does not fit usize")?;
            let end = usize::try_from(end).context("state segment end does not fit usize")?;
            segments.push(SegmentRef { id, start, end });
        }
    }

    let mut tokens = Vec::with_capacity(n_tokens);
    for index in 0..n_tokens {
        tokens.push(
            crate::slot_file::read_u32(r)
                .with_context(|| format!("reading state file token {index} of {n_tokens}"))?,
        );
    }
    let payload_len = crate::slot_file::read_u64(r).context("reading the state payload length")?;
    let header = StateHeader { fingerprint, owner, rope_offset, n_tokens, conversation };
    if version >= 2 {
        validate_segment_chain(fingerprint, &segments, &tokens)
            .context("validating the segment chain in the state file")?;
    }
    Ok((version, header, segments, tokens, payload_len))
}

/// Validate the file length against the header and return the expected total size. A version 3 file adds the
/// conversation field (tag, length and bytes); versions 1/2 have no such field and always read back unscoped.
fn state_expected_len(
    version: u32,
    conversation: Option<&str>,
    n_tokens: usize,
    n_segments: usize,
    payload_len: u64,
) -> Result<u64> {
    let tokens = (n_tokens as u64)
        .checked_mul(4)
        .context("state file token list length overflow")?;
    let refs = (n_segments as u64)
        .checked_mul(STATE_SEGMENT_REF_LEN)
        .context("state segment ref list length overflow")?;
    let conv = if version >= 3 {
        match conversation {
            Some(id) => STATE_CONV_TAG_LEN.checked_add(id.len() as u64),
            None => Some(1),
        }
        .context("state conversation length overflow")?
    } else {
        0
    };
    let base = if version >= 2 { STATE_HEADER_LEN } else { STATE_V1_HEADER_LEN };
    base.checked_add(conv)
        .and_then(|n| n.checked_add(refs))
        .and_then(|n| n.checked_add(tokens))
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(payload_len))
        .context("state file length overflow")
}

/// Read and validate a `STRSTATE` header plus token list, without reading the recurrent payload.
pub(crate) fn read_state_tokens(path: &Path) -> Result<Vec<u32>> {
    Ok(read_state_manifest(path)?.2)
}

/// Read and validate a `STRSTATE` header plus token list. This is the startup/lookup path: it never reads the
/// (potentially tens of MB) recurrent payload.
pub(crate) fn read_state_header(path: &Path) -> Result<(StateHeader, Vec<u32>)> {
    let (header, _, tokens) = read_state_manifest(path)?;
    Ok((header, tokens))
}

/// Read and validate a `STRSTATE` header, its ordered segment refs and its token list.
pub(crate) fn read_state_manifest(path: &Path) -> Result<(StateHeader, Vec<SegmentRef>, Vec<u32>)> {
    #[cfg(test)]
    if slot_segments::test_fault::take(slot_segments::test_fault::Point::ArchiveStateRead) {
        return Err(slot_segments::test_fault::io_error());
    }
    let f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = f.metadata().with_context(|| format!("stat {}", path.display()))?;
    ensure_regular(&meta, path)?;
    let (version, header, segments, tokens, payload_len) = {
        let mut r = BufReader::new(f);
        read_state_preamble(&mut r).with_context(|| format!("reading {}", path.display()))?
    };
    let expected = state_expected_len(
        version,
        header.conversation.as_deref(),
        header.n_tokens,
        segments.len(),
        payload_len,
    )?;
    if meta.len() != expected {
        bail!(
            "state file {} is {} bytes, the header describes {expected}",
            path.display(),
            meta.len()
        );
    }
    Ok((header, segments, tokens))
}

/// Read and validate a whole `STRSTATE` file.
pub(crate) fn read_state_file(path: &Path) -> Result<(StateHeader, Vec<SegmentRef>, Vec<u32>, Vec<u8>)> {
    let f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = f.metadata().with_context(|| format!("stat {}", path.display()))?;
    ensure_regular(&meta, path)?;
    let mut r = BufReader::new(f);
    let (version, header, segments, tokens, payload_len) = read_state_preamble(&mut r)
        .with_context(|| format!("reading {}", path.display()))?;
    let expected = state_expected_len(
        version,
        header.conversation.as_deref(),
        header.n_tokens,
        segments.len(),
        payload_len,
    )?;
    if meta.len() != expected {
        bail!(
            "state file {} is {} bytes, the header describes {expected}",
            path.display(),
            meta.len()
        );
    }
    let payload_len = usize::try_from(payload_len).context("state payload does not fit in memory")?;
    let mut payload = vec![0u8; payload_len];
    r.read_exact(&mut payload)
        .with_context(|| format!("reading the state payload of {}", path.display()))?;
    Ok((header, segments, tokens, payload))
}

fn ensure_regular(meta: &fs::Metadata, path: &Path) -> Result<()> {
    if !meta.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    Ok(())
}

/// The state file path for entry `id`: `<dir>/<2 hex>/<id>.state`.
fn state_path(dir: &Path, id: &str) -> Result<PathBuf> {
    let shard = id.get(..2).context("archive entry id is too short")?;
    Ok(dir.join(shard).join(format!("{id}.state")))
}

/// Write a `STRSTATE` v2 file via a temp file + fsync + rename (0600), returning its length.
fn write_state_file_atomic(
    path: &Path,
    header: &StateHeader,
    segments: &[SegmentRef],
    tokens: &[u32],
    payload: &[u8],
) -> Result<u64> {
    if tokens.is_empty() {
        bail!("refusing to write an empty state file");
    }
    if tokens.len() != header.n_tokens {
        bail!(
            "state file header says {} tokens, the list has {}",
            header.n_tokens,
            tokens.len()
        );
    }
    validate_segment_chain(header.fingerprint, segments, tokens)
        .context("refusing to write an inconsistent segment chain")?;
    let n_tokens = u32::try_from(tokens.len()).context("state token count does not fit in u32")?;
    let n_segments = u32::try_from(segments.len()).context("segment count does not fit in u32")?;
    // Unscoped saves keep the legacy v2 layout, so an older binary can still read them. Only a scoped entry pays
    // for version 3; a downgrade cannot read those entries (documented in SLOT-ARCHIVE.md §7.3). Validate before
    // opening the temp file so a bad scope cannot leave one behind.
    let (version, conversation) = match header.conversation.as_deref() {
        Some(id) => {
            if id.len() > MAX_STATE_CONVERSATION_LEN {
                bail!("conversation id is {} bytes, above the {MAX_STATE_CONVERSATION_LEN}-byte limit", id.len());
            }
            let len = u32::try_from(id.len()).context("state conversation id does not fit in u32")?;
            (STATE_VERSION, Some((len, id.as_bytes())))
        }
        None => (2, None),
    };
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    ensure_dir(dir)?;
    let (tmp, mut file) = create_temp(dir, "state")?;

    let write = (|| -> Result<()> {
        file.write_all(&STATE_MAGIC).context("writing the state file magic")?;
        crate::slot_file::write_u32(&mut file, version)?;
        crate::slot_file::write_u64(&mut file, header.fingerprint)?;
        crate::slot_file::write_u64(&mut file, header.owner)?;
        file.write_all(&header.rope_offset.to_le_bytes())
            .context("writing the state rope offset")?;
        crate::slot_file::write_u32(&mut file, n_tokens)?;
        if let Some((len, bytes)) = conversation {
            file.write_all(&[1]).context("writing the state conversation tag")?;
            crate::slot_file::write_u32(&mut file, len)?;
            file.write_all(bytes).context("writing the state conversation id")?;
        }
        crate::slot_file::write_u32(&mut file, n_segments)?;
        for segment in segments {
            if segment.id.len() != 16 {
                bail!("segment id {:?} is not 16 bytes", segment.id);
            }
            file.write_all(segment.id.as_bytes())
                .context("writing the state segment id")?;
            crate::slot_file::write_u64(&mut file, segment.start as u64)?;
            crate::slot_file::write_u64(&mut file, segment.end as u64)?;
        }
        for &token in tokens {
            crate::slot_file::write_u32(&mut file, token)?;
        }
        crate::slot_file::write_u64(&mut file, payload.len() as u64)?;
        file.write_all(payload).context("writing the state payload")?;
        file.sync_all().context("syncing the state file")?;
        Ok(())
    })();
    if let Err(err) = write {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    drop(file);
    let bytes = fs::metadata(&tmp)
        .with_context(|| format!("stat {}", tmp.display()))?
        .len();
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err)
            .with_context(|| format!("renaming {} to {}", tmp.display(), path.display()));
    }
    fsync_dir(dir);
    Ok(bytes)
}


/// Create a uniquely named 0600 temp file in `dir`, returning its path and handle.
fn create_temp(dir: &Path, tag: &str) -> Result<(PathBuf, fs::File)> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    for attempt in 0..32u32 {
        let path = dir.join(format!(
            ".{tag}.{}.{nanos}.{attempt}.tmp",
            std::process::id()
        ));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempt < 31 => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("creating {}", path.display()));
            }
        }
    }
    bail!("could not create a temporary state file in {}", dir.display())
}

fn fsync_dir(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(file) = fs::File::open(dir) {
            let _ = file.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

/// Remove `path` if present. With `strict`, an unlink error other than "not found" is returned.
fn remove_file_if_present(path: &Path, strict: bool) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) if strict => {
            Err(err).with_context(|| format!("removing {}", path.display()))
        }
        Err(err) => {
            crate::say!("slot archive: cannot remove {}: {err:#}", path.display());
            Ok(())
        }
    }
}

/// True when `segments` is an ordered, contiguous cover of `[0, n_tokens)`.
fn segments_cover(segments: &[SegmentRef], n_tokens: usize) -> bool {
    let mut next = 0usize;
    for segment in segments {
        if segment.start != next || segment.end <= segment.start || segment.end > n_tokens {
            return false;
        }
        next = segment.end;
    }
    next == n_tokens
}

/// Prove that the ordered refs are exactly the content-addressed chain for `tokens`: every id is the 16-hex
/// segment id of `(fingerprint, previous id, tokens[start..end])`. This is what makes a ref list reconstructible
/// from a state file without inventing segments.
fn validate_segment_chain(fingerprint: u64, segments: &[SegmentRef], tokens: &[u32]) -> Result<()> {
    if !segments_cover(segments, tokens.len()) {
        bail!("segment ranges are not a contiguous cover of the history");
    }
    let mut parent: Option<String> = None;
    for segment in segments {
        if !valid_segment_id(&segment.id) {
            bail!("invalid segment id {:?}", segment.id);
        }
        let expected = slot_segments::segment_id(
            fingerprint,
            parent.as_deref(),
            &tokens[segment.start..segment.end],
        );
        if expected != segment.id {
            bail!(
                "segment {} at [{}, {}) is not the content-addressed chain id {expected}",
                segment.id,
                segment.start,
                segment.end
            );
        }
        parent = Some(segment.id.clone());
    }
    Ok(())
}

/// A segment id is 16 lowercase hex characters (the same rule as [`slot_segments`]).
fn valid_segment_id(id: &str) -> bool {
    id.len() == 16
        && id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}


/// Stable 64-bit FNV-1a hash of a token history.
///
/// The algorithm is FNV-1a with the 64-bit offset basis `0xcbf29ce484222325` and prime
/// `0x100000001b3`. Each token contributes its four little-endian bytes, in order; the empty history hashes
/// to the offset basis. FNV-1a is used instead of `DefaultHasher` because the manifest id must be identical
/// across processes, restarts and Rust versions.
pub fn prefix_hash(tokens: &[u32]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for &token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

/// The stable content id: `fingerprint-owner-n_tokens-prefix_hash`, all hex except `n_tokens`.
pub(crate) fn id_for(fingerprint: u64, owner: u64, n_tokens: usize, prefix_hash: u64) -> String {
    format!("{fingerprint:016x}-{owner:016x}-{n_tokens}-{prefix_hash:016x}")
}

/// The content id of one segment: a stable hash of the fingerprint, the parent id and the token range.
///
/// [`SegmentStore::put`] computes the same value. A [`crate::gpu_model::SegmentSink`] implementation needs it to
/// return the id that the next `put` passes as its parent, without having to reach the (private) store helper.
pub fn segment_id(fingerprint: u64, parent: Option<&str>, tokens: &[u32]) -> String {
    slot_segments::segment_id(fingerprint, parent, tokens)
}

#[cfg(test)]
fn entry_id(fingerprint: u64, owner: u64, tokens: &[u32]) -> String {
    entry_id_conv(fingerprint, owner, tokens, None)
}

fn entry_id_conv(fingerprint: u64, owner: u64, tokens: &[u32], conversation: Option<&str>) -> String {
    id_for_conv(fingerprint, owner, tokens.len(), prefix_hash(tokens), conversation)
}

/// True when `entry` belongs to `conversation`. `None` is its own bucket: it matches only unscoped entries,
/// never a conversation-scoped entry with the same owner and token history.
fn conversation_matches(entry: &ArchiveEntry, conversation: Option<&str>) -> bool {
    match conversation {
        Some(id) => entry.conversation.as_deref() == Some(id),
        None => entry.conversation.is_none(),
    }
}

/// Stable short hash of a conversation id: FNV-1a over the UTF-8 bytes, mixed with the length. Like
/// `prefix_hash`, it is process- and Rust-version-independent, so ids written by an earlier run still validate.
fn conversation_hash(conversation: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET ^ (conversation.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for byte in conversation.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// The stable id of an entry, optionally scoped to a conversation. Unscoped ids keep the legacy v1 shape so
/// old manifests and `commit_save` keep working; scoped ids append `-<conversation hash>`, so two
/// conversations with identical owner/fingerprint/tokens cannot collide on the same entry id.
pub fn id_for_conv(
    fingerprint: u64,
    owner: u64,
    n_tokens: usize,
    prefix_hash: u64,
    conversation: Option<&str>,
) -> String {
    let id = id_for(fingerprint, owner, n_tokens, prefix_hash);
    match conversation {
        Some(conversation) => format!("{id}-{:016x}", conversation_hash(conversation)),
        None => id,
    }
}

// ---------------------------------------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct ManifestFile {
    version: u32,
    entries: Vec<ManifestEntry>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct ManifestEntry {
    id: String,
    file: String,
    /// v2 only: the `STRSTATE` file, relative to the archive directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    state_file: Option<String>,
    /// v2 only: the ordered KV segments. Absent in a v1 manifest (and empty for a v1 entry).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    segments: Vec<SegmentRef>,
    bytes: u64,
    n_tokens: usize,
    owner: u64,
    /// Absent in a v1 manifest: those rows are unscoped (`None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    conversation: Option<String>,
    fingerprint: String,
    prefix_hash: String,
    created_ms: u64,
    last_used_ms: u64,
    parent: Option<String>,
    pinned: bool,
    reason: String,
    format: u32,
}

fn parse_hex(value: &str, field: &str) -> Result<u64> {
    u64::from_str_radix(value.trim(), 16)
        .with_context(|| format!("invalid {field} {value:?} in the archive manifest"))
}

/// Convert one JSON manifest row into an in-memory entry, rejecting unsafe paths.
fn archive_entry_from_manifest(dir: &Path, row: ManifestEntry) -> Result<ArchiveEntry> {
    let file = entry_path(dir, &row.file)?;
    let state_file = row
        .state_file
        .as_deref()
        .map(|state| entry_path(dir, state))
        .transpose()?;
    Ok(ArchiveEntry {
        id: row.id,
        file,
        state_file,
        segments: row.segments,
        bytes: row.bytes,
        n_tokens: row.n_tokens,
        owner: row.owner,
        conversation: row.conversation,
        fingerprint: parse_hex(&row.fingerprint, "fingerprint")?,
        prefix_hash: parse_hex(&row.prefix_hash, "prefix_hash")?,
        created_ms: row.created_ms,
        last_used_ms: row.last_used_ms,
        parent: row.parent,
        pinned: row.pinned,
        reason: row.reason,
        format: row.format,
    })
}

/// Parse `manifest.json`. Any error (missing file, bad JSON, bad version, unsafe path) is handled by
/// [`Archive::open`] as a corrupt manifest: it is moved aside and the index is rebuilt from the shards.
fn load_manifest(dir: &Path) -> Result<BTreeMap<String, ArchiveEntry>> {
    #[cfg(test)]
    if slot_segments::test_fault::take(slot_segments::test_fault::Point::ArchiveManifest) {
        return Err(slot_segments::test_fault::io_error());
    }
    let path = dir.join(MANIFEST);
    let data = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let manifest: ManifestFile =
        serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))?;
    if manifest.version != MANIFEST_VERSION {
        bail!(
            "unsupported archive manifest version {}, expected {MANIFEST_VERSION}",
            manifest.version
        );
    }

    let mut entries = BTreeMap::new();
    for row in manifest.entries {
        let entry = archive_entry_from_manifest(dir, row)?;
        entries.insert(entry.id.clone(), entry);
    }
    Ok(entries)
}

// ---------------------------------------------------------------------------------------------------------
// Per-entry recovery metadata sidecar
// ---------------------------------------------------------------------------------------------------------
//
// `manifest.json` plus `manifest.log` is the authoritative index, but the journal is only a delta since the
// last compaction and its `pin` records are meaningless without their base snapshot. A file-only rebuild after
// manifest loss therefore cannot recover `parent`/`pinned` from the journal. Each committed entry carries a
// small, versioned JSON sidecar next to its payload holding exactly those two fields. The sidecar is additive:
// `STRATASLOT`/`STRSTATE` bytes, their versions, and the manifest row schema are unchanged. A missing, corrupt
// or version-mismatched sidecar is treated exactly like a legacy entry (unpinned, no parent); a transient read
// error is inconclusive and aborts startup instead of defaulting and overwriting a possibly valid sidecar.

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
struct RecoveryMeta {
    v: u32,
    id: String,
    parent: Option<String>,
    pinned: bool,
}

impl RecoveryMeta {
    fn for_entry(entry: &ArchiveEntry) -> Self {
        Self { v: RECOVERY_META_VERSION, id: entry.id.clone(), parent: entry.parent.clone(), pinned: entry.pinned }
    }
}

/// Path of the sidecar for `id`: `<dir>/<2 hex>/<id>.meta.json`, in the same shard as the payload.
fn recovery_meta_path(dir: &Path, id: &str) -> Result<PathBuf> {
    let shard = id.get(..2).context("archive entry id is too short")?;
    let rel = Path::new(shard).join(format!("{id}{RECOVERY_META_SUFFIX}"));
    if rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        bail!("archive recovery metadata contains an invalid entry id: {id}");
    }
    Ok(dir.join(rel))
}

/// Why a recovery sidecar did not yield usable metadata, using the same typed distinction as
/// [`slot_segments::SegmentReadFault`]: a definitive absence, a proven structural defect, or an inconclusive
/// I/O error whose bytes are unknown.
#[derive(Debug)]
enum RecoveryMetaFault {
    /// The sidecar does not exist: legacy defaults apply and reconciliation may backfill it.
    Missing,
    /// The sidecar was read but is structurally invalid or incompatible: defaults apply and the file is healed.
    Corrupt,
    /// An operational read error: the bytes are unknown, so no default may be written over the sidecar.
    Io(std::io::Error),
}

/// Read a sidecar, classifying why it could not be used.
///
/// `NotFound` and structural defects keep the existing legacy fallback; any other `std::io::Error` is
/// inconclusive and is propagated so `Archive::open` aborts before reconciliation or GC can write defaults
/// over a sidecar whose real contents are unknown.
fn load_recovery_meta(dir: &Path, id: &str) -> Result<RecoveryMeta, RecoveryMetaFault> {
    let path = recovery_meta_path(dir, id).map_err(|_| RecoveryMetaFault::Corrupt)?;
    #[cfg(test)]
    let read = slot_segments::test_fault::inject_io_for(
        fs::read(&path),
        slot_segments::test_fault::Point::ArchiveRecoveryMeta,
        id,
    );
    #[cfg(not(test))]
    let read = fs::read(&path);
    let data = read.map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            RecoveryMetaFault::Missing
        } else {
            RecoveryMetaFault::Io(err)
        }
    })?;
    let meta: RecoveryMeta = match serde_json::from_slice(&data) {
        Ok(meta) => meta,
        Err(err) => {
            crate::say!(
                "slot archive: corrupt recovery metadata at {}: {err:#}; using legacy defaults",
                path.display()
            );
            return Err(RecoveryMetaFault::Corrupt);
        }
    };
    if meta.v != RECOVERY_META_VERSION || meta.id != id {
        crate::say!(
            "slot archive: incompatible recovery metadata at {} (v={}, id={}); using legacy defaults",
            path.display(),
            meta.v,
            meta.id
        );
        return Err(RecoveryMetaFault::Corrupt);
    }
    Ok(meta)
}

/// Atomically write a sidecar (temp file + fsync + rename + directory fsync, mode 0600 on Unix). A failure is
/// logged by the caller: the manifest/journal still hold the authoritative row, so a commit is never failed by
/// the best-effort sidecar.
fn write_recovery_meta(dir: &Path, id: &str, parent: Option<&str>, pinned: bool) -> Result<()> {
    let path = recovery_meta_path(dir, id)?;
    let shard = path.parent().context("recovery metadata path has no parent directory")?;
    ensure_dir(shard)?;
    let meta = RecoveryMeta {
        v: RECOVERY_META_VERSION,
        id: id.to_string(),
        parent: parent.map(str::to_string),
        pinned,
    };
    let mut data = serde_json::to_vec(&meta).context("serializing recovery metadata")?;
    data.push(b'\n');
    let (tmp, mut file) = create_temp(shard, "meta")?;
    let write = (|| -> Result<()> {
        file.write_all(&data).context("writing recovery metadata")?;
        file.sync_all().context("syncing recovery metadata")?;
        Ok(())
    })();
    if let Err(err) = write {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()));
    }
    fsync_dir(shard);
    Ok(())
}

/// Remove the sidecar of an entry being deleted or evicted. Best effort, like payload cleanup.
fn remove_recovery_meta(dir: &Path, id: &str) {
    if let Ok(path) = recovery_meta_path(dir, id) {
        let _ = fs::remove_file(path);
    }
}

/// Reconcile sidecars with the resolved entries: missing or stale files are rewritten from the authoritative
/// rows (journal replay or validated rebuild), and sidecars whose entry no longer survives are removed. Called
/// from `Archive::open` after startup validation, so a dropped entry never keeps a stale pin/lineage behind.
fn reconcile_recovery_metadata(dir: &Path, entries: &BTreeMap<String, ArchiveEntry>) -> Result<()> {
    // Read every sidecar before writing any: an inconclusive read must not leave defaults written over an
    // earlier sidecar whose real contents are merely unknown.
    let mut stale: Vec<(String, RecoveryMeta)> = Vec::new();
    for entry in entries.values() {
        let wanted = RecoveryMeta::for_entry(entry);
        match load_recovery_meta(dir, &entry.id) {
            Ok(current) if current == wanted => {}
            Ok(_) => stale.push((entry.id.clone(), wanted)),
            Err(RecoveryMetaFault::Io(err)) => {
                return Err(err).with_context(|| format!("reading recovery metadata for {}", entry.id));
            }
            Err(RecoveryMetaFault::Missing) | Err(RecoveryMetaFault::Corrupt) => {
                stale.push((entry.id.clone(), wanted));
            }
        }
    }
    for (id, wanted) in stale {
        if let Err(err) = write_recovery_meta(dir, &id, wanted.parent.as_deref(), wanted.pinned) {
            crate::say!("slot archive: writing recovery metadata for {id}: {err:#}");
        }
    }
    let Ok(root) = fs::read_dir(dir) else { return Ok(()) };
    for shard in root.flatten() {
        if !shard.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let Ok(files) = fs::read_dir(shard.path()) else { continue };
        for file in files.flatten() {
            let name = file.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_suffix(RECOVERY_META_SUFFIX) else { continue };
            if !entries.contains_key(id) {
                let _ = fs::remove_file(file.path());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------
// Manifest journal
// ---------------------------------------------------------------------------------------------------------
//
// `manifest.log` is newline-delimited JSON, one record per mutation since the last compaction. Records are
// `add` (a full manifest row, so an entry written just before a crash is replayable), `delete`, `pin` and a
// batched `touch` list. A record is appended together with its trailing newline and fsynced; a crash can leave
// at most a partial final line, which is ignored. A complete but malformed line is treated as corruption: the
// valid prefix is applied and the journal is compacted.

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "op", rename_all = "lowercase")]
enum JournalOp {
    Add { v: u32, entry: ManifestEntry },
    Delete { v: u32, id: String },
    Pin { v: u32, id: String, pinned: bool },
    Touch { v: u32, touches: Vec<TouchRow> },
}

#[derive(Serialize, Deserialize, Debug)]
struct TouchRow {
    id: String,
    last_used_ms: u64,
}

/// Read `manifest.log`, returning the complete records, whether a truncated/corrupt tail was found, the byte
/// length and the number of complete records. A missing journal is empty.
fn load_journal(dir: &Path) -> Result<(Vec<JournalOp>, bool, u64, usize)> {
    #[cfg(test)]
    if slot_segments::test_fault::take(slot_segments::test_fault::Point::ArchiveJournal) {
        return Err(slot_segments::test_fault::io_error());
    }
    let path = dir.join(JOURNAL);
    let data = match fs::read(&path) {
        Ok(data) => data,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), false, 0, 0)),
        Err(err) => {
            // An inconclusive journal read is not an empty journal: propagate so `open` retries instead of
            // compacting away rows that only the journal carried.
            return Err(err).with_context(|| format!("reading {}", path.display()));
        }
    };
    let bytes = data.len() as u64;
    let mut records = Vec::new();
    let mut repaired = false;
    for line in data.split_inclusive(|byte| *byte == b'\n') {
        // Only newline-terminated lines are complete. The final fragment after a crash is ignored.
        if !line.ends_with(b"\n") {
            repaired = true;
            break;
        }
        match serde_json::from_slice::<JournalOp>(line) {
            Ok(op) => {
                let version = match &op {
                    JournalOp::Add { v, .. }
                    | JournalOp::Delete { v, .. }
                    | JournalOp::Pin { v, .. }
                    | JournalOp::Touch { v, .. } => *v,
                };
                if version != JOURNAL_VERSION {
                    crate::say!(
                        "slot archive: journal record version {version}, expected {JOURNAL_VERSION}; ignoring the rest"
                    );
                    repaired = true;
                    break;
                }
                records.push(op);
            }
            Err(err) => {
                crate::say!("slot archive: corrupt journal record in {}: {err}", path.display());
                repaired = true;
                break;
            }
        }
    }
    Ok((records, repaired, bytes, data.iter().filter(|byte| **byte == b'\n').count()))
}

/// Apply one journal record over a loaded snapshot.
fn apply_journal(dir: &Path, entries: &mut BTreeMap<String, ArchiveEntry>, op: JournalOp) -> Result<()> {
    match op {
        JournalOp::Add { entry, .. } => {
            let mut entry = archive_entry_from_manifest(dir, entry)?;
            if let Some(existing) = entries.get(&entry.id) {
                // A touch may have been compacted into the snapshot but not journaled (touches are batched);
                // never move the LRU clock backwards on replay.
                entry.last_used_ms = entry.last_used_ms.max(existing.last_used_ms);
            }
            entries.insert(entry.id.clone(), entry);
        }
        JournalOp::Delete { id, .. } => {
            entries.remove(&id);
        }
        JournalOp::Pin { id, pinned, .. } => {
            if let Some(entry) = entries.get_mut(&id) {
                entry.pinned = pinned;
            }
        }
        JournalOp::Touch { touches, .. } => {
            for touch in touches {
                if let Some(entry) = entries.get_mut(&touch.id) {
                    // A replayed touch may be older than the compacted snapshot after a crash between the
                    // snapshot rename and the journal truncate; never move the LRU clock backwards.
                    entry.last_used_ms = entry.last_used_ms.max(touch.last_used_ms);
                }
            }
        }
    }
    Ok(())
}

/// Discard a journal that cannot be replayed (its base snapshot is gone or corrupt), preserving it for
/// diagnostics under a `.bad.<ts>` name so it is never replayed again.
fn discard_journal(dir: &Path, reason: &str) {
    let path = dir.join(JOURNAL);
    if !path.exists() {
        return;
    }
    let bad = dir.join(format!("{JOURNAL}.bad.{}", now_ms()));
    match fs::rename(&path, &bad) {
        Ok(()) => crate::say!("slot archive: {reason}; moved the journal to {}", bad.display()),
        Err(err) => {
            crate::say!("slot archive: {reason}; removing the unreadable journal: {err:#}");
            let _ = fs::remove_file(&path);
        }
    }
}


/// Stat the file(s) and compare the on-disk header with the manifest row. Format 1 is a `STRATASLOT` file; format 2
/// is a `STRSTATE` file plus a contiguous segment chain. An unsupported format is invalid, never silently accepted.
fn validate_entry(entry: &ArchiveEntry, segments: &SegmentStore) -> Result<()> {
    #[cfg(test)]
    if slot_segments::test_fault::take(slot_segments::test_fault::Point::ArchiveValidate) {
        return Err(slot_segments::test_fault::io_error());
    }
    match entry.format {
        1 => {
            let meta = fs::metadata(&entry.file)
                .with_context(|| format!("stat {}", entry.file.display()))?;
            ensure_regular(&meta, &entry.file)?;
            let (header, tokens) = read_slot(&entry.file)?;
            if header.fingerprint != entry.fingerprint {
                bail!(
                    "header fingerprint {:016x} does not match the manifest {:016x}",
                    header.fingerprint,
                    entry.fingerprint
                );
            }
            if header.owner != entry.owner {
                bail!(
                    "header owner {} does not match the manifest {}",
                    header.owner,
                    entry.owner
                );
            }
            if header.n_tokens != entry.n_tokens as u64 || tokens.len() != entry.n_tokens {
                bail!(
                    "header has {} tokens, the manifest says {}",
                    header.n_tokens,
                    entry.n_tokens
                );
            }
        }
        2 => {
            let path = entry
                .state_file
                .as_deref()
                .context("segmented entry has no state file")?;
            let (header, state_segments, tokens) = read_state_manifest(path)?;
            if header.fingerprint != entry.fingerprint {
                bail!(
                    "state file fingerprint {:016x} does not match the manifest {:016x}",
                    header.fingerprint,
                    entry.fingerprint
                );
            }
            if header.owner != entry.owner {
                bail!(
                    "state file owner {} does not match the manifest {}",
                    header.owner,
                    entry.owner
                );
            }
            if header.conversation.as_deref() != entry.conversation.as_deref() {
                bail!(
                    "state file conversation {:?} does not match the manifest {:?}",
                    header.conversation,
                    entry.conversation
                );
            }
            if header.n_tokens != entry.n_tokens || tokens.len() != entry.n_tokens {
                bail!(
                    "state file has {} tokens, the manifest says {}",
                    tokens.len(),
                    entry.n_tokens
                );
            }
            if !state_segments.is_empty() && state_segments != entry.segments {
                bail!("state file segment refs do not match the manifest row");
            }
            if !segments_cover(&entry.segments, entry.n_tokens) {
                bail!("segment ranges are not a contiguous cover of the history");
            }
            validate_segment_chain(entry.fingerprint, &entry.segments, &tokens)?;
            for segment in &entry.segments {
                let row = segments
                    .segment(&segment.id)
                    .with_context(|| format!("segment {} is missing", segment.id))?;
                if row.n_tokens != segment.end - segment.start {
                    bail!(
                        "segment {} has {} tokens, the entry range [{}, {}) needs {}",
                        segment.id,
                        row.n_tokens,
                        segment.start,
                        segment.end,
                        segment.end - segment.start
                    );
                }
                let meta = fs::metadata(&row.file)
                    .with_context(|| format!("stat {}", row.file.display()))?;
                ensure_regular(&meta, &row.file)?;
            }
        }
        other => bail!("unsupported entry format {other}"),
    }
    Ok(())
}

/// Rebuild the entry index after `manifest.json` loss from the surviving files:
/// * v1 `*.slot` files are adopted with their header/token list;
/// * v2 `*.state` files carry the ordered segment refs, so their entries can be reconstructed. Every ref is
///   validated against the token list (content-addressed chain) and against the segment store; invalid data is
///   dropped, never invented.
///
/// Segment bytes are charged to the first (by id) entry that references them, so the reconstructed logical total
/// counts each segment once. `pinned` and `parent` come from the optional per-entry `.meta.json` sidecar when it
/// exists; without one (a legacy entry) they keep the safe defaults `false`/`None` and recovery reports the loss.
/// A recovered parent is accepted only when its surviving payload has the same owner, fingerprint and
/// conversation and its exact token history is a strict prefix of the child's; otherwise the link is cleared and
/// reported. Times always fall back to file mtime (`reason: recovered`) because the payloads carry no clocks.
fn rebuild_manifest(dir: &Path, segments: &SegmentStore) -> Result<BTreeMap<String, ArchiveEntry>> {
    let mut candidates: Vec<ArchiveEntry> = Vec::new();
    // Token lists read from the payloads, retained for post-recovery parent validation.
    let mut tokens_by_id: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let root = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?;
    for item in root {
        #[cfg(test)]
        let item = slot_segments::test_fault::inject_io(
            item,
            slot_segments::test_fault::Point::ArchiveRebuildRootIter,
        );
        // A `ReadDir` item error has no name, so it cannot be confirmed as a missing path. Fail the rebuild
        // instead of publishing an index built from an incomplete scan.
        let shard = match item {
            Ok(shard) => shard,
            Err(err) => return Err(err).with_context(|| format!("iterating {}", dir.display())),
        };
        let shard_path = shard.path();
        #[cfg(test)]
        let kind = slot_segments::test_fault::inject_io(
            shard.file_type(),
            slot_segments::test_fault::Point::ArchiveRebuildShardType,
        );
        #[cfg(not(test))]
        let kind = shard.file_type();
        let kind = match kind {
            Ok(kind) => kind,
            Err(err) => {
                let err: anyhow::Error = err.into();
                if slot_segments::classify_segment_read(&err).is_io() {
                    return Err(err).with_context(|| format!("checking {}", shard_path.display()));
                }
                continue; // a confirmed missing named shard
            }
        };
        if !kind.is_dir() {
            continue;
        }
        let shard_name = shard.file_name().to_string_lossy().into_owned();
        let files = match fs::read_dir(&shard_path) {
            Ok(files) => files,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err).with_context(|| format!("scanning {}", shard_path.display())),
        };
        for item in files {
            #[cfg(test)]
            let item = slot_segments::test_fault::inject_io(
                item,
                slot_segments::test_fault::Point::ArchiveRebuildShardIter,
            );
            let file = match item {
                Ok(file) => file,
                Err(err) => return Err(err).with_context(|| format!("iterating {}", shard_path.display())),
            };
            let path = file.path();
            let name = file.file_name().to_string_lossy().into_owned();
            #[cfg(test)]
            let kind = slot_segments::test_fault::inject_io(
                file.file_type(),
                slot_segments::test_fault::Point::ArchiveRebuildFileType,
            );
            #[cfg(not(test))]
            let kind = file.file_type();
            let kind = match kind {
                Ok(kind) => kind,
                Err(err) => {
                    let err: anyhow::Error = err.into();
                    if slot_segments::classify_segment_read(&err).is_io() {
                        return Err(err).with_context(|| format!("checking {}", path.display()));
                    }
                    continue; // a confirmed missing named candidate
                }
            };
            if !kind.is_file() {
                continue;
            }
            let meta = match fs::metadata(&path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err).with_context(|| format!("stat {}", path.display())),
            };
            let used = mtime_ms(&meta);

            if name.ends_with(".slot") {
                let (header, tokens) = match read_slot(&path) {
                    Ok(parsed) => parsed,
                    Err(err) if slot_segments::classify_segment_read(&err).is_io() => {
                        return Err(err).with_context(|| format!("rebuilding from {}", path.display()));
                    }
                    Err(err) => {
                        crate::say!("slot archive: cannot recover {}: {err:#}", path.display());
                        continue;
                    }
                };
                let id = id_for(header.fingerprint, header.owner, tokens.len(), prefix_hash(&tokens));
                let n_tokens = tokens.len();
                let hash = prefix_hash(&tokens);
                tokens_by_id.insert(id.clone(), tokens);
                let mut entry = ArchiveEntry {
                    id,
                    file: path,
                    state_file: None,
                    segments: Vec::new(),
                    bytes: meta.len(),
                    n_tokens,
                    owner: header.owner,
                    // The slot file carries no conversation id; a rebuild is necessarily unscoped.
                    conversation: None,
                    fingerprint: header.fingerprint,
                    prefix_hash: hash,
                    created_ms: used,
                    last_used_ms: used,
                    parent: None,
                    pinned: false,
                    reason: "recovered".to_string(),
                    format: crate::slot_file::VERSION,
                };
                apply_recovery_sidecar(dir, &mut entry)?;
                candidates.push(entry);
                continue;
            }

            let Some(id) = name.strip_suffix(".state") else { continue };
            let id = id.to_string();
            // `name` came from `to_string_lossy`, so a non-UTF-8 filename can hold a multi-byte replacement
            // character. Check the byte boundary before slicing, and treat a malformed id as a structural skip.
            if id.len() < 2 || !id.is_char_boundary(2) || &id[..2] != shard_name {
                crate::say!(
                    "slot archive: ignoring state file {} in the wrong shard",
                    path.display()
                );
                continue;
            }
            let (header, state_segments, tokens) = match read_state_manifest(&path) {
                Ok(parsed) => parsed,
                Err(err) if slot_segments::classify_segment_read(&err).is_io() => {
                    return Err(err).with_context(|| format!("rebuilding from {}", path.display()));
                }
                Err(err) => {
                    crate::say!("slot archive: cannot recover {}: {err:#}", path.display());
                    continue;
                }
            };
            if state_segments.is_empty() {
                // A legacy v1 `STRSTATE` file has no refs and the manifest that held them is gone. Reconstructing
                // it would invent segment references, so it is left on disk and reported instead.
                crate::say!(
                    "slot archive: {} is a v1 state file without segment refs and cannot be rebuilt",
                    path.display()
                );
                continue;
            }
            let expected = id_for_conv(
                header.fingerprint,
                header.owner,
                tokens.len(),
                prefix_hash(&tokens),
                header.conversation.as_deref(),
            );
            if id != expected {
                crate::say!(
                    "slot archive: state file {} names entry {id}, content says {expected}; skipping",
                    path.display()
                );
                continue;
            }
            tokens_by_id.insert(id.clone(), tokens.clone());
            let mut entry = ArchiveEntry {
                id,
                file: path.clone(),
                state_file: Some(path.clone()),
                segments: state_segments,
                bytes: meta.len(),
                n_tokens: tokens.len(),
                owner: header.owner,
                // A version 3 header carries the scope; legacy v1/v2 files read back as `None`.
                conversation: header.conversation.clone(),
                fingerprint: header.fingerprint,
                prefix_hash: prefix_hash(&tokens),
                created_ms: used,
                last_used_ms: used,
                parent: None,
                pinned: false,
                reason: "recovered".to_string(),
                format: 2,
            };
            apply_recovery_sidecar(dir, &mut entry)?;
            if let Err(err) = validate_entry(&entry, segments) {
                if slot_segments::classify_segment_read(&err).is_io() {
                    // An inconclusive read must not drop the rebuilt entry: the later refcount sync and segment
                    // GC would permanently delete its exclusive segments.
                    return Err(err).with_context(|| format!("validating rebuilt entry {}", entry.id));
                }
                crate::say!("slot archive: dropping rebuilt v2 entry {}: {err:#}", entry.id);
                continue;
            }
            candidates.push(entry);
        }
    }

    // Deterministic order; a v2 row wins over a v1 row with the same content id (it is the richer format).
    candidates.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| b.format.cmp(&a.format)));
    let mut claimed: BTreeSet<String> = BTreeSet::new();
    let mut entries: BTreeMap<String, ArchiveEntry> = BTreeMap::new();
    for mut entry in candidates {
        if entries.contains_key(&entry.id) {
            crate::say!(
                "slot archive: duplicate recovered entry {}; keeping the first",
                entry.id
            );
            continue;
        }
        if entry.format == 2 {
            for segment in &entry.segments {
                if claimed.insert(segment.id.clone()) {
                    if let Some(row) = segments.segment(&segment.id) {
                        entry.bytes = entry.bytes.saturating_add(row.bytes);
                    }
                }
            }
        }
        entries.insert(entry.id.clone(), entry);
    }

    // A sidecar can be stale (the parent file was deleted, or the entry was repinned after a crash). Validate
    // each recovered link against the surviving payloads: same fingerprint, owner and conversation, and an exact
    // strict token prefix. Anything else is repaired to `None` and reported; it is never restored silently wrong.
    let links: Vec<(String, Option<String>)> =
        entries.iter().map(|(id, entry)| (id.clone(), entry.parent.clone())).collect();
    for (id, parent_id) in links {
        let Some(parent_id) = parent_id else { continue };
        let problem = match entries.get(&parent_id) {
            None => Some("parent entry did not survive".to_string()),
            Some(parent) => {
                let child = &entries[&id];
                if parent.fingerprint != child.fingerprint {
                    Some("different fingerprint".to_string())
                } else if parent.owner != child.owner {
                    Some("different owner".to_string())
                } else if parent.conversation != child.conversation {
                    Some("different conversation scope".to_string())
                } else {
                    match (tokens_by_id.get(&parent_id), tokens_by_id.get(&id)) {
                        (Some(parent_tokens), Some(child_tokens))
                            if parent_tokens.len() < child_tokens.len()
                                && child_tokens.starts_with(parent_tokens) =>
                        {
                            None
                        }
                        _ => Some("token history is not an exact strict prefix".to_string()),
                    }
                }
            }
        };
        if let Some(problem) = problem {
            crate::say!(
                "slot archive: dropping recovered parent {parent_id} of {id}: {problem}; clearing the link"
            );
            if let Some(entry) = entries.get_mut(&id) {
                entry.parent = None;
            }
        }
    }
    Ok(entries)
}

/// Fill `entry` from its recovery sidecar. Missing or structurally invalid sidecars keep the documented safe
/// defaults; an inconclusive read is propagated so the caller aborts before defaulting the entry.
fn apply_recovery_sidecar(dir: &Path, entry: &mut ArchiveEntry) -> Result<()> {
    match load_recovery_meta(dir, &entry.id) {
        Ok(meta) => {
            entry.pinned = meta.pinned;
            entry.parent = meta.parent;
            Ok(())
        }
        Err(RecoveryMetaFault::Io(err)) => {
            Err(err).with_context(|| format!("reading recovery metadata for {}", entry.id))
        }
        Err(RecoveryMetaFault::Missing) | Err(RecoveryMetaFault::Corrupt) => {
            crate::say!(
                "slot archive: {} has no usable recovery metadata; pin and parent are unavailable (defaults: unpinned, no parent; times from file mtime)",
                entry.id
            );
            Ok(())
        }
    }
}

fn mtime_ms(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as u64)
}

/// Read a full slot header and its token list. The KV payload and footer are not read.
fn read_slot(path: &Path) -> Result<(crate::slot_file::SlotHeader, Vec<u32>)> {
    let f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = BufReader::new(f);
    crate::slot_file::read_header(&mut r).with_context(|| format!("reading {}", path.display()))
}

// ---------------------------------------------------------------------------------------------------------
// Filesystem helpers
// ---------------------------------------------------------------------------------------------------------

/// Create `dir` (and parents) when missing, with mode 0700 on Unix. An existing directory is left untouched.
fn ensure_dir(dir: &Path) -> Result<()> {
    match fs::metadata(dir) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => bail!("slot archive path {} exists but is not a directory", dir.display()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(dir)
                .with_context(|| format!("creating the archive directory {}", dir.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).with_context(|| {
                    format!("setting mode 0700 on the archive directory {}", dir.display())
                })?;
            }
            Ok(())
        }
        Err(err) => Err(err).with_context(|| format!("stat {}", dir.display())),
    }
}

/// Build the manifest-relative `file` value with forward slashes.
fn relative_string(dir: &Path, file: &Path) -> String {
    let Ok(rel) = file.strip_prefix(dir) else {
        return file.to_string_lossy().into_owned();
    };
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Write `data` to `manifest.json` via a temp file + `sync_all` + rename, then fsync the directory
/// (best effort).
fn write_atomic(dir: &Path, data: &[u8]) -> Result<()> {
    let manifest = dir.join(MANIFEST);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut tmp = dir.join(format!("{MANIFEST}.tmp.{}.{nanos}", std::process::id()));
    let mut file = {
        let mut attempt = 0u32;
        loop {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&tmp) {
                Ok(file) => break file,
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempt < 16 => {
                    attempt += 1;
                    tmp = dir.join(format!(
                        "{MANIFEST}.tmp.{}.{nanos}.{attempt}",
                        std::process::id()
                    ));
                }
                Err(err) => {
                    return Err(err).with_context(|| format!("creating {}", tmp.display()));
                }
            }
        }
    };

    let mut write = || -> Result<()> {
        file.write_all(data).context("writing the archive manifest")?;
        file.sync_all().context("syncing the archive manifest")?;
        Ok(())
    };
    if let Err(err) = write() {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    drop(file);

    if let Err(err) = fs::rename(&tmp, &manifest) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| {
            format!("renaming {} to {}", tmp.display(), manifest.display())
        });
    }

    #[cfg(unix)]
    {
        if let Ok(dir_file) = fs::File::open(dir) {
            let _ = dir_file.sync_all();
        }
    }
    Ok(())
}

/// Remove temp files left by a crashed writer: `manifest.json.tmp.*` at the top and `*.tmp*` in the shards.
fn remove_stale_temps(dir: &Path) {
    let Ok(root) = fs::read_dir(dir) else { return };
    for entry in root.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => {
                if let Ok(files) = fs::read_dir(&path) {
                    for file in files.flatten() {
                        let file_name = file.file_name().to_string_lossy().into_owned();
                        if file_name.contains(".tmp") {
                            let _ = fs::remove_file(file.path());
                        }
                    }
                }
            }
            _ if name.starts_with("manifest.json.tmp.") || name.ends_with(".tmp") => {
                let _ = fs::remove_file(&path);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slot_file::{self, SlotHeader};
    use std::time::Duration;

    const FP: u64 = 0xa1b2_c3d4_e5f6_0718;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "strata-slot-archive-{name}-{}-{nanos}",
                std::process::id()
            ));
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn config(dir: &Path) -> ArchiveConfig {
        ArchiveConfig {
            dir: dir.to_path_buf(),
            budget_bytes: RESERVE_BYTES + 1_000_000,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        }
    }

    fn write_slot(path: &Path, owner: u64, fingerprint: u64, tokens: &[u32]) -> u64 {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut file = fs::File::create(path).unwrap();
        let header = SlotHeader {
            fingerprint,
            n_tokens: tokens.len() as u64,
            rope_offset: 0,
            owner,
            flags: 0,
            n_parts: 0,
        };
        slot_file::write_header(&mut file, &header, tokens).unwrap();
        let payload = slot_file::HEADER_LEN + 4 * tokens.len() as u64;
        slot_file::write_footer(&mut file, payload).unwrap();
        file.sync_all().unwrap();
        fs::metadata(path).unwrap().len()
    }

    fn save(archive: &mut Archive, owner: u64, tokens: &[u32]) -> ArchiveEntry {
        match archive.prepare_save(owner, tokens, FP, "test").unwrap() {
            SaveSlot::Existing(entry) => entry,
            SaveSlot::New { id, path, .. } => {
                write_slot(&path, owner, FP, tokens);
                archive
                    .commit_save(&id, &path, owner, tokens, FP, "test")
                    .unwrap()
            }
        }
    }

    fn save_conv(
        archive: &mut Archive,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
    ) -> ArchiveEntry {
        match archive.prepare_save_conv(owner, conversation, tokens, FP, "test").unwrap() {
            SaveSlot::Existing(entry) => entry,
            SaveSlot::New { id, path, .. } => {
                write_slot(&path, owner, FP, tokens);
                archive
                    .commit_save_conv(&id, &path, owner, conversation, tokens, FP, "test")
                    .unwrap()
            }
        }
    }

    fn archive_segment_file(dir: &Path, id: &str) -> PathBuf {
        dir.join(slot_segments::SEGMENTS_DIR).join(&id[..2]).join(format!("{id}.seg"))
    }

    fn manifest_json(dir: &Path) -> serde_json::Value {
        serde_json::from_slice(&fs::read(dir.join(MANIFEST)).unwrap()).unwrap()
    }

    fn write_manifest_json(dir: &Path, value: &serde_json::Value) {
        fs::write(dir.join(MANIFEST), serde_json::to_vec(value).unwrap()).unwrap();
    }

    fn set_last_used(archive: &mut Archive, id: &str, used: u64) {
        archive.entries.get_mut(id).unwrap().last_used_ms = used;
    }

    #[test]
    fn archive_is_send_and_has_no_gpu_dependency() {
        fn is_send<T: Send>() {}
        is_send::<Archive>();
    }

    #[test]
    fn manifest_round_trip_and_relative_paths() {
        let tmp = TempDir::new("roundtrip");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (100..140).collect();
        let entry = save(&mut archive, 7, &tokens);
        assert_eq!(entry.n_tokens, tokens.len());
        assert_eq!(entry.owner, 7);
        assert_eq!(entry.fingerprint, FP);
        assert_eq!(entry.prefix_hash, prefix_hash(&tokens));
        assert_eq!(entry.format, 1);
        assert!(entry.file.is_absolute());
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.stats().bytes, entry.bytes);

        let json = manifest_json(dir);
        assert_eq!(json["version"], 1);
        let file = json["entries"][0]["file"].as_str().unwrap();
        assert!(!file.starts_with('/'), "relative path expected, got {file}");
        assert_eq!(
            json["entries"][0]["fingerprint"].as_str().unwrap(),
            format!("{FP:016x}")
        );
        drop(archive);

        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, entry.id);
        assert_eq!(entries[0].bytes, entry.bytes);
        assert_eq!(entries[0].prefix_hash, entry.prefix_hash);
        assert_eq!(entries[0].file, entry.file);
        assert_eq!(entries[0].reason, "test");
        assert!(!entries[0].pinned);
    }

    #[test]
    fn open_rebuilds_from_orphan_files() {
        let tmp = TempDir::new("rebuild");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 2, &(100..=120).collect::<Vec<_>>());
        // An orphan file that never made it into the manifest.
        let orphan_tokens: Vec<u32> = (500..=509).collect();
        let orphan_path = dir.join("fe").join("orphan.slot");
        write_slot(&orphan_path, 3, FP, &orphan_tokens);
        // A stale temp file, which startup must delete.
        let stale = dir.join("fe").join(".old.123.456.tmp");
        fs::write(&stale, b"junk").unwrap();

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let mut entries = archive.list(None, 0);
        entries.sort_by(|x, y| x.n_tokens.cmp(&y.n_tokens));
        assert_eq!(entries.len(), 3, "{entries:?}");
        assert!(entries.iter().all(|e| e.reason == "recovered"));
        assert!(entries.iter().all(|e| e.parent.is_none()));
        assert!(entries.iter().any(|e| e.id == a.id));
        assert!(entries.iter().any(|e| e.id == b.id));
        assert!(entries.iter().any(|e| e.n_tokens == orphan_tokens.len()));
        assert!(!stale.exists());
        // The rebuilt manifest exists and lists all three.
        assert_eq!(manifest_json(dir)["entries"].as_array().unwrap().len(), 3);
        assert!(dir.join(MANIFEST).exists());
    }

    #[test]
    fn corrupt_manifest_is_moved_aside_and_rebuilt() {
        let tmp = TempDir::new("corrupt");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=8).collect::<Vec<_>>());
        drop(archive);

        fs::write(dir.join(MANIFEST), b"{ this is not json").unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.list(None, 0)[0].id, entry.id);
        let bad: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("manifest.json.bad."))
            .collect();
        assert_eq!(bad.len(), 1, "{bad:?}");
        // The rebuilt manifest parses again.
        assert_eq!(manifest_json(dir)["version"], 1);
    }

    #[test]
    fn dedupe_returns_existing_and_writes_one_file() {
        let tmp = TempDir::new("dedupe");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (10..30).collect();
        let entry = save(&mut archive, 5, &tokens);

        match archive.prepare_save(5, &tokens, FP, "again").unwrap() {
            SaveSlot::Existing(existing) => {
                assert_eq!(existing.id, entry.id);
                assert_eq!(existing.file, entry.file);
            }
            SaveSlot::New { .. } => panic!("expected Existing"),
        }
        assert_eq!(archive.stats().entries, 1);
        // One payload plus its additive recovery-metadata sidecar; no second slot payload was written.
        let files: Vec<String> = fs::read_dir(entry.file.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|f| f.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files.iter().filter(|name| name.ends_with(".slot")).count(), 1, "{files:?}");
        assert_eq!(files.iter().filter(|name| name.ends_with(RECOVERY_META_SUFFIX)).count(), 1, "{files:?}");
    }

    #[test]
    fn prepare_save_path_and_min_tokens() {
        let tmp = TempDir::new("prepare");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.min_tokens = 5;
        let mut archive = Archive::open(cfg).unwrap();
        let err = match archive.prepare_save(1, &[1, 2, 3, 4], FP, "test") {
            Err(err) => err,
            Ok(_) => panic!("a history below min_tokens must be rejected"),
        };
        assert!(err.to_string().contains("min_tokens"), "{err}");
        assert_eq!(archive.stats().entries, 0);

        let tokens: Vec<u32> = (1..=5).collect();
        match archive.prepare_save(1, &tokens, FP, "test").unwrap() {
            SaveSlot::New { id, path, .. } => {
                let shard = &id[..2];
                assert_eq!(path, dir.join(shard).join(format!("{id}.slot")));
                assert!(path.parent().unwrap().is_dir());
                assert!(id.starts_with(&format!("{FP:016x}-0000000000000001-5-")));
            }
            SaveSlot::Existing(_) => panic!("expected New"),
        }
    }

    #[test]
    fn lookup_finds_the_longest_exact_prefix() {
        let tmp = TempDir::new("lookup");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        let short = save(&mut archive, 1, &tokens[..4]);
        let long = save(&mut archive, 1, &tokens[..6]);
        // Lazy lineage: the ancestor survives the commit, so both lengths are lookup candidates.
        assert_eq!(archive.stats().entries, 2);

        let hit = archive.lookup(1, &tokens, 8, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, long.id);
        assert_eq!(hit.n_tokens, 6);
        let stats = archive.stats();
        assert_eq!((stats.hits, stats.misses), (1, 0));

        // `keep` and `ctx` cap the match; a shorter entry still wins.
        let hit = archive.lookup(1, &tokens, 4, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, short.id);
        assert!(archive.lookup(1, &tokens, 2, FP, 100).unwrap().is_none());
        let hit = archive.lookup(1, &tokens, 8, FP, 5).unwrap().unwrap();
        assert_eq!(hit.id, short.id, "ctx must exclude the length-6 entry");
        assert!(archive.lookup(1, &tokens, 8, FP, 3).unwrap().is_none());
        assert_eq!(archive.stats().misses, 2);

        // Exact token equality, not only equality of the shared prefix: a change inside the saved prefix
        // rejects the entry; a change after it still matches the shorter prefix.
        let mut inside = tokens.clone();
        inside[3] = 999;
        assert!(archive.lookup(1, &inside, 8, FP, 100).unwrap().is_none());
        let mut after = tokens.clone();
        after[5] = 999;
        assert_eq!(
            archive.lookup(1, &after, 8, FP, 100).unwrap().unwrap().id,
            short.id
        );
    }

    #[test]
    fn lookup_rejects_a_hash_only_false_candidate() {
        let tmp = TempDir::new("collision");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let request: Vec<u32> = (1..=8).collect();
        let real = save(&mut archive, 1, &request[..4]);

        // Plant an entry whose manifest hash matches the request prefix of length 6 but whose file holds
        // different tokens. `lookup` must fall through to the real shorter entry.
        let bogus_tokens: Vec<u32> = vec![91, 92, 93, 94, 95, 96];
        let bogus_hash = prefix_hash(&request[..6]);
        let bogus_id = id_for(FP, 1, 6, bogus_hash);
        let bogus_rel = format!("ff/{bogus_id}.slot");
        let bogus_path = dir.join(&bogus_rel);
        let bogus_bytes = write_slot(&bogus_path, 1, FP, &bogus_tokens);

        let mut json = manifest_json(dir);
        let now = now_ms();
        json["entries"].as_array_mut().unwrap().push(serde_json::json!({
            "id": bogus_id,
            "file": bogus_rel,
            "bytes": bogus_bytes,
            "n_tokens": 6,
            "owner": 1,
            "fingerprint": format!("{FP:016x}"),
            "prefix_hash": format!("{bogus_hash:016x}"),
            "created_ms": now,
            "last_used_ms": now,
            "parent": null,
            "pinned": false,
            "reason": "test",
            "format": 1
        }));
        write_manifest_json(dir, &json);

        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 2);
        // Hash-only matching sees the length-6 candidate...
        assert_eq!(
            archive.longest_prefix(1, &request, FP).unwrap().n_tokens,
            6
        );
        // ...but the exact lookup rejects it and returns the length-4 entry.
        let hit = archive.lookup(1, &request, 8, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, real.id);
        assert_eq!(hit.n_tokens, 4);
    }

    #[test]
    fn owner_and_fingerprint_isolation() {
        let tmp = TempDir::new("owner");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=10).collect();
        save(&mut archive, 1, &tokens);

        assert!(archive.lookup(2, &tokens, 10, FP, 100).unwrap().is_none());
        assert!(archive.longest_prefix(2, &tokens, FP).is_none());
        assert!(archive.list(Some(2), 0).is_empty());
        assert_eq!(archive.list(Some(1), 0).len(), 1);
        assert!(archive.lookup(1, &tokens, 10, FP ^ 1, 100).unwrap().is_none());
        assert!(archive.list(None, 0).len() == 1);
        assert!(archive.lookup(1, &tokens, 10, FP, 100).unwrap().is_some());
    }

    #[test]
    fn conversation_ids_isolate_same_owner_and_tokens() {
        let tmp = TempDir::new("conv-isolation");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();

        // Two agents with the same owner and the same history: distinct ids, per-conversation lineage.
        let a_short = save_conv(&mut archive, 7, Some("agent-a"), &tokens[..6]);
        let a_long = save_conv(&mut archive, 7, Some("agent-a"), &tokens);
        assert_eq!(a_long.parent.as_deref(), Some(a_short.id.as_str()));
        let b_long = save_conv(&mut archive, 7, Some("agent-b"), &tokens);
        assert!(b_long.parent.is_none(), "agent-b must not inherit agent-a's lineage");
        assert_ne!(a_long.id, b_long.id, "entry ids must not collide across conversations");
        assert_eq!(archive.stats().entries, 3);

        // Saving the same history again only dedupes inside the same conversation.
        assert!(matches!(
            archive.prepare_save_conv(7, Some("agent-a"), &tokens, FP, "again"),
            Ok(SaveSlot::Existing(entry)) if entry.id == a_long.id
        ));
        assert!(matches!(
            archive.prepare_save_conv(7, Some("agent-c"), &tokens, FP, "again"),
            Ok(SaveSlot::New { .. })
        ));

        // Exact lookups and their leases only see the requested conversation.
        let (hit, _lease) = archive
            .lookup_leased_conv(7, Some("agent-a"), &tokens, 12, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.id, a_long.id);
        let (hit, _lease) = archive
            .lookup_leased_conv(7, Some("agent-b"), &tokens, 12, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.id, b_long.id);
        assert!(archive.lookup_leased_conv(7, Some("agent-c"), &tokens, 12, FP, 100).unwrap().is_none());
        assert!(archive.lookup_leased_conv(7, None, &tokens, 12, FP, 100).unwrap().is_none());

        // The min-delta heuristic is isolated in the same way.
        assert_eq!(archive.longest_prefix_conv(7, Some("agent-a"), &tokens, FP).unwrap().id, a_long.id);
        assert_eq!(archive.longest_prefix_conv(7, Some("agent-b"), &tokens, FP).unwrap().id, b_long.id);
        assert!(archive.longest_prefix_conv(7, Some("agent-c"), &tokens, FP).is_none());

        // A commit whose conversation disagrees with the reserved id is refused.
        let other: Vec<u32> = (30..=40).collect();
        let (id, path) = match archive.prepare_save_conv(7, Some("agent-a"), &other, FP, "test").unwrap() {
            SaveSlot::New { id, path, .. } => (id, path),
            SaveSlot::Existing(_) => panic!("expected New"),
        };
        write_slot(&path, 7, FP, &other);
        assert!(archive
            .commit_save_conv(&id, &path, 7, Some("agent-b"), &other, FP, "test")
            .is_err());
        let _ = fs::remove_file(&path);

        // Both conversations survive a manifest round trip, with their scopes intact.
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 3, "{entries:?}");
        for entry in &entries {
            let expected = if entry.id == b_long.id { "agent-b" } else { "agent-a" };
            assert_eq!(entry.conversation.as_deref(), Some(expected), "{entry:?}");
        }
    }

    #[test]
    fn none_conversation_matches_only_none_entries() {
        let tmp = TempDir::new("conv-none");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=10).collect();
        let unscoped = save(&mut archive, 7, &tokens);
        let scoped = save_conv(&mut archive, 7, Some("thread-1"), &tokens);
        assert!(unscoped.conversation.is_none());
        assert_eq!(scoped.conversation.as_deref(), Some("thread-1"));

        let (hit, _lease) = archive
            .lookup_leased_conv(7, None, &tokens, 10, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.id, unscoped.id);
        assert_eq!(archive.longest_prefix_conv(7, None, &tokens, FP).unwrap().id, unscoped.id);
        let (hit, _lease) = archive
            .lookup_leased_conv(7, Some("thread-1"), &tokens, 10, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.id, scoped.id);

        // Old v1 manifest rows have no conversation field and deserialize as `None`.
        let json = manifest_json(dir);
        let rows = json["entries"].as_array().unwrap();
        let unscoped_row = rows.iter().find(|row| row["id"] == unscoped.id).unwrap();
        assert!(unscoped_row.get("conversation").is_none());
        let scoped_row = rows.iter().find(|row| row["id"] == scoped.id).unwrap();
        assert_eq!(scoped_row["conversation"].as_str(), Some("thread-1"));
        drop(archive);

        let mut archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.iter().find(|e| e.id == unscoped.id).unwrap().conversation, None);
        assert_eq!(
            entries.iter().find(|e| e.id == scoped.id).unwrap().conversation.as_deref(),
            Some("thread-1")
        );
        assert_eq!(archive.lookup(7, &tokens, 10, FP, 100).unwrap().unwrap().id, unscoped.id);
        assert_eq!(archive.longest_prefix(7, &tokens, FP).unwrap().id, unscoped.id);
    }

    #[test]
    fn legacy_methods_still_ignore_conversation_scoped_entries() {
        let tmp = TempDir::new("conv-legacy");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=9).collect();
        let legacy = save(&mut archive, 3, &tokens);
        let scoped = save_conv(&mut archive, 3, Some("other"), &tokens);
        assert_ne!(legacy.id, scoped.id);

        // prepare_save / commit_save keep the original id scheme and dedupe only the unscoped entry.
        assert!(matches!(
            archive.prepare_save(3, &tokens, FP, "again"),
            Ok(SaveSlot::Existing(entry)) if entry.id == legacy.id
        ));
        let fresh: Vec<u32> = (20..=29).collect();
        let (id, path) = match archive.prepare_save(3, &fresh, FP, "legacy").unwrap() {
            SaveSlot::New { id, path, .. } => (id, path),
            SaveSlot::Existing(_) => panic!("expected New"),
        };
        assert_eq!(id, id_for(FP, 3, fresh.len(), prefix_hash(&fresh)));
        write_slot(&path, 3, FP, &fresh);
        let committed = archive.commit_save(&id, &path, 3, &fresh, FP, "legacy").unwrap();
        assert!(committed.conversation.is_none());

        // The legacy lookups never see the conversation-scoped entry.
        assert_eq!(archive.lookup(3, &tokens, 9, FP, 100).unwrap().unwrap().id, legacy.id);
        let (hit, _lease) = archive.lookup_leased(3, &tokens, 9, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, legacy.id);
        assert_eq!(archive.longest_prefix(3, &tokens, FP).unwrap().id, legacy.id);
        // The scoped API still sees its own entry.
        let (hit, _lease) = archive
            .lookup_leased_conv(3, Some("other"), &tokens, 9, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.id, scoped.id);
    }

    #[test]
    fn list_is_newest_used_first_with_limit() {
        let tmp = TempDir::new("list");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(5));
        let b = save(&mut archive, 1, &(10..=16).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(5));
        archive.touch(&a.id);

        let all = archive.list(None, 0);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, a.id);
        assert_eq!(all[1].id, b.id);
        assert_eq!(archive.list(None, 1).len(), 1);
        assert_eq!(archive.list(None, 1)[0].id, a.id);
        // `touch` persisted the new order.
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.list(None, 0)[0].id, a.id);
    }

    #[test]
    fn budget_evicts_old_unpinned_entries() {
        let tmp = TempDir::new("budget");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 400;
        let mut archive = Archive::open(cfg).unwrap();
        let mut saved = Vec::new();
        for i in 0..6u32 {
            // Distinct first token: no lineage relationship, so `versions` pruning does not interfere.
            let tokens: Vec<u32> = (0..10).map(|j| i * 1000 + j + 1).collect();
            std::thread::sleep(Duration::from_millis(2));
            saved.push(save(&mut archive, 1, &tokens));
        }
        let limit = RESERVE_BYTES + 400 - RESERVE_BYTES;
        assert!(archive.stats().bytes <= limit, "{:?}", archive.stats());
        assert!(archive.stats().evictions > 0);
        let remaining: Vec<String> = archive.list(None, 0).into_iter().map(|e| e.id).collect();
        assert!(remaining.contains(&saved[5].id), "the newest entry must survive");
        assert!(!remaining.contains(&saved[0].id), "the oldest entry must be evicted");
    }

    #[test]
    fn budget_rejects_an_entry_that_cannot_fit_and_deletes_it() {
        let tmp = TempDir::new("toobig");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 50;
        let mut archive = Archive::open(cfg).unwrap();
        let tokens: Vec<u32> = (1..=10).collect();
        let (id, path) = match archive.prepare_save(1, &tokens, FP, "test").unwrap() {
            SaveSlot::New { id, path, .. } => (id, path),
            SaveSlot::Existing(_) => panic!("expected New"),
        };
        write_slot(&path, 1, FP, &tokens);
        assert!(path.exists());
        let err = archive
            .commit_save(&id, &path, 1, &tokens, FP, "test")
            .unwrap_err();
        assert!(err.to_string().contains("does not fit"), "{err}");
        assert!(!path.exists(), "the rejected file must be deleted");
        assert_eq!(archive.stats().entries, 0);
    }

    #[test]
    fn versions_prune_lineage_lazily() {
        let tmp = TempDir::new("versions");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=40).collect();
        let a = save(&mut archive, 1, &tokens[..10]);
        let b = save(&mut archive, 1, &tokens[..20]);
        let c = save(&mut archive, 1, &tokens[..30]);
        assert_eq!(b.parent.as_deref(), Some(a.id.as_str()));
        assert_eq!(c.parent.as_deref(), Some(b.id.as_str()));
        // Commits are lazy: all three survive even with the default `versions = 1`.
        assert_eq!(
            archive.list(None, 0).len(),
            3,
            "commit_save must not prune ancestors"
        );
        assert!(a.file.exists() && b.file.exists());

        // Only budget pressure applies the versions policy.
        drop(archive);
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + c.bytes;
        let mut archive = Archive::open(cfg).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 2);
        let left = archive.list(None, 0);
        assert_eq!(left.len(), 1, "{left:?}");
        assert_eq!(left[0].id, c.id);
        assert!(!a.file.exists());
        assert!(!b.file.exists());

        // `versions = 2` keeps the two newest entries of a lineage.
        drop(archive);
        archive = Archive::open(config(dir)).unwrap();
        archive.delete(&c.id).unwrap();
        let base: Vec<u32> = (100..=140).collect();
        let _e1 = save(&mut archive, 1, &base[..10]);
        let _e2 = save(&mut archive, 1, &base[..20]);
        let e3 = save(&mut archive, 1, &base[..30]);
        let e4 = save(&mut archive, 1, &base[..40]);
        assert_eq!(archive.list(None, 0).len(), 4);
        drop(archive);

        let mut cfg = config(dir);
        cfg.versions = 2;
        cfg.budget_bytes = RESERVE_BYTES + e3.bytes + e4.bytes;
        let mut archive = Archive::open(cfg).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 2);
        let mut left = archive.list(None, 0);
        left.sort_by_key(|e| e.n_tokens);
        assert_eq!(left.len(), 2, "{left:?}");
        assert_eq!(left[0].id, e3.id);
        assert_eq!(left[1].id, e4.id);
    }

    #[test]
    fn delete_removes_the_file_and_persists() {
        let tmp = TempDir::new("delete");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=7).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=27).collect::<Vec<_>>());
        let freed = archive.delete(&a.id).unwrap();
        assert_eq!(freed, a.bytes);
        assert!(!a.file.exists());
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.delete("no-such-id").unwrap(), 0);
        assert_eq!(archive.list(None, 0)[0].id, b.id);
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.stats().bytes, b.bytes);
    }

    #[test]
    fn gc_evicts_missing_files_then_lru_to_target() {
        let tmp = TempDir::new("gc");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 10_000;
        let mut archive = Archive::open(cfg).unwrap();
        let mut saved = Vec::new();
        for i in 0..4u32 {
            let tokens: Vec<u32> = (0..10).map(|j| i * 1000 + j + 1).collect();
            std::thread::sleep(Duration::from_millis(2));
            saved.push(save(&mut archive, 1, &tokens));
        }
        // An entry whose file disappeared is unusable and goes first.
        fs::remove_file(&saved[1].file).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 1);
        assert!(report.freed_bytes > 0);
        assert!(!archive.list(None, 0).iter().any(|e| e.id == saved[1].id));
        assert_eq!(archive.stats().entries, 3);
        // Nothing else needs eviction at this budget.
        assert_eq!(archive.gc().unwrap().evicted, 0);

        // Shrink the budget: GC evicts oldest-first down to budget - reserve.
        drop(archive);
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 250;
        let mut archive = Archive::open(cfg).unwrap();
        let report = archive.gc().unwrap();
        assert!(report.evicted >= 1);
        assert!(archive.stats().bytes <= 250, "{:?}", archive.stats());
        assert_eq!(archive.stats().entries, 2);
    }

    #[test]
    fn entry_path_rejects_escapes_and_open_rebuilds_over_them() {
        let dir = Path::new("/tmp/archive");
        assert!(entry_path(dir, "/etc/passwd").is_err());
        assert!(entry_path(dir, "../evil.slot").is_err());
        assert!(entry_path(dir, "a/../../evil.slot").is_err());
        assert_eq!(
            entry_path(dir, "ab/x.slot").unwrap(),
            PathBuf::from("/tmp/archive/ab/x.slot")
        );

        // A manifest with a traversal path is treated as corrupt and rebuilt from the shards.
        let tmp = TempDir::new("paths");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        drop(archive);
        let mut json = manifest_json(dir);
        json["entries"][0]["file"] = serde_json::Value::String("../evil.slot".to_string());
        write_manifest_json(dir, &json);

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.list(None, 0)[0].id, entry.id);
        let bad = fs::read_dir(dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with("manifest.json.bad."));
        assert!(bad);
    }

    #[test]
    fn open_drops_entries_whose_file_is_missing() {
        let tmp = TempDir::new("missing");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=26).collect::<Vec<_>>());
        drop(archive);
        fs::remove_file(&a.file).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.list(None, 0)[0].id, b.id);
        // The manifest was rewritten without the dead row.
        assert_eq!(manifest_json(dir)["entries"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn lease_blocks_delete_and_gc() {
        let tmp = TempDir::new("leased");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=8).collect::<Vec<_>>());

        let lease = archive.lease(&entry.id).unwrap();
        assert_eq!(lease.id(), entry.id);
        assert_eq!(archive.leases(&entry.id), 1);
        let err = archive.delete(&entry.id).unwrap_err();
        assert!(err.to_string().contains("leased"), "{err}");
        assert!(entry.file.exists());
        assert_eq!(archive.stats().entries, 1);
        drop(lease);
        assert_eq!(archive.leases(&entry.id), 0);
        assert_eq!(archive.delete(&entry.id).unwrap(), entry.bytes);
        assert!(!entry.file.exists());

        // GC skips a leased entry even when the budget is over the target.
        let entry = save(&mut archive, 2, &(20..=28).collect::<Vec<_>>());
        drop(archive);
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 1;
        let mut archive = Archive::open(cfg).unwrap();
        let lease = archive.lease(&entry.id).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 0);
        assert_eq!(report.freed_bytes, 0);
        assert!(entry.file.exists());
        assert_eq!(archive.leases(&entry.id), 1);

        drop(lease);
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 1);
        assert_eq!(report.freed_bytes, entry.bytes);
        assert!(!entry.file.exists());
        assert_eq!(archive.stats().entries, 0);
    }

    /// An async v2 restore holds its lookup lease through the reader thread: DELETE and GC must leave the entry and
    /// its segment refs alone until the source is dropped and the reader joined. Normal refcounting resumes after.
    #[test]
    fn async_restore_lease_blocks_delete_and_gc_until_join() {
        let tmp = TempDir::new("async-lease");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 1; // any entry makes the archive over target for GC
        let mut archive = Archive::open(cfg).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        let entry = v2_entry(&mut archive, 4, &tokens, "async-lease");
        let segment_id = entry.segments[0].id.clone();
        let state_path = entry.state_file.clone().unwrap();
        let archive = Arc::new(Mutex::new(archive));
        let lease = archive.lock().unwrap().lease(&entry.id).unwrap();

        let (_plan, source, reader) =
            start_async_segmented_restore(Arc::clone(&archive), entry.clone(), Some(lease)).unwrap();
        {
            let mut a = archive.lock().unwrap();
            assert!(a.delete(&entry.id).is_err(), "a leased entry cannot be deleted");
            let report = a.gc().unwrap();
            assert_eq!(report.evicted, 0, "GC must skip a leased entry");
            assert_eq!(a.leases(&entry.id), 1);
            assert!(state_path.exists());
            assert!(a.segments().segment(&segment_id).is_some(), "segment refs survive the lease");
        }
        drop(source);
        reader.join().unwrap();
        {
            let mut a = archive.lock().unwrap();
            assert_eq!(a.leases(&entry.id), 0, "joining the reader releases the lease");
            assert_eq!(a.delete(&entry.id).unwrap(), entry.bytes);
            assert!(!state_path.exists());
            assert!(a.segments().segment(&segment_id).is_none(), "delete releases shared refs exactly once");
        }
    }

    #[test]
    fn double_lease_needs_two_drops() {
        let tmp = TempDir::new("double-lease");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=7).collect::<Vec<_>>());

        let first = archive.lease(&entry.id).unwrap();
        let second = archive.lease(&entry.id).unwrap();
        assert_eq!(archive.leases(&entry.id), 2);
        drop(first);
        assert_eq!(archive.leases(&entry.id), 1);
        assert!(
            archive.delete(&entry.id).is_err(),
            "one lease must still block delete"
        );
        drop(second);
        assert_eq!(archive.leases(&entry.id), 0);
        assert_eq!(archive.delete(&entry.id).unwrap(), entry.bytes);

        // Unknown ids cannot be leased; a stale guard is harmless.
        assert!(archive.lease("0000000000000000").is_none());
        assert_eq!(archive.leases("no-such-entry"), 0);
    }

    #[test]
    fn lookup_leased_matches_lookup_and_counts() {
        let tmp = TempDir::new("lookup-leased");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        let short = save(&mut archive, 1, &tokens[..4]);
        let long = save(&mut archive, 1, &tokens[..6]);

        let (hit, lease) = archive.lookup_leased(1, &tokens, 8, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, long.id);
        assert_eq!(hit.n_tokens, 6);
        assert_eq!(archive.leases(&long.id), 1);
        assert_eq!(archive.leases(&short.id), 0);
        assert_eq!(archive.stats().hits, 1);

        // Same exact match as the unleased lookup.
        let unleased = archive.lookup(1, &tokens, 8, FP, 100).unwrap().unwrap();
        assert_eq!(unleased.id, long.id);
        assert_eq!(archive.stats().hits, 2);

        // A miss increments the miss counter and takes no lease.
        assert!(archive.lookup_leased(2, &tokens, 8, FP, 100).unwrap().is_none());
        assert_eq!(archive.stats().misses, 1);
        assert_eq!(archive.leases(&long.id), 1);
        // `keep`/`ctx` behave exactly as in `lookup`.
        let (hit, short_lease) = archive.lookup_leased(1, &tokens, 4, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, short.id);
        assert_eq!(archive.stats().hits, 3);
        assert_eq!(archive.leases(&short.id), 1);
        drop(short_lease);

        // The lookup lease protects the entry from DELETE.
        assert!(archive.delete(&long.id).is_err());
        drop(lease);
        assert_eq!(archive.leases(&long.id), 0);
        assert_eq!(archive.delete(&long.id).unwrap(), long.bytes);
    }

    #[test]
    fn leases_do_not_leak_after_drop() {
        let tmp = TempDir::new("lease-leak");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=9).collect::<Vec<_>>());

        for _ in 0..64 {
            let lease = archive.lease(&entry.id).unwrap();
            assert_eq!(archive.leases(&entry.id), 1);
            drop(lease);
        }
        assert_eq!(archive.leases(&entry.id), 0);

        // A guard can outlive the Archive: dropping it must not panic or leak into a reopened store.
        let lease = archive.lease(&entry.id).unwrap();
        drop(archive);
        drop(lease);

        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.leases(&entry.id), 0);
        assert_eq!(archive.delete(&entry.id).unwrap(), entry.bytes);
        assert!(archive.list(None, 0).is_empty());
    }

    #[test]
    fn unused_admission_lease_is_released() {
        let tmp = TempDir::new("admission-lease");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        let hit = save(&mut archive, 7, &tokens[..8]);

        // A divergent resident history of 12 tokens only offers 4 reusable tokens: the 8-token disk hit must be
        // admitted, so its lease stays alive until the restore consumes it.
        let ram = resident_reusable_prefix(0, 4, 12, true);
        assert!(disk_hit_beats_resident(ram, 8, 12), "the disk hit must beat a divergent resident history");
        let admitted = archive.lookup_leased_conv(7, None, &tokens, 12, FP, 100).unwrap().unwrap();
        assert_eq!(admitted.0.id, hit.id);
        assert_eq!(archive.leases(&hit.id), 1);
        assert!(archive.delete(&hit.id).is_err(), "an admitted hit keeps its lease");
        drop(admitted);

        // A tie (or a hit that cannot fit `keep`) declines the hit: its lease is released, so DELETE succeeds.
        let ram_tie = resident_reusable_prefix(0, 8, 8, true);
        assert!(!disk_hit_beats_resident(ram_tie, 8, 12));
        let declined = archive.lookup_leased_conv(7, None, &tokens, 12, FP, 100).unwrap().unwrap();
        assert_eq!(archive.leases(&hit.id), 1);
        drop(declined);
        assert_eq!(archive.leases(&hit.id), 0, "a declined hit must not keep a lease");
        assert_eq!(archive.delete(&hit.id).unwrap(), hit.bytes);
    }

    #[test]
    fn policy_is_off_by_default_and_round_trips() {
        let tmp = TempDir::new("policy");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.policy(), (0, 0, 0));
        archive.set_policy(86_400_000, 1 << 30, 1 << 28);
        assert_eq!(archive.policy(), (86_400_000, 1 << 30, 1 << 28));
        archive.set_policy(0, 0, 0);
        assert_eq!(archive.policy(), (0, 0, 0));
    }

    #[test]
    fn ttl_evicts_expired_and_keeps_fresh() {
        let tmp = TempDir::new("ttl");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let old = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let fresh = save(&mut archive, 1, &(20..=25).collect::<Vec<_>>());
        archive.set_policy(1_000, 0, 0);
        let now = now_ms();
        set_last_used(&mut archive, &old.id, now.saturating_sub(10_000));
        set_last_used(&mut archive, &fresh.id, now.saturating_sub(100));

        let report = archive.gc().unwrap();
        assert_eq!((report.evicted, report.expired), (1, 1), "{report:?}");
        assert!(report.freed_bytes >= old.bytes);
        assert!(!old.file.exists(), "the expired file must be removed");
        assert!(fresh.file.exists(), "the fresh entry must survive");
        assert_eq!(archive.stats().expired, 1);
        assert_eq!(archive.list(None, 0).len(), 1);

        // A `last_used_ms` in the future (clock skew) must not expire or panic.
        set_last_used(&mut archive, &fresh.id, now.saturating_add(1_000_000));
        let report = archive.gc().unwrap();
        assert_eq!((report.evicted, report.expired), (0, 0));
        assert!(fresh.file.exists());
    }

    #[test]
    fn ttl_zero_is_off() {
        let tmp = TempDir::new("ttl-off");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        set_last_used(&mut archive, &entry.id, 0);
        let report = archive.gc().unwrap();
        assert_eq!((report.evicted, report.expired), (0, 0));
        assert_eq!(archive.stats().expired, 0);
        assert!(entry.file.exists());
        assert_eq!(archive.stats().entries, 1);
    }

    #[test]
    fn per_key_quota_evicts_only_that_owner() {
        let tmp = TempDir::new("perkey");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a1 = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(2));
        let a2 = save(&mut archive, 1, &(21..=30).collect::<Vec<_>>());
        // Owner 0 is a normal bucket, not a special case.
        let b1 = save(&mut archive, 0, &(41..=50).collect::<Vec<_>>());
        assert_eq!(a1.bytes, a2.bytes);

        // Room for two entries per owner: the third owner-1 save evicts owner 1's oldest entry only.
        archive.set_policy(0, a1.bytes * 2 + 26, 0);
        std::thread::sleep(Duration::from_millis(2));
        let a3 = save(&mut archive, 1, &(61..=70).collect::<Vec<_>>());

        let ids: Vec<String> = archive.list(None, 0).into_iter().map(|e| e.id).collect();
        assert!(ids.contains(&a2.id), "{ids:?}");
        assert!(ids.contains(&a3.id), "{ids:?}");
        assert!(ids.contains(&b1.id), "owner 0 must be untouched: {ids:?}");
        assert!(!ids.contains(&a1.id), "the oldest owner-1 entry must go: {ids:?}");
        assert!(!a1.file.exists());
        assert!(a2.file.exists() && b1.file.exists());
        assert_eq!(archive.list(Some(0), 0).len(), 1);
    }

    #[test]
    fn per_key_quota_boundary_and_oversize_entry() {
        let tmp = TempDir::new("perkey-boundary");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a1 = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(2));
        let a2 = save(&mut archive, 1, &(21..=30).collect::<Vec<_>>());
        let size = a1.bytes;
        assert_eq!(a2.bytes, size);

        // Exactly at the quota: both entries fit (`>` not `>=`).
        archive.set_policy(0, size * 2, 0);
        assert_eq!(archive.stats().entries, 2);
        assert!(a1.file.exists() && a2.file.exists());

        // The new entry makes the owner exceed the quota by exactly one entry; evicting the oldest brings
        // the bucket back to exactly the quota, which is allowed.
        std::thread::sleep(Duration::from_millis(2));
        let a3 = save(&mut archive, 1, &(41..=50).collect::<Vec<_>>());
        assert!(!a1.file.exists(), "the oldest entry must be evicted");
        assert!(a2.file.exists() && a3.file.exists());

        // One byte under two entries: the owner cannot keep two, so both older entries go.
        archive.set_policy(0, size * 2 - 1, 0);
        std::thread::sleep(Duration::from_millis(2));
        let a4 = save(&mut archive, 1, &(51..=60).collect::<Vec<_>>());
        let owner_entries = archive.list(Some(1), 0);
        assert_eq!(owner_entries.len(), 1, "{owner_entries:?}");
        assert_eq!(owner_entries[0].id, a4.id);
        assert!(!a2.file.exists() && !a3.file.exists());

        // An entry that alone exceeds the quota is rejected and its file deleted.
        archive.set_policy(0, size - 1, 0);
        let tokens: Vec<u32> = (61..=70).collect();
        let (id, path) = match archive.prepare_save(9, &tokens, FP, "test").unwrap() {
            SaveSlot::New { id, path, .. } => (id, path),
            SaveSlot::Existing(_) => panic!("expected New"),
        };
        write_slot(&path, 9, FP, &tokens);
        let err = archive
            .commit_save(&id, &path, 9, &tokens, FP, "test")
            .unwrap_err();
        assert!(err.to_string().contains("per-owner quota"), "{err}");
        assert!(!path.exists(), "the rejected file must be deleted");
        assert!(archive.list(Some(9), 0).is_empty());
    }

    #[test]
    fn per_key_quota_protects_pinned_and_leased() {
        let tmp = TempDir::new("perkey-protected");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a1 = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(2));
        let a2 = save(&mut archive, 1, &(21..=30).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(2));
        let a3 = save(&mut archive, 1, &(41..=50).collect::<Vec<_>>());
        let size = a1.bytes;

        archive.set_pinned(&a1.id, true).unwrap();
        let lease = archive.lease(&a2.id).unwrap();
        // Three entries fill the quota; a fourth must evict only the unpinned, unleased one.
        archive.set_policy(0, size * 3, 0);
        std::thread::sleep(Duration::from_millis(2));
        let a4 = save(&mut archive, 1, &(61..=70).collect::<Vec<_>>());
        assert!(a1.file.exists() && a2.file.exists() && a4.file.exists());
        assert!(!a3.file.exists(), "only the unprotected entry may be evicted");

        // With every remaining entry protected, a new save fails clearly instead of breaking the quota.
        let a4_lease = archive.lease(&a4.id).unwrap();
        archive.set_policy(0, size * 2, 0);
        let tokens: Vec<u32> = (81..=90).collect();
        let (id, path) = match archive.prepare_save(1, &tokens, FP, "test").unwrap() {
            SaveSlot::New { id, path, .. } => (id, path),
            SaveSlot::Existing(_) => panic!("expected New"),
        };
        write_slot(&path, 1, FP, &tokens);
        let err = archive
            .commit_save(&id, &path, 1, &tokens, FP, "test")
            .unwrap_err();
        assert!(err.to_string().contains("pinned or leased"), "{err}");
        assert!(!path.exists());
        assert_eq!(archive.stats().entries, 3);
        drop((lease, a4_lease));
    }

    #[test]
    fn per_key_quota_still_enforces_the_global_budget() {
        let tmp = TempDir::new("perkey-global");
        let dir = tmp.path();
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 400;
        let mut archive = Archive::open(cfg).unwrap();
        archive.set_policy(0, 1 << 30, 0);
        let mut saved = Vec::new();
        for i in 0..6u32 {
            let tokens: Vec<u32> = (0..10).map(|j| i * 1000 + j + 1).collect();
            std::thread::sleep(Duration::from_millis(2));
            saved.push(save(&mut archive, 1, &tokens));
        }
        assert!(archive.stats().bytes <= 400, "{:?}", archive.stats());
        assert!(archive.stats().evictions > 0);
        assert!(archive.list(None, 0).iter().any(|e| e.id == saved[5].id));
        assert!(archive.list(None, 0).iter().all(|e| e.id != saved[0].id));
    }

    #[test]
    fn pin_persists_across_open() {
        let tmp = TempDir::new("pin-persist");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=25).collect::<Vec<_>>());
        assert_eq!(archive.pinned_bytes(), 0);
        archive.set_pinned(&a.id, true).unwrap();
        assert_eq!(archive.pinned_bytes(), a.bytes);
        // Idempotent: pinning twice must not double-count.
        archive.set_pinned(&a.id, true).unwrap();
        assert_eq!(archive.pinned_bytes(), a.bytes);
        drop(archive);

        let mut archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert!(entries.iter().find(|e| e.id == a.id).unwrap().pinned);
        assert!(!entries.iter().find(|e| e.id == b.id).unwrap().pinned);
        assert_eq!(archive.pinned_bytes(), a.bytes);

        archive.set_pinned(&a.id, false).unwrap();
        assert_eq!(archive.pinned_bytes(), 0);
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert!(!archive.list(None, 0).iter().any(|e| e.pinned));
        assert_eq!(archive.pinned_bytes(), 0);
    }

    #[test]
    fn pin_cap_is_enforced_and_unpin_always_works() {
        let tmp = TempDir::new("pin-cap");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=25).collect::<Vec<_>>());
        archive.set_policy(0, 0, a.bytes + 10);
        archive.set_pinned(&a.id, true).unwrap();
        assert_eq!(archive.pinned_bytes(), a.bytes);

        let err = archive.set_pinned(&b.id, true).unwrap_err();
        assert!(err.to_string().contains("pin cap"), "{err}");
        assert!(!archive.list(None, 0).iter().find(|e| e.id == b.id).unwrap().pinned);
        assert_eq!(archive.pinned_bytes(), a.bytes);

        // Unpinning is never blocked, even by a cap smaller than the current pinned total.
        archive.set_policy(0, 0, 1);
        archive.set_pinned(&a.id, false).unwrap();
        assert_eq!(archive.pinned_bytes(), 0);
        assert!(archive.set_pinned(&b.id, true).is_err());

        // Zero means unlimited.
        archive.set_policy(0, 0, 0);
        archive.set_pinned(&b.id, true).unwrap();
        assert_eq!(archive.pinned_bytes(), b.bytes);

        assert!(archive.set_pinned("no-such-entry", true).is_err());
    }

    #[test]
    fn pinned_survives_gc_and_ttl() {
        let tmp = TempDir::new("pin-gc");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        archive.set_pinned(&entry.id, true).unwrap();
        archive.set_policy(1_000, 0, 0);
        set_last_used(&mut archive, &entry.id, 0);

        let report = archive.gc().unwrap();
        assert_eq!((report.evicted, report.expired), (0, 0));
        assert!(entry.file.exists());
        assert_eq!(archive.stats().entries, 1);

        // A pin also protects the entry from budget pressure, even when it is over budget by itself.
        drop(archive);
        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + 1;
        let mut archive = Archive::open(cfg).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 0);
        assert_eq!(archive.stats().entries, 1);
        assert!(entry.file.exists());
    }

    /// Build a v2 entry without a GPU: 4-token segments with a deterministic payload and a `STRSTATE` state file.
    /// The payload is not a real `STRRSEG`; these tests only exercise the archive/format layer.
    fn v2_entry(archive: &mut Archive, owner: u64, tokens: &[u32], reason: &str) -> ArchiveEntry {
        v2_entry_fp(archive, FP, owner, tokens, reason)
    }

    fn v2_entry_fp(
        archive: &mut Archive,
        fingerprint: u64,
        owner: u64,
        tokens: &[u32],
        reason: &str,
    ) -> ArchiveEntry {
        let prefix = prefix_hash(tokens);
        let id = id_for(fingerprint, owner, tokens.len(), prefix);
        let mut parent: Option<String> = None;
        let mut refs = Vec::new();
        let mut new_bytes = 0u64;
        for (index, chunk) in tokens.chunks(4).enumerate() {
            let start = index * 4;
            let end = start + chunk.len();
            let expected_id = slot_segments::segment_id(fingerprint, parent.as_deref(), chunk);
            let existed = archive.segments.contains(&expected_id);
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            let segment = archive
                .segments
                .put(fingerprint, parent.as_deref(), chunk, &payload)
                .unwrap();
            if !existed {
                new_bytes = new_bytes.saturating_add(segment.bytes);
            }
            refs.push(SegmentRef { id: segment.id.clone(), start, end });
            parent = Some(segment.id);
        }
        let path = state_path(&archive.cfg.dir, &id).unwrap();
        let state_bytes = write_state_file_atomic(
            &path,
            &StateHeader { fingerprint, owner, rope_offset: 0, n_tokens: tokens.len(), conversation: None },
            &refs,
            tokens,
            b"test-recurrent-payload",
        )
        .unwrap();
        let now = now_ms();
        let entry = ArchiveEntry {
            id: id.clone(),
            file: path.clone(),
            state_file: Some(path),
            segments: refs,
            bytes: state_bytes.saturating_add(new_bytes),
            n_tokens: tokens.len(),
            owner,
            conversation: None,
            fingerprint,
            prefix_hash: prefix,
            created_ms: now,
            last_used_ms: now,
            parent: None,
            pinned: false,
            reason: reason.to_string(),
            format: 2,
        };
        archive.entries.insert(id, entry.clone());
        archive.compact().unwrap();
        entry
    }

    /// Build a v2 entry with the real phased writer and an optional conversation scope (no GPU). Uses 4-token
    /// segments and a synthetic recurrent payload, so it exercises exactly the path the checkpoints use.
    fn v2_entry_conv(
        archive: &mut Archive,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        reason: &str,
    ) -> ArchiveEntry {
        let mut save = archive
            .begin_segmented_conv(tokens, owner, conversation, FP, 0, reason)
            .unwrap();
        if save.is_reusable() {
            return archive.finish_segmented(&mut save).unwrap();
        }
        let mut parent = save.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
        }
        archive.put_state(&mut save, tokens, b"test-recurrent-payload").unwrap();
        archive.finish_segmented(&mut save).unwrap()
    }

    /// Build a v2 entry with an explicit rope offset through the phased writer (no GPU).
    fn v2_entry_conv_rope(
        archive: &mut Archive,
        owner: u64,
        conversation: Option<&str>,
        tokens: &[u32],
        rope_offset: i32,
        reason: &str,
    ) -> ArchiveEntry {
        let mut save = archive
            .begin_segmented_conv(tokens, owner, conversation, FP, rope_offset, reason)
            .unwrap();
        if save.is_reusable() {
            return archive.finish_segmented(&mut save).unwrap();
        }
        let mut parent = save.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
        }
        archive.put_state(&mut save, tokens, b"test-recurrent-payload").unwrap();
        archive.finish_segmented(&mut save).unwrap()
    }

    /// Exact L3 preservation lookup: a committed format-2 row matches only its complete saved token boundary with
    /// exact owner/conversation/fingerprint/zero rope and a valid state header/segment plan. It returns a live lease
    /// that blocks DELETE/GC until dropped, never increments request hit/miss counters, and a shorter prefix,
    /// changed token, foreign scope or unshifted/rope mismatch misses.
    #[test]
    fn exact_preservation_lookup_requires_committed_full_boundary_and_leases() {
        let tmp = TempDir::new("exact-preserve");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        let entry = v2_entry_conv(&mut archive, 7, Some("conv-a"), &tokens, "spill");
        let before = archive.stats();
        let (hit, lease) = archive
            .lookup_exact_leased_conv(7, Some("conv-a"), &tokens, FP)
            .unwrap()
            .expect("the committed exact full boundary must match");
        assert_eq!(hit.id, entry.id);
        assert_eq!(hit.n_tokens, tokens.len());
        assert_eq!(lease.id(), entry.id);
        assert!(lease.is_live());
        assert_eq!(archive.leases(&entry.id), 1);
        let after = archive.stats();
        assert_eq!((after.hits, after.misses), (before.hits, before.misses),
            "preservation lookups must not count as request prefix hits/misses");
        assert_eq!((after.entries, after.restores, after.failures), (before.entries, before.restores, before.failures));

        // Not a prefix lookup: a shorter boundary or one changed saved token must miss.
        assert!(archive.lookup_exact_leased_conv(7, Some("conv-a"), &tokens[..8], FP).unwrap().is_none());
        let mut changed = tokens.clone();
        changed[5] = 999;
        assert!(archive.lookup_exact_leased_conv(7, Some("conv-a"), &changed, FP).unwrap().is_none());
        // Foreign owner or fingerprint and foreign/missing conversation scope miss.
        assert!(archive.lookup_exact_leased_conv(8, Some("conv-a"), &tokens, FP).unwrap().is_none());
        assert!(archive.lookup_exact_leased_conv(7, Some("conv-a"), &tokens, FP ^ 1).unwrap().is_none());
        assert!(archive.lookup_exact_leased_conv(7, Some("conv-b"), &tokens, FP).unwrap().is_none());
        assert!(archive.lookup_exact_leased_conv(7, None, &tokens, FP).unwrap().is_none());
        let unscoped_tokens: Vec<u32> = (100..=111).collect();
        let unscoped = v2_entry_conv(&mut archive, 7, None, &unscoped_tokens, "spill");
        let (hit_u, lease_u) = archive
            .lookup_exact_leased_conv(7, None, &unscoped_tokens, FP)
            .unwrap()
            .unwrap();
        assert_eq!(hit_u.id, unscoped.id);
        assert!(archive.lookup_exact_leased_conv(7, Some("conv-a"), &unscoped_tokens, FP).unwrap().is_none());
        drop(lease_u);

        // A leased entry cannot be deleted or GC'd (even over budget); dropping the lease releases it.
        assert!(archive.delete(&entry.id).is_err(), "a leased entry must reject DELETE");
        archive.cfg.budget_bytes = RESERVE_BYTES;
        let _report = archive.gc().unwrap();
        assert!(archive.entries.contains_key(&entry.id), "GC must skip a leased entry");
        assert!(entry.state_file.as_ref().unwrap().exists());
        assert!(lease.is_live());
        assert_eq!(archive.leases(&entry.id), 1);
        drop(lease);
        assert_eq!(archive.leases(&entry.id), 0, "dropping the lease releases it");
        let report = archive.gc().unwrap();
        assert!(report.evicted >= 1, "the unleased entry is evictable again: {report:?}");
        assert!(!archive.entries.contains_key(&entry.id));
        assert!(!entry.state_file.as_ref().unwrap().exists());
    }

    /// Non-zero rope, structurally corrupt/truncated state files, missing segments and uncommitted spill
    /// reservations cannot authorize exact L3 preservation; once committed the same boundary matches.
    #[test]
    fn exact_preservation_lookup_rejects_rope_corrupt_incomplete_and_uncommitted() {
        let tmp = TempDir::new("exact-reject");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        let shifted = v2_entry_conv_rope(&mut archive, 7, Some("rope"), &tokens, 3, "spill");
        assert!(
            archive.lookup_exact_leased_conv(7, Some("rope"), &tokens, FP).unwrap().is_none(),
            "a non-zero rope offset cannot authorize unshifted preservation"
        );
        assert!(archive.entries.contains_key(&shifted.id));

        let bad_tokens: Vec<u32> = (200..=211).collect();
        let bad = v2_entry_conv(&mut archive, 7, Some("bad"), &bad_tokens, "spill");
        let state = bad.state_file.clone().unwrap();
        let raw = fs::read(&state).unwrap();
        fs::write(&state, &raw[..raw.len() / 2]).unwrap();
        assert!(archive.lookup_exact_leased_conv(7, Some("bad"), &bad_tokens, FP).unwrap().is_none(),
            "a truncated/incomplete state file must miss");

        let bad2_tokens: Vec<u32> = (300..=311).collect();
        let bad2 = v2_entry_conv(&mut archive, 7, Some("bad2"), &bad2_tokens, "spill");
        let state2 = bad2.state_file.clone().unwrap();
        let mut raw2 = fs::read(&state2).unwrap();
        raw2[0] ^= 0xff;
        fs::write(&state2, &raw2).unwrap();
        assert!(archive.lookup_exact_leased_conv(7, Some("bad2"), &bad2_tokens, FP).unwrap().is_none(),
            "a corrupt state header must miss");

        let miss_tokens: Vec<u32> = (400..=411).collect();
        let miss = v2_entry_conv(&mut archive, 7, Some("missing"), &miss_tokens, "spill");
        let seg_id = miss.segments[0].id.clone();
        let seg_path = archive.segments.segment(&seg_id).unwrap().file.clone();
        fs::remove_file(&seg_path).unwrap();
        assert!(archive.lookup_exact_leased_conv(7, Some("missing"), &miss_tokens, FP).unwrap().is_none(),
            "a missing segment file must fail the plan validation");

        let spill_tokens: Vec<u32> = (500..=515).collect();
        let res = archive.reserve_spill(&spill_tokens, 7, Some("pending"), FP, 0, 1024).unwrap();
        assert!(archive.lookup_exact_leased_conv(7, Some("pending"), &spill_tokens, FP).unwrap().is_none(),
            "an uncommitted spill reservation is never exposed");
        assert!(!archive.entries.contains_key(&res.id));
        assert!(archive.release_spill(&res.id));

        let committed = v2_entry_conv(&mut archive, 7, Some("pending"), &spill_tokens, "spill");
        let (hit, lease) = archive
            .lookup_exact_leased_conv(7, Some("pending"), &spill_tokens, FP)
            .unwrap()
            .expect("committed exact entry must match once durable");
        assert_eq!(hit.id, committed.id);
        drop(lease);
    }

    /// A v2 checkpoint stores its scope in the entry, its id and its state file, and only the same scope can
    /// restore it. Same owner and token history in another conversation gets a different id.
    #[test]
    fn segmented_save_persists_conversation_and_isolates_lookup() {
        let tmp = TempDir::new("seg-conv-lookup");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=16).collect();
        let a = v2_entry_conv(&mut archive, 7, Some("A"), &tokens, "checkpoint");
        let b = v2_entry_conv(&mut archive, 7, Some("B"), &tokens, "checkpoint");

        assert_eq!(a.conversation.as_deref(), Some("A"));
        assert_eq!(b.conversation.as_deref(), Some("B"));
        assert_eq!(a.id, id_for_conv(FP, 7, tokens.len(), prefix_hash(&tokens), Some("A")));
        assert_eq!(b.id, id_for_conv(FP, 7, tokens.len(), prefix_hash(&tokens), Some("B")));
        assert_ne!(a.id, b.id, "two conversations must not dedupe into one entry");
        assert_eq!(archive.stats().entries, 2);

        let hit = archive.lookup_leased_conv(7, Some("A"), &tokens, 16, FP, 100).unwrap();
        assert_eq!(hit.unwrap().0.id, a.id);
        let hit = archive.lookup_leased_conv(7, Some("B"), &tokens, 16, FP, 100).unwrap();
        assert_eq!(hit.unwrap().0.id, b.id);
        assert!(archive.lookup_leased_conv(7, Some("C"), &tokens, 16, FP, 100).unwrap().is_none());
        assert!(archive.lookup_leased_conv(7, None, &tokens, 16, FP, 100).unwrap().is_none());
    }

    /// Scoped v2 entries keep their ids and conversations through a normal reopen and a rebuild from the state
    /// files after `manifest.json` is lost.
    #[test]
    fn segmented_scope_survives_reopen_and_manifest_rebuild() {
        let tmp = TempDir::new("seg-conv-rebuild");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=16).collect();
        let a = v2_entry_conv(&mut archive, 7, Some("A"), &tokens, "checkpoint");
        let b = v2_entry_conv(&mut archive, 7, Some("B"), &tokens, "checkpoint");
        drop(archive);

        // A normal reopen reads the scope from the manifest row.
        let archive = Archive::open(config(dir)).unwrap();
        for entry in &archive.list(None, 0) {
            assert_eq!(entry.conversation.as_deref(), Some(if entry.id == a.id { "A" } else { "B" }));
        }
        drop(archive);

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        let rebuilt = archive.list(None, 0);
        assert_eq!(rebuilt.len(), 2, "both scoped checkpoints must survive manifest loss: {rebuilt:?}");
        for want in [&a, &b] {
            let got = rebuilt.iter().find(|e| e.id == want.id).unwrap();
            assert_eq!(got.conversation, want.conversation);
            assert_eq!(got.segments, want.segments);
        }
        assert_eq!(
            archive.lookup_leased_conv(7, Some("A"), &tokens, 16, FP, 100).unwrap().unwrap().0.id,
            a.id
        );
        assert!(archive.lookup_leased_conv(7, None, &tokens, 16, FP, 100).unwrap().is_none());
    }

    /// A v2 lineage parent stays inside its conversation; an identical token prefix in another conversation is
    /// never an ancestor. The min-delta heuristic is scoped the same way.
    #[test]
    fn segmented_lineage_stays_within_a_conversation() {
        let tmp = TempDir::new("seg-conv-lineage");
        let mut archive = Archive::open(config(tmp.path())).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let a_short = v2_entry_conv(&mut archive, 7, Some("A"), &tokens[..8], "checkpoint");
        let a_long = v2_entry_conv(&mut archive, 7, Some("A"), &tokens, "checkpoint");
        let b_long = v2_entry_conv(&mut archive, 7, Some("B"), &tokens, "checkpoint");

        assert_eq!(a_long.parent.as_deref(), Some(a_short.id.as_str()));
        assert!(b_long.parent.is_none(), "B must not inherit A's lineage");
        assert_eq!(archive.longest_prefix_conv(7, Some("A"), &tokens, FP).unwrap().id, a_long.id);
        assert_eq!(archive.longest_prefix_conv(7, Some("B"), &tokens, FP).unwrap().id, b_long.id);
        assert!(archive.longest_prefix_conv(7, Some("C"), &tokens, FP).is_none());
    }

    /// Segment ids are content-addressed and conversation-independent: two scoped entries with identical tokens
    /// share every segment, and deleting one keeps the other's segments alive.
    #[test]
    fn segmented_segments_are_shared_across_conversations() {
        let tmp = TempDir::new("seg-conv-share");
        let mut archive = Archive::open(config(tmp.path())).unwrap();
        let tokens: Vec<u32> = (1..=16).collect();
        let a = v2_entry_conv(&mut archive, 7, Some("A"), &tokens, "checkpoint");
        let b = v2_entry_conv(&mut archive, 7, Some("B"), &tokens, "checkpoint");

        assert_eq!(a.segments, b.segments, "scoped entries with the same tokens share segments");
        let files: Vec<PathBuf> = a
            .segments
            .iter()
            .map(|s| archive.segments().segment(&s.id).unwrap().file.clone())
            .collect();
        for segment in &a.segments {
            assert_eq!(archive.segments().segment(&segment.id).unwrap().refs, 2);
        }
        archive.delete(&a.id).unwrap();
        assert_eq!(archive.stats().entries, 1);
        for file in &files {
            assert!(file.exists(), "a segment shared with B must survive A's deletion");
        }
        assert_eq!(
            archive.lookup_leased_conv(7, Some("B"), &tokens, 16, FP, 100).unwrap().unwrap().0.id,
            b.id
        );
    }

    /// A legacy version-2 state file (no conversation field) rebuilds unscoped with the unscoped id: no legacy
    /// entry is given a guessed scope, and unscoped requests keep matching it.
    #[test]
    fn legacy_v2_state_rebuilds_unscoped() {
        let tmp = TempDir::new("v2-legacy-rebuild");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=16).collect();
        let entry = v2_entry(&mut archive, 7, &tokens, "legacy");
        assert!(entry.conversation.is_none());
        let raw = fs::read(entry.state_file.as_ref().unwrap()).unwrap();
        assert_eq!(&raw[8..12], &2u32.to_le_bytes(), "unscoped saves must keep the legacy v2 layout");
        drop(archive);

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        let rebuilt = archive.list(None, 0);
        assert_eq!(rebuilt.len(), 1);
        assert_eq!(rebuilt[0].id, id_for(FP, 7, tokens.len(), prefix_hash(&tokens)));
        assert_eq!(rebuilt[0].id, entry.id);
        assert!(rebuilt[0].conversation.is_none());
        assert_eq!(archive.lookup(7, &tokens, 16, FP, 100).unwrap().unwrap().id, entry.id);
        assert!(archive.lookup_leased_conv(7, Some("A"), &tokens, 16, FP, 100).unwrap().is_none());
    }

    /// Version 3 round-trips `Some("A")` and `Some("")` as distinct from `None`; unscoped saves still write the
    /// legacy version-2 layout, and a corrupt conversation field is refused.
    #[test]
    fn state_file_v3_round_trip_and_v2_backcompat() {
        let tmp = TempDir::new("state-v3");
        let dir = tmp.path();
        let tokens: Vec<u32> = (1..=13).collect();
        let refs = state_refs(&tokens);
        for (index, conversation) in [Some("A"), Some(""), None].into_iter().enumerate() {
            let path = dir.join(format!("v3-{index}.state"));
            let header = StateHeader {
                fingerprint: FP,
                owner: 7,
                rope_offset: -3,
                n_tokens: tokens.len(),
                conversation: conversation.map(str::to_string),
            };
            let bytes = write_state_file_atomic(&path, &header, &refs, &tokens, b"payload").unwrap();
            assert_eq!(bytes, fs::metadata(&path).unwrap().len());
            let (got, got_refs, got_tokens, payload) = read_state_file(&path).unwrap();
            assert_eq!(got, header);
            assert_eq!(got_refs, refs);
            assert_eq!(got_tokens, tokens);
            assert_eq!(payload, b"payload");
            assert_eq!(got.conversation, conversation.map(str::to_string));
            let raw = fs::read(&path).unwrap();
            let want_version: u32 = if conversation.is_some() { 3 } else { 2 };
            assert_eq!(&raw[8..12], &want_version.to_le_bytes());
        }

        // The conversation tag sits right after n_tokens (magic + version + fingerprint + owner + rope + count).
        let path = dir.join("v3-0.state");
        let good = fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad[36] = 7;
        fs::write(&path, &bad).unwrap();
        let err = read_state_file(&path).unwrap_err();
        assert!(format!("{err:#}").contains("conversation tag"), "{err:#}");
        let mut bad = good.clone();
        bad[37..41].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        let err = read_state_file(&path).unwrap_err();
        assert!(format!("{err:#}").contains("conversation"), "{err:#}");
        fs::write(&path, &good).unwrap();
    }

    /// A synthetic valid 4-token segment chain for state-file tests (no segment files needed).
    fn state_refs(tokens: &[u32]) -> Vec<SegmentRef> {
        let mut refs = Vec::new();
        let mut parent: Option<String> = None;
        for (index, chunk) in tokens.chunks(4).enumerate() {
            let start = index * 4;
            let id = slot_segments::segment_id(FP, parent.as_deref(), chunk);
            refs.push(SegmentRef { id: id.clone(), start, end: start + chunk.len() });
            parent = Some(id);
        }
        refs
    }

    #[test]
    fn state_file_round_trip_and_header_validation() {
        let tmp = TempDir::new("state");
        let dir = tmp.path();
        let path = dir.join("ab").join("entry.state");
        let tokens: Vec<u32> = (1..=17).collect();
        let payload = b"opaque recurrent payload".to_vec();
        let header = StateHeader { fingerprint: FP, owner: 0x1234, rope_offset: -7, n_tokens: tokens.len(), conversation: None };
        let refs = state_refs(&tokens);
        let bytes = write_state_file_atomic(&path, &header, &refs, &tokens, &payload).unwrap();
        assert_eq!(bytes, fs::metadata(&path).unwrap().len());
        assert_eq!(read_state_tokens(&path).unwrap(), tokens);
        let (got, got_refs, got_tokens, got_payload) = read_state_file(&path).unwrap();
        assert_eq!(got, header);
        assert_eq!(got_refs, refs);
        assert_eq!(got_tokens, tokens);
        assert_eq!(got_payload, payload);

        // A wrong token count in the header is refused before anything is written.
        let bad = StateHeader { n_tokens: tokens.len() + 1, ..header };
        assert!(write_state_file_atomic(&dir.join("bad.state"), &bad, &refs, &tokens, &payload).is_err());
        assert!(!dir.join("bad.state").exists());

        let raw = fs::read(&path).unwrap();
        assert_eq!(&raw[..8], &STATE_MAGIC);
    }

    #[test]
    fn state_file_rejects_corrupt_headers_and_lengths() {
        let tmp = TempDir::new("state-corrupt");
        let dir = tmp.path();
        let path = dir.join("entry.state");
        let tokens: Vec<u32> = (1..=9).collect();
        let header = StateHeader { fingerprint: FP, owner: 1, rope_offset: 0, n_tokens: tokens.len(), conversation: None };
        write_state_file_atomic(&path, &header, &state_refs(&tokens), &tokens, b"payload").unwrap();
        let good = fs::read(&path).unwrap();

        let mut bad = good.clone();
        bad[0] ^= 0xff;
        fs::write(&path, &bad).unwrap();
        let err = read_state_tokens(&path).unwrap_err();
        assert!(format!("{err:#}").contains("magic"), "{err:#}");

        let mut bad = good.clone();
        bad[8..12].copy_from_slice(&(STATE_VERSION + 1).to_le_bytes());
        fs::write(&path, &bad).unwrap();
        let err = read_state_tokens(&path).unwrap_err();
        assert!(format!("{err:#}").contains("version"), "{err:#}");

        // n_tokens = 0 and a token count that disagrees with the file length.
        let mut bad = good.clone();
        bad[32..36].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(read_state_tokens(&path).is_err());

        let mut bad = good.clone();
        bad[32..36].copy_from_slice(&(tokens.len() as u32 + 1).to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(read_state_tokens(&path).is_err());

        let mut bad = good.clone();
        bad.push(0);
        fs::write(&path, &bad).unwrap();
        let err = read_state_file(&path).unwrap_err();
        assert!(format!("{err:#}").contains("bytes"), "{err:#}");

        fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(read_state_file(&path).is_err());
    }

    #[test]
    fn v2_manifest_round_trip_and_v1_backcompat() {
        let tmp = TempDir::new("v2-manifest");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let v1 = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        // A persisted v1 row has neither v2 field.
        let json = manifest_json(dir);
        assert!(json["entries"].as_array().unwrap().iter().all(|row| row.get("segments").is_none()));
        assert!(json["entries"].as_array().unwrap().iter().all(|row| row.get("state_file").is_none()));

        let tokens: Vec<u32> = (1..=13).collect();
        let v2 = v2_entry(&mut archive, 2, &tokens, "segmented");
        assert_eq!(v2.format, 2);
        assert_eq!(v2.segments.len(), 4);
        assert_eq!(v2.segments.iter().map(|s| s.end - s.start).sum::<usize>(), tokens.len());
        let json = manifest_json(dir);
        let row = json["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == v2.id)
            .unwrap();
        assert_eq!(row["format"], 2);
        assert_eq!(row["segments"].as_array().unwrap().len(), 4);
        assert!(row["state_file"].as_str().unwrap().ends_with(".state"));
        drop(archive);

        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 2);
        let loaded = entries.iter().find(|e| e.id == v2.id).unwrap();
        assert_eq!(loaded.segments, v2.segments);
        assert_eq!(loaded.state_file, v2.state_file);
        assert_eq!(loaded.bytes, v2.bytes);
        assert!(entries.iter().any(|e| e.id == v1.id && e.format == 1));
    }

    #[test]
    fn entry_token_reader_handles_v1_and_v2() {
        let tmp = TempDir::new("tokens");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let v1_tokens: Vec<u32> = (10..=18).collect();
        let v1 = save(&mut archive, 1, &v1_tokens);
        assert_eq!(read_entry_tokens(&v1).unwrap(), v1_tokens);
        let v2_tokens: Vec<u32> = (30..=39).collect();
        let v2 = v2_entry(&mut archive, 1, &v2_tokens, "segmented");
        assert_eq!(read_entry_tokens(&v2).unwrap(), v2_tokens);

        let missing = ArchiveEntry { state_file: None, ..v2.clone() };
        assert!(read_entry_tokens(&missing).is_err(), "a v2 entry without a state file must not silently read file");
    }

    #[test]
    fn lookup_and_longest_prefix_see_v2_entries() {
        let tmp = TempDir::new("v2-lookup");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let short = v2_entry(&mut archive, 3, &tokens[..8], "segmented");
        let long = v2_entry(&mut archive, 3, &tokens[..16], "segmented");

        let hit = archive.lookup(3, &tokens, 20, FP, 100).unwrap().unwrap();
        assert_eq!(hit.id, long.id);
        assert_eq!(hit.format, 2);
        // Exact token proof comes from the state file: a change inside the saved prefix rejects the entry.
        let mut changed = tokens.clone();
        changed[3] = 999;
        assert!(archive.lookup(3, &changed, 20, FP, 100).unwrap().is_none());
        let mut after = tokens.clone();
        after[10] = 999;
        assert_eq!(archive.lookup(3, &after, 20, FP, 100).unwrap().unwrap().id, short.id);
        assert_eq!(archive.longest_prefix(3, &tokens, FP).unwrap().id, long.id);
    }

    #[test]
    fn delete_v2_releases_only_its_own_segment_refs() {
        let tmp = TempDir::new("v2-delete");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let first = v2_entry(&mut archive, 1, &tokens[..12], "segmented");
        let second = v2_entry(&mut archive, 1, &tokens[..20], "segmented");

        // The first three 4-token segments are shared by both entries.
        let shared: Vec<String> = first.segments.iter().map(|s| s.id.clone()).collect();
        for id in &shared {
            let refs = archive.segments.segment(id).unwrap().refs;
            assert_eq!(refs, 2, "segment {id} must be referenced by both entries");
        }
        let files: Vec<PathBuf> = shared
            .iter()
            .map(|id| archive.segments.segment(id).unwrap().file.clone())
            .collect();
        let freed = archive.delete(&first.id).unwrap();
        assert_eq!(freed, first.bytes);
        assert!(!first.state_file.as_ref().unwrap().exists());
        assert_eq!(archive.stats().entries, 1);
        for (id, file) in shared.iter().zip(&files) {
            assert_eq!(archive.segments.segment(id).unwrap().refs, 1, "{id}");
            assert!(file.exists(), "a shared segment must survive its first entry");
        }
        let tail: Vec<String> = second.segments[3..].iter().map(|s| s.id.clone()).collect();
        assert_eq!(tail.len(), 2);
        assert!(tail.iter().all(|id| archive.segments.contains(id)));

        archive.delete(&second.id).unwrap();
        assert!(archive.segments.list().is_empty(), "all refs released");
        assert!(files.iter().all(|file| !file.exists()));
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert!(archive.segments().list().is_empty());
        assert_eq!(archive.stats().entries, 0);
    }

    #[test]
    fn open_reconciles_segment_refs_after_a_manifest_rebuild() {
        let tmp = TempDir::new("v2-reconcile");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let first = v2_entry(&mut archive, 1, &tokens[..12], "segmented");
        let second = v2_entry(&mut archive, 1, &tokens[..20], "segmented");
        let shared = second.segments[0].id.clone();
        let shared_file = archive.segments.segment(&shared).unwrap().file.clone();
        assert_eq!(archive.segments.segment(&shared).unwrap().refs, 2);
        drop(archive);

        // A rebuild can only adopt each file with refs = 1; opening the archive must restore the true counts
        // from the entries, or deleting one entry would remove a shared file still used by the other.
        fs::write(dir.join(slot_segments::MANIFEST), b"{ not json").unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 2);
        assert_eq!(archive.segments.segment(&shared).unwrap().refs, 2);
        archive.delete(&first.id).unwrap();
        assert_eq!(archive.segments.segment(&shared).unwrap().refs, 1);
        assert!(shared_file.exists());
        archive.delete(&second.id).unwrap();
        assert!(archive.segments().list().is_empty());
        assert!(!shared_file.exists());
    }

    #[test]
    fn gc_and_open_drop_invalid_v2_entries() {
        let tmp = TempDir::new("v2-invalid");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 1, &(1..=12).collect::<Vec<_>>(), "segmented");
        let segment_id = entry.segments[1].id.clone();
        let segment_file = archive.segments.segment(&segment_id).unwrap().file.clone();
        drop(archive);

        // A corrupt segment is dropped by the store at open; the entry then loses a referenced segment.
        let mut raw = fs::read(&segment_file).unwrap();
        raw[0] ^= 0xff;
        fs::write(&segment_file, &raw).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0, "an entry with a bad segment must be dropped");
        assert!(!segment_file.exists(), "the corrupt segment file is removed");
        assert!(archive.segments().list().is_empty(), "the dropped entry released its refs");

        // A missing state file is dropped at open and releases the segments it referenced.
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 2, &(100..=112).collect::<Vec<_>>(), "segmented");
        assert_eq!(archive.segments.list().len(), 4);
        fs::remove_file(entry.state_file.as_ref().unwrap()).unwrap();
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0);
        assert!(archive.segments().list().is_empty());

        // GC also evicts a v2 entry whose segment file disappeared while the process was running.
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 3, &(200..=212).collect::<Vec<_>>(), "segmented");
        let gone = archive.segments.segment(&entry.segments[0].id).unwrap().file.clone();
        fs::remove_file(&gone).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 1);
        assert_eq!(archive.stats().entries, 0);
        assert!(!entry.state_file.as_ref().unwrap().exists());
    }

    #[test]
    fn v2_open_rejects_mismatched_state_header_and_segment_cover() {
        let tmp = TempDir::new("v2-header");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 4, &(1..=9).collect::<Vec<_>>(), "segmented");

        // Manifest n_tokens disagrees with the state file.
        let mut json = manifest_json(dir);
        let row = json["entries"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|row| row["id"] == entry.id)
            .unwrap();
        row["n_tokens"] = serde_json::json!(entry.n_tokens + 1);
        write_manifest_json(dir, &json);
        drop(archive);
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0);

        // A non-contiguous segment cover is invalid even when every segment exists.
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 5, &(20..=29).collect::<Vec<_>>(), "segmented");
        assert!(!segments_cover(&[], entry.n_tokens));
        assert!(!segments_cover(&entry.segments[..1], entry.n_tokens));
        let mut broken = entry.segments.clone();
        broken[1].start += 1;
        assert!(!segments_cover(&broken, entry.n_tokens));
        assert!(segments_cover(&entry.segments, entry.n_tokens));
    }

    /// Write a legacy v1 `STRSTATE` file (no segment refs) for compatibility tests.
    fn write_state_v1(path: &Path, header: &StateHeader, tokens: &[u32], payload: &[u8]) -> u64 {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&STATE_MAGIC).unwrap();
        crate::slot_file::write_u32(&mut file, 1).unwrap();
        crate::slot_file::write_u64(&mut file, header.fingerprint).unwrap();
        crate::slot_file::write_u64(&mut file, header.owner).unwrap();
        file.write_all(&header.rope_offset.to_le_bytes()).unwrap();
        crate::slot_file::write_u32(&mut file, tokens.len() as u32).unwrap();
        for &token in tokens {
            crate::slot_file::write_u32(&mut file, token).unwrap();
        }
        crate::slot_file::write_u64(&mut file, payload.len() as u64).unwrap();
        file.write_all(payload).unwrap();
        file.sync_all().unwrap();
        fs::metadata(path).unwrap().len()
    }

    /// Build a v1 entry on disk without adding it to the manifest (for journal `add` tests).
    fn orphan_v1_entry(dir: &Path, owner: u64, tokens: &[u32], reason: &str) -> ArchiveEntry {
        let id = entry_id(FP, owner, tokens);
        let path = dir.join(&id[..2]).join(format!("{id}.slot"));
        let bytes = write_slot(&path, owner, FP, tokens);
        let now = now_ms();
        ArchiveEntry {
            id,
            file: path,
            state_file: None,
            segments: Vec::new(),
            bytes,
            n_tokens: tokens.len(),
            owner,
            conversation: None,
            fingerprint: FP,
            prefix_hash: prefix_hash(tokens),
            created_ms: now,
            last_used_ms: now,
            parent: None,
            pinned: false,
            reason: reason.to_string(),
            format: 1,
        }
    }

    #[test]
    fn journal_replays_add_touch_pin_and_delete() {
        let tmp = TempDir::new("journal-replay");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=26).collect::<Vec<_>>());
        let c = save(&mut archive, 1, &(40..=46).collect::<Vec<_>>());
        assert_eq!(archive.stats().entries, 3);

        let added = orphan_v1_entry(dir, 9, &(80..=86).collect::<Vec<_>>(), "journal-add");
        archive
            .append_journal(&JournalOp::Add {
                v: JOURNAL_VERSION,
                entry: archive.manifest_row(&added),
            })
            .unwrap();
        archive
            .append_journal(&JournalOp::Touch {
                v: JOURNAL_VERSION,
                touches: vec![TouchRow { id: a.id.clone(), last_used_ms: a.last_used_ms + 10_000 }],
            })
            .unwrap();
        archive
            .append_journal(&JournalOp::Pin { v: JOURNAL_VERSION, id: b.id.clone(), pinned: true })
            .unwrap();
        archive
            .append_journal(&JournalOp::Delete { v: JOURNAL_VERSION, id: c.id.clone() })
            .unwrap();
        assert!(dir.join(JOURNAL).exists());
        // The compacted snapshot is unchanged until a compaction; the journal is the delta.
        assert_eq!(manifest_json(dir)["entries"].as_array().unwrap().len(), 3);
        drop(archive);

        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 3, "{entries:?}");
        assert!(entries.iter().any(|e| e.id == added.id));
        assert!(!entries.iter().any(|e| e.id == c.id));
        assert!(entries.iter().find(|e| e.id == b.id).unwrap().pinned);
        assert!(
            entries.iter().find(|e| e.id == a.id).unwrap().last_used_ms >= a.last_used_ms + 10_000
        );
    }

    #[test]
    fn truncated_journal_tail_is_ignored_and_compacted() {
        let tmp = TempDir::new("journal-truncated");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=26).collect::<Vec<_>>());
        let touched = a.last_used_ms + 20_000;
        archive
            .append_journal(&JournalOp::Touch {
                v: JOURNAL_VERSION,
                touches: vec![TouchRow { id: a.id.clone(), last_used_ms: touched }],
            })
            .unwrap();
        drop(archive);

        // A crash in the middle of the last record leaves no trailing newline. It must not be applied.
        let mut file = fs::OpenOptions::new().append(true).open(dir.join(JOURNAL)).unwrap();
        file.write_all(br#"{"op":"touch","v":1,"touches":[{"id":"#).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|e| e.id == b.id));
        assert!(entries.iter().find(|e| e.id == a.id).unwrap().last_used_ms >= touched);
        // A repaired journal is folded into the snapshot and truncated.
        assert_eq!(fs::metadata(dir.join(JOURNAL)).unwrap().len(), 0);
        assert_eq!(manifest_json(dir)["entries"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn batched_touches_do_not_rewrite_the_snapshot_until_flush() {
        let tmp = TempDir::new("touch-batch");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=26).collect::<Vec<_>>());
        let c = save(&mut archive, 1, &(40..=46).collect::<Vec<_>>());
        let before = fs::read(dir.join(MANIFEST)).unwrap();

        std::thread::sleep(Duration::from_millis(3));
        archive.touch(&a.id);
        std::thread::sleep(Duration::from_millis(3));
        archive.touch(&b.id);
        std::thread::sleep(Duration::from_millis(3));
        archive.touch(&c.id);
        // Touches are in memory only: no snapshot rewrite and no journal record yet.
        assert_eq!(fs::read(dir.join(MANIFEST)).unwrap(), before);
        assert_eq!(
            fs::metadata(dir.join(JOURNAL)).map(|m| m.len()).unwrap_or(0),
            0,
            "touch must be cheap until a flush is due"
        );
        assert_eq!(archive.list(None, 0)[0].id, c.id);

        archive.flush().unwrap();
        assert_eq!(fs::read(dir.join(MANIFEST)).unwrap(), before, "flush only appends the journal");
        assert!(fs::metadata(dir.join(JOURNAL)).unwrap().len() > 0);
        let touched_at = archive.list(None, 0)[0].last_used_ms;
        drop(archive);

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.list(None, 0)[0].id, c.id);
        assert!(archive.list(None, 0)[0].last_used_ms >= touched_at);
    }

    #[test]
    fn v2_rebuilds_from_state_refs_and_segment_files() {
        let tmp = TempDir::new("v2-rebuild-state");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let entry = v2_entry(&mut archive, 3, &tokens, "segmented");
        let expected_bytes = entry.bytes;
        drop(archive);

        // Both manifests are lost; the state file carries the refs and the `.seg` files are the data.
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        fs::remove_file(dir.join(slot_segments::MANIFEST)).unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 1, "{entries:?}");
        let rebuilt = &entries[0];
        assert_eq!(rebuilt.id, entry.id);
        assert_eq!(rebuilt.format, 2);
        assert_eq!(rebuilt.segments, entry.segments);
        assert_eq!(rebuilt.n_tokens, tokens.len());
        assert_eq!(rebuilt.bytes, expected_bytes);
        assert_eq!(read_entry_tokens(rebuilt).unwrap(), tokens);
        for segment in &rebuilt.segments {
            assert_eq!(archive.segments().segment(&segment.id).unwrap().refs, 1);
        }
        // The rebuilt index is compacted, and it is usable for lookups.
        assert_eq!(manifest_json(dir)["entries"].as_array().unwrap().len(), 1);
        assert_eq!(
            archive.lookup(3, &tokens, 20, FP, 100).unwrap().unwrap().id,
            entry.id
        );
    }

    #[test]
    fn v2_rebuild_reconciles_shared_segment_refs() {
        let tmp = TempDir::new("v2-rebuild-shared");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=20).collect();
        let first = v2_entry(&mut archive, 1, &tokens[..12], "segmented");
        let _second = v2_entry(&mut archive, 1, &tokens[..20], "segmented");
        let shared = first.segments[0].id.clone();
        drop(archive);

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        fs::remove_file(dir.join(slot_segments::MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 2);
        assert_eq!(archive.segments().segment(&shared).unwrap().refs, 2);
        assert!(archive.segments().segment(&shared).unwrap().file.exists());
    }

    #[test]
    fn v2_rebuild_drops_an_entry_with_a_missing_segment_and_orphans_are_cleaned() {
        let tmp = TempDir::new("v2-rebuild-invalid");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 4, &(1..=12).collect::<Vec<_>>(), "segmented");
        let missing = archive.segments.segment(&entry.segments[1].id).unwrap().file.clone();
        drop(archive);
        fs::remove_file(&missing).unwrap();
        fs::remove_file(dir.join(MANIFEST)).unwrap();

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0, "an entry cannot be rebuilt without its segments");
        assert!(
            archive.segments().list().is_empty(),
            "unreferenced segments are removed at startup: {:?}",
            archive.segments().list()
        );
        assert!(manifest_json(dir)["entries"].as_array().unwrap().is_empty());
    }

    #[test]
    fn segments_without_a_state_file_are_orphans_not_entries() {
        let tmp = TempDir::new("segments-orphan");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=6).collect();
        archive
            .segments
            .put(FP, None, &tokens, b"orphan-payload")
            .unwrap();
        drop(archive);
        fs::remove_file(dir.join(MANIFEST)).unwrap();

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0);
        assert!(archive.segments().list().is_empty());
    }

    #[test]
    fn v1_state_file_is_readable_but_not_rebuilt_without_refs() {
        let tmp = TempDir::new("v1-state");
        let dir = tmp.path();
        let tokens: Vec<u32> = (1..=9).collect();
        let header = StateHeader { fingerprint: FP, owner: 7, rope_offset: 0, n_tokens: tokens.len(), conversation: None };
        let id = id_for(FP, 7, tokens.len(), prefix_hash(&tokens));
        let path = state_path(dir, &id).unwrap();
        write_state_v1(&path, &header, &tokens, b"legacy-payload");
        let (got, refs, got_tokens) = read_state_manifest(&path).unwrap();
        assert_eq!(got, header);
        assert!(refs.is_empty());
        assert_eq!(got_tokens, tokens);
        let (_, _, full_tokens, payload) = read_state_file(&path).unwrap();
        assert_eq!(full_tokens, tokens);
        assert_eq!(payload, b"legacy-payload");

        // With no manifest, a v1 state file has no refs to reconstruct from and is skipped, not invented.
        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0);
        assert!(path.exists(), "the legacy state file is left for the operator");
    }

    #[test]
    fn segmented_restore_plan_resolves_tokens_ranges_and_paths() {
        let tmp = TempDir::new("segment-plan");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=14).collect();
        let entry = v2_entry(&mut archive, 9, &tokens, "segmented");

        let plan = archive.segmented_restore_plan(&entry).unwrap();
        assert_eq!(plan.entry_id, entry.id);
        assert_eq!(plan.owner, 9);
        assert_eq!(plan.fingerprint, FP);
        assert_eq!(plan.tokens, tokens);
        assert_eq!(plan.rope_offset, 0);
        assert_eq!(Some(&plan.state_path), entry.state_file.as_ref());
        assert_eq!(plan.segments.len(), entry.segments.len());
        let mut next = 0usize;
        for (planned, reference) in plan.segments.iter().zip(&entry.segments) {
            assert_eq!(planned.id, reference.id);
            assert_eq!(planned.start, next);
            assert_eq!(planned.end, reference.end);
            assert_eq!(planned.path, archive.segments().segment(&reference.id).unwrap().file);
            assert!(planned.path.is_file());
            next = planned.end;
        }
        assert_eq!(next, tokens.len());

        // Flipping a payload byte changes neither the header nor the token list. The plan must still succeed: it does
        // not read the recurrent payload under the archive lock.
        let mut state = fs::read(&plan.state_path).unwrap();
        let last = state.len() - 1;
        state[last] ^= 0xff;
        fs::write(&plan.state_path, &state).unwrap();
        assert!(
            archive.segmented_restore_plan(&entry).is_ok(),
            "the plan must not read the state payload"
        );
    }

    #[test]
    fn segmented_restore_plan_rejects_bad_format_owner_ranges_and_missing_files() {
        let tmp = TempDir::new("segment-plan-bad");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        let entry = v2_entry(&mut archive, 3, &tokens, "segmented");

        let mut v1 = entry.clone();
        v1.format = 1;
        assert!(archive.segmented_restore_plan(&v1).is_err(), "a v1 entry is not segmented");

        let mut wrong_owner = entry.clone();
        wrong_owner.owner += 1;
        assert!(archive.segmented_restore_plan(&wrong_owner).is_err(), "owner must match the state header");

        let mut wrong_fingerprint = entry.clone();
        wrong_fingerprint.fingerprint ^= 1;
        assert!(archive.segmented_restore_plan(&wrong_fingerprint).is_err(), "fingerprint must match");

        let mut wrong_count = entry.clone();
        wrong_count.n_tokens += 1;
        assert!(archive.segmented_restore_plan(&wrong_count).is_err(), "token count must match");

        let mut broken_ranges = entry.clone();
        broken_ranges.segments[0].end -= 1;
        assert!(archive.segmented_restore_plan(&broken_ranges).is_err(), "ranges must be contiguous");

        let mut wrong_chain = entry.clone();
        wrong_chain.segments[0].id = "0000000000000000".to_string();
        assert!(archive.segmented_restore_plan(&wrong_chain).is_err(), "segment ids are content-addressed");

        let segment_file = archive.segments().segment(&entry.segments[0].id).unwrap().file.clone();
        fs::remove_file(&segment_file).unwrap();
        assert!(archive.segmented_restore_plan(&entry).is_err(), "a missing segment file is rejected");
    }

    #[test]
    fn channel_segment_source_streams_ordered_bounded_payloads() {
        use crate::gpu_model::SegmentSource;
        let tmp = TempDir::new("segment-channel");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (100..=131).collect();
        let entry = v2_entry(&mut archive, 5, &tokens, "segmented");
        let state_path = entry.state_file.clone().unwrap();
        let archive = Arc::new(Mutex::new(archive));
        let (plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry.clone(), None).unwrap();
        assert_eq!(plan.tokens, tokens, "the caller gets the same validated plan the reader uses");
        assert_eq!(plan.owner, 5);
        assert_eq!(plan.segments.len(), entry.segments.len());

        let mut next = 0usize;
        let mut ranges = Vec::new();
        while let Some((start, end, payload)) = source.next().unwrap() {
            assert_eq!(start, next, "segments are delivered in order");
            assert!(end > start && end <= tokens.len());
            let expected: Vec<u8> = tokens[start..end].iter().flat_map(|t| t.to_le_bytes()).collect();
            assert_eq!(payload, expected, "payload [{start}, {end})");
            ranges.push((start, end));
            next = end;
        }
        assert_eq!(next, tokens.len());
        assert_eq!(ranges.len(), entry.segments.len());
        assert_eq!(source.state().unwrap(), b"test-recurrent-payload");
        assert!(source.state().is_err(), "the state can only be requested once");
        handle.join().unwrap();
        assert!(state_path.exists());
    }

    #[test]
    fn channel_segment_source_reports_a_truncated_segment() {
        use crate::gpu_model::SegmentSource;
        let tmp = TempDir::new("segment-truncated");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        let entry = v2_entry(&mut archive, 1, &tokens, "segmented");
        let file = archive.segments().segment(&entry.segments[0].id).unwrap().file.clone();
        let data = fs::read(&file).unwrap();
        fs::write(&file, &data[..data.len() - 1]).unwrap();

        let archive = Arc::new(Mutex::new(archive));
        let (_plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry, None).unwrap();
        let err = source.next().unwrap_err();
        assert!(format!("{err:#}").contains("segment file"), "{err:#}");
        assert!(handle.join().is_err(), "join must expose the reader error");
    }

    #[test]
    fn channel_segment_source_reports_a_truncated_state() {
        use crate::gpu_model::SegmentSource;
        let tmp = TempDir::new("segment-state-truncated");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        // More segments than the bounded channel holds, so the reader is still sending segments when the state file
        // is truncated; it cannot reach the state read until the receiver drains them.
        let tokens: Vec<u32> = (1..=64).collect();
        let entry = v2_entry(&mut archive, 1, &tokens, "segmented");
        let state = entry.state_file.clone().unwrap();
        let archive = Arc::new(Mutex::new(archive));
        let (_plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry, None).unwrap();

        let data = fs::read(&state).unwrap();
        fs::write(&state, &data[..data.len() - 1]).unwrap();
        while source.next().unwrap().is_some() {}
        let err = source.state().unwrap_err();
        assert!(format!("{err:#}").contains("state file"), "{err:#}");
        assert!(handle.join().is_err(), "join must expose the reader error");
    }

    #[test]
    fn channel_segment_source_dropped_receiver_aborts_cleanly() {
        use crate::gpu_model::SegmentSource;
        let tmp = TempDir::new("segment-dropped");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        // 64 tokens at four per segment: more messages than the bounded channel holds, so the reader is blocked in a
        // send when the receiver disappears.
        let tokens: Vec<u32> = (1..=64).collect();
        let entry = v2_entry(&mut archive, 1, &tokens, "segmented");
        let archive = Arc::new(Mutex::new(archive));
        let (_plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry, None).unwrap();
        assert!(source.next().unwrap().is_some());
        drop(source);
        handle.join().expect("a dropped receiver aborts the reader cleanly");
    }

    // --- Issue #49: recovery metadata sidecar ------------------------------------------------------------

    fn meta_json(dir: &Path, id: &str) -> Option<serde_json::Value> {
        let path = recovery_meta_path(dir, id).unwrap();
        fs::read(&path).ok().and_then(|data| serde_json::from_slice(&data).ok())
    }

    fn remove_all_sidecars(dir: &Path) {
        let Ok(root) = fs::read_dir(dir) else { return };
        for shard in root.flatten() {
            let Ok(files) = fs::read_dir(shard.path()) else { continue };
            for file in files.flatten() {
                if file.file_name().to_string_lossy().ends_with(RECOVERY_META_SUFFIX) {
                    let _ = fs::remove_file(file.path());
                }
            }
        }
    }

    #[test]
    fn recovery_sidecars_preserve_pin_and_lineage_after_manifest_loss() {
        let tmp = TempDir::new("meta-rebuild");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        let c = v2_entry_conv(&mut archive, 1, None, &(1..=24).collect::<Vec<_>>(), "checkpoint");
        assert_eq!(b.parent.as_deref(), Some(a.id.as_str()));
        assert_eq!(c.parent.as_deref(), Some(b.id.as_str()));
        archive.set_pinned(&a.id, true).unwrap();
        archive.set_pinned(&c.id, true).unwrap();

        // v1 commit, v2 commit and pin each write a sidecar; the manifest row schema is unchanged.
        for (id, parent, pinned) in [
            (a.id.clone(), None, true),
            (b.id.clone(), Some(a.id.clone()), false),
            (c.id.clone(), Some(b.id.clone()), true),
        ] {
            let meta = meta_json(dir, &id).unwrap();
            assert_eq!(meta["v"], 1);
            assert_eq!(meta["id"], serde_json::json!(id));
            assert_eq!(meta["pinned"], pinned);
            assert_eq!(meta["parent"].is_null(), parent.is_none());
        }
        let row = manifest_json(dir)["entries"][0].as_object().unwrap().clone();
        assert!(!row.contains_key("meta") && !row.contains_key("sidecar"), "{row:?}");
        let known = [
            "id", "file", "state_file", "segments", "bytes", "n_tokens", "owner", "conversation",
            "fingerprint", "prefix_hash", "created_ms", "last_used_ms", "parent", "pinned", "reason", "format",
        ];
        assert!(row.keys().all(|key| known.contains(&key.as_str())), "manifest schema changed: {row:?}");

        // A rebuild must not rewrite payload bytes: only the index is reconstructed.
        let slot_bytes = fs::read(&b.file).unwrap();
        let state_bytes = fs::read(c.state_file.as_ref().unwrap()).unwrap();
        drop(archive);
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 3, "{entries:?}");
        assert!(entries.iter().all(|e| e.reason == "recovered"));
        let a2 = entries.iter().find(|e| e.id == a.id).unwrap();
        let b2 = entries.iter().find(|e| e.id == b.id).unwrap();
        let c2 = entries.iter().find(|e| e.id == c.id).unwrap();
        assert!(a2.pinned);
        assert_eq!(a2.parent, None);
        assert!(!b2.pinned);
        assert_eq!(b2.parent.as_deref(), Some(a.id.as_str()));
        assert!(c2.pinned);
        assert_eq!(c2.parent.as_deref(), Some(b.id.as_str()));
        assert_eq!(fs::read(&b2.file).unwrap(), slot_bytes);
        assert_eq!(fs::read(c2.state_file.as_ref().unwrap()).unwrap(), state_bytes);

        // A later pin/unpin keeps the sidecar in step with the manifest.
        archive.set_pinned(&b.id, true).unwrap();
        assert_eq!(meta_json(dir, &b.id).unwrap()["pinned"], true);
        archive.set_pinned(&b.id, false).unwrap();
        assert_eq!(meta_json(dir, &b.id).unwrap()["pinned"], false);
    }

    #[test]
    fn journal_replay_preserves_parent_and_pin_then_sidecars_recover_after_manifest_loss() {
        let tmp = TempDir::new("meta-journal");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        let added = orphan_v1_entry(dir, 1, &(1..=26).collect::<Vec<_>>(), "journal-add");
        // An Add row and a Pin row are journal deltas over the compacted snapshot, not a complete recovery log.
        let mut row = archive.manifest_row(&added);
        row.parent = Some(b.id.clone());
        row.pinned = true;
        archive.append_journal(&JournalOp::Add { v: JOURNAL_VERSION, entry: row }).unwrap();
        archive.append_journal(&JournalOp::Pin { v: JOURNAL_VERSION, id: a.id.clone(), pinned: true }).unwrap();
        drop(archive);

        // With a valid snapshot the journal is authoritative; the sidecars are healed from the replayed rows.
        let archive = Archive::open(config(dir)).unwrap();
        let got = archive.list(None, 0);
        assert!(got.iter().find(|e| e.id == a.id).unwrap().pinned);
        let added_got = got.iter().find(|e| e.id == added.id).unwrap();
        assert!(added_got.pinned);
        assert_eq!(added_got.parent.as_deref(), Some(b.id.as_str()));
        assert_ne!(added_got.reason, "recovered");
        assert_eq!(meta_json(dir, &a.id).unwrap()["pinned"], true);
        assert_eq!(meta_json(dir, &added.id).unwrap()["parent"], serde_json::json!(b.id));
        drop(archive);

        // Lose the manifest: the discarded journal cannot help, so the same values must come from the sidecars.
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let got = archive.list(None, 0);
        assert!(got.iter().all(|e| e.reason == "recovered"));
        assert!(got.iter().find(|e| e.id == a.id).unwrap().pinned);
        let added_got = got.iter().find(|e| e.id == added.id).unwrap();
        assert!(added_got.pinned);
        assert_eq!(added_got.parent.as_deref(), Some(b.id.as_str()));
    }

    #[test]
    fn file_only_rebuild_repairs_a_missing_parent_but_keeps_the_pin() {
        let tmp = TempDir::new("meta-missing-parent");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        assert_eq!(b.parent.as_deref(), Some(a.id.as_str()));
        archive.set_pinned(&b.id, true).unwrap();
        drop(archive);

        fs::remove_file(&a.file).unwrap();
        fs::remove_file(recovery_meta_path(dir, &a.id).unwrap()).unwrap();
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 1, "{entries:?}");
        assert_eq!(entries[0].id, b.id);
        assert!(entries[0].pinned, "a missing parent must not drop the child's pin");
        assert_eq!(entries[0].parent, None, "a missing parent link must be cleared, not guessed");
        assert!(meta_json(dir, &b.id).unwrap()["parent"].is_null(), "the stale link is healed on disk");
    }

    #[test]
    fn file_only_rebuild_rejects_incompatible_parents() {
        let tmp = TempDir::new("meta-bad-parent");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        let other_owner = save(&mut archive, 2, &(1..=20).collect::<Vec<_>>());
        let longer = save(&mut archive, 1, &(1..=30).collect::<Vec<_>>());
        assert_eq!(b.parent.as_deref(), Some(a.id.as_str()));
        assert_eq!(longer.parent.as_deref(), Some(b.id.as_str()));
        drop(archive);

        // Forge two stale sidecars: b points at a different owner, a points at a longer (non-prefix) history.
        write_recovery_meta(dir, &b.id, Some(&other_owner.id), false).unwrap();
        write_recovery_meta(dir, &a.id, Some(&longer.id), false).unwrap();
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 4, "{entries:?}");
        assert_eq!(entries.iter().find(|e| e.id == b.id).unwrap().parent, None, "owner mismatch");
        assert_eq!(entries.iter().find(|e| e.id == a.id).unwrap().parent, None, "not a strict prefix");
        assert_eq!(
            entries.iter().find(|e| e.id == longer.id).unwrap().parent.as_deref(),
            Some(b.id.as_str()),
            "a compatible link is still restored"
        );
    }

    #[test]
    fn legacy_payloads_without_sidecars_rebuild_with_documented_defaults() {
        let tmp = TempDir::new("meta-legacy");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        archive.set_pinned(&a.id, true).unwrap();
        let v2 = v2_entry(&mut archive, 1, &(30..=45).collect::<Vec<_>>(), "legacy");
        // A historical orphan v1 file, never committed, with no sidecar at all.
        let orphan_tokens: Vec<u32> = (500..=510).collect();
        let orphan_path = dir.join("fe").join("orphan.slot");
        write_slot(&orphan_path, 3, FP, &orphan_tokens);
        drop(archive);

        remove_all_sidecars(dir);
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 4, "{entries:?}");
        assert!(entries.iter().all(|e| e.reason == "recovered"));
        assert!(entries.iter().all(|e| !e.pinned && e.parent.is_none()));
        // Payloads remain readable: the legacy fallback did not corrupt the index.
        assert_eq!(
            archive.lookup(1, &(1..=20).collect::<Vec<_>>(), 20, FP, 100).unwrap().unwrap().id,
            b.id
        );
        assert_eq!(
            archive.lookup(1, &(30..=45).collect::<Vec<_>>(), 16, FP, 100).unwrap().unwrap().id,
            v2.id
        );
        // Sidecars are backfilled with the safe defaults so a *later* loss is at least consistent.
        assert_eq!(meta_json(dir, &a.id).unwrap()["pinned"], false);
    }

    #[test]
    fn recovered_pin_blocks_lineage_pruning_and_ttl() {
        let tmp = TempDir::new("meta-gc");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        let c = save(&mut archive, 1, &(1..=30).collect::<Vec<_>>());
        archive.set_pinned(&a.id, true).unwrap();
        let (a_bytes, c_bytes) = (a.bytes, c.bytes);
        drop(archive);

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        assert!(
            archive.list(None, 0).iter().find(|e| e.id == a.id).unwrap().pinned,
            "the pin must survive a file-only rebuild"
        );
        drop(archive);

        let mut cfg = config(dir);
        cfg.budget_bytes = RESERVE_BYTES + a_bytes + c_bytes;
        let mut archive = Archive::open(cfg).unwrap();
        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 1, "only the unpinned ancestor may be pruned: {report:?}");
        let left = archive.list(None, 0);
        assert_eq!(left.len(), 2, "{left:?}");
        assert!(left.iter().any(|e| e.id == a.id && e.pinned));
        assert!(left.iter().any(|e| e.id == c.id));
        assert!(!left.iter().any(|e| e.id == b.id));
        assert!(!recovery_meta_path(dir, &b.id).unwrap().exists(), "eviction removes the sidecar");
        assert!(recovery_meta_path(dir, &a.id).unwrap().exists());

        // TTL honours the recovered pin too, even with an ancient last-used timestamp. Use a wide TTL so the
        // unpinned leaf stays fresh while the ancient pinned ancestor would otherwise have expired.
        archive.set_policy(60_000, 0, 0);
        set_last_used(&mut archive, &a.id, 0);
        assert_eq!(archive.gc().unwrap().evicted, 0);
        assert!(a.file.exists());
    }

    #[test]
    fn delete_and_corrupt_sidecar_behaviour() {
        let tmp = TempDir::new("meta-delete");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(20..=26).collect::<Vec<_>>());
        assert!(recovery_meta_path(dir, &a.id).unwrap().exists());
        archive.delete(&a.id).unwrap();
        assert!(!recovery_meta_path(dir, &a.id).unwrap().exists(), "delete removes the sidecar");
        assert!(recovery_meta_path(dir, &b.id).unwrap().exists());

        // A corrupt sidecar is treated exactly like a legacy one, then healed with the safe defaults.
        fs::write(recovery_meta_path(dir, &b.id).unwrap(), b"{ not json").unwrap();
        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].pinned && entries[0].parent.is_none());
        assert_eq!(meta_json(dir, &b.id).unwrap()["pinned"], false);
    }

    /// #147: a wrong version or wrong id is a proven structural defect, not an inconclusive read: the existing
    /// repair/default path must still run and `open` must succeed.
    #[test]
    fn incompatible_sidecars_repair_without_aborting_open() {
        let tmp = TempDir::new("meta-incompatible");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        archive.set_pinned(&b.id, true).unwrap();
        drop(archive);

        let b_path = recovery_meta_path(dir, &b.id).unwrap();
        let mut bad_version: serde_json::Value = serde_json::from_slice(&fs::read(&b_path).unwrap()).unwrap();
        bad_version["v"] = serde_json::json!(RECOVERY_META_VERSION + 1);
        fs::write(&b_path, serde_json::to_vec(&bad_version).unwrap()).unwrap();
        let a_path = recovery_meta_path(dir, &a.id).unwrap();
        let mut bad_id: serde_json::Value = serde_json::from_slice(&fs::read(&a_path).unwrap()).unwrap();
        bad_id["id"] = serde_json::json!(b.id);
        fs::write(&a_path, serde_json::to_vec(&bad_id).unwrap()).unwrap();

        fs::remove_file(dir.join(MANIFEST)).unwrap();
        let archive = Archive::open(config(dir)).unwrap();
        let entries = archive.list(None, 0);
        assert!(!entries.iter().find(|e| e.id == a.id).unwrap().pinned);
        assert!(!entries.iter().find(|e| e.id == b.id).unwrap().pinned, "wrong version must default the pin");
        assert_eq!(meta_json(dir, &b.id).unwrap()["v"], RECOVERY_META_VERSION, "the sidecar is healed");
        assert_eq!(meta_json(dir, &a.id).unwrap()["id"], serde_json::json!(a.id));
    }

    /// #147: a transient read error on a valid sidecar during a file-only rebuild must abort `open` instead of
    /// defaulting the entry and letting reconciliation atomically replace the sidecar with those defaults.
    #[test]
    fn transient_recovery_meta_read_error_during_rebuild_preserves_sidecar_and_pin() {
        let tmp = TempDir::new("meta-transient-rebuild");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        assert_eq!(b.parent.as_deref(), Some(a.id.as_str()));
        archive.set_pinned(&b.id, true).unwrap();
        drop(archive);

        let meta_path = recovery_meta_path(dir, &b.id).unwrap();
        let original = fs::read(&meta_path).unwrap();
        assert_eq!(meta_json(dir, &b.id).unwrap()["pinned"], true);
        fs::remove_file(dir.join(MANIFEST)).unwrap();

        // A one-shot error at the recovery-meta read boundary for `b`, during the rebuild's apply step.
        slot_segments::test_fault::arm_for(slot_segments::test_fault::Point::ArchiveRecoveryMeta, &b.id);
        let failed = Archive::open(config(dir));
        slot_segments::test_fault::disarm();

        assert!(
            failed.is_err(),
            "open must abort on an inconclusive sidecar read; instead it succeeded and the sidecar is {:?}",
            meta_json(dir, &b.id)
        );
        assert_eq!(fs::read(&meta_path).unwrap(), original, "the valid sidecar was overwritten");
        assert!(!dir.join(MANIFEST).exists(), "a failed open published a rebuilt manifest");

        // A clean retry recovers the original sidecar, pin and lineage byte-for-byte.
        let archive = Archive::open(config(dir)).unwrap();
        let got = archive.list(None, 0).into_iter().find(|e| e.id == b.id).unwrap();
        assert!(got.pinned, "the pin was lost after a transient sidecar read error");
        assert_eq!(got.parent.as_deref(), Some(a.id.as_str()), "the lineage was lost");
        assert_eq!(fs::read(&meta_path).unwrap(), original);
        drop(archive);

        // The recovered pin still protects the entry from TTL eviction with an ancient last-used time.
        let mut archive = Archive::open(config(dir)).unwrap();
        set_last_used(&mut archive, &b.id, 0);
        archive.set_policy(60_000, 0, 0);
        assert_eq!(archive.gc().unwrap().evicted, 0, "the recovered pin must block TTL eviction");
        assert!(b.file.exists());
    }

    /// #147: reconciliation must propagate an inconclusive sidecar read instead of writing its defaulted
    /// in-memory row over a still-valid sidecar. The temp-file + rename write path itself is unchanged.
    #[test]
    fn transient_recovery_meta_read_error_during_reconciliation_does_not_write_defaults() {
        let tmp = TempDir::new("meta-transient-reconcile");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let a = save(&mut archive, 1, &(1..=10).collect::<Vec<_>>());
        let b = save(&mut archive, 1, &(1..=20).collect::<Vec<_>>());
        drop(archive);

        // A valid sidecar carrying metadata that the authoritative manifest row does not.
        write_recovery_meta(dir, &b.id, Some(&a.id), true).unwrap();
        let meta_path = recovery_meta_path(dir, &b.id).unwrap();
        let original = fs::read(&meta_path).unwrap();

        // Default the in-memory row so reconciliation would otherwise overwrite the sidecar.
        let mut manifest = manifest_json(dir);
        let row = manifest["entries"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|row| row["id"].as_str() == Some(b.id.as_str()))
            .unwrap();
        row["parent"] = serde_json::Value::Null;
        row["pinned"] = serde_json::json!(false);
        write_manifest_json(dir, &manifest);

        slot_segments::test_fault::arm_for(slot_segments::test_fault::Point::ArchiveRecoveryMeta, &b.id);
        let failed = Archive::open(config(dir));
        slot_segments::test_fault::disarm();
        assert!(
            failed.is_err(),
            "reconciliation must propagate an inconclusive read; instead open succeeded and the sidecar is {:?}",
            meta_json(dir, &b.id)
        );
        assert_eq!(
            fs::read(&meta_path).unwrap(),
            original,
            "reconciliation wrote defaults over a valid sidecar after an inconclusive read"
        );

        // A clean retry still heals the stale sidecar from the authoritative row (existing repair path).
        let _archive = Archive::open(config(dir)).unwrap();
        assert_eq!(meta_json(dir, &b.id).unwrap()["pinned"], false);
        assert!(meta_json(dir, &b.id).unwrap()["parent"].is_null());
    }

    /// The commit-wait helper used by the scheduler must report the writer exiting, and joining it must still return
    /// the committed entry (or the writer's error). No GPU is involved in this path.
    #[test]
    fn async_save_is_finished_only_after_the_writer_commits() {
        let tmp = TempDir::new("async-finished");
        let owner = 7u64;
        let tokens = vec![1u32, 2, 3, 4, 5, 6];
        let archive = Arc::new(Mutex::new(Archive::open(config(tmp.path())).unwrap()));
        let (mut sink, writer) = start_async_segmented_save(archive.clone(), owner, "test").unwrap();
        assert!(!writer.is_finished(), "the writer is still waiting for begin");

        sink.begin(&tokens, owner, FP, 0).unwrap();
        let mut parent: Option<String> = None;
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(sink.put(parent.as_deref(), chunk, &payload).unwrap());
        }
        sink.state(&tokens, b"test-recurrent-payload").unwrap();
        sink.finish().unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while !writer.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(writer.is_finished(), "the writer exited after the commit");
        let entry = writer.join().unwrap();
        assert_eq!(entry.n_tokens, tokens.len());
        assert!(entry.file.exists());
        assert!(archive.lock().unwrap().lookup(owner, &tokens, tokens.len(), FP, 16).unwrap().is_some());
    }

    /// The deferred-finish path used by the multi-slot checkpoint: the commit result must still surface at `join`,
    /// and no entry may be visible before the writer has committed it.
    #[test]
    fn async_save_deferred_finish_reports_the_commit_at_join() {
        let tmp = TempDir::new("async-deferred");
        let owner = 9u64;
        let tokens = vec![10u32, 11, 12, 13, 14, 15];
        let archive = Arc::new(Mutex::new(Archive::open(config(tmp.path())).unwrap()));
        let gate = Arc::new(CommitGate::default());
        archive.lock().unwrap().arm_commit_gate(Arc::clone(&gate));
        let (mut sink, writer) = start_async_segmented_save(archive.clone(), owner, "test").unwrap();
        sink.begin(&tokens, owner, FP, 0).unwrap();
        let mut parent: Option<String> = None;
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(sink.put(parent.as_deref(), chunk, &payload).unwrap());
        }
        sink.state(&tokens, b"test-recurrent-payload").unwrap();

        // Hold the archive mutex across the queueing of the deferred finish and the assertion: the writer commits
        // under this same mutex, so it cannot publish the entry while the guard is held. The check therefore runs
        // after Finish was queued but before the writer can commit, instead of racing the writer for the lock.
        // Two segments + state + finish fill but do not exceed ASYNC_SEGMENT_RING, so the bounded send cannot
        // block while the mutex is held.
        let guard = archive.lock().unwrap();
        sink.finish_deferred().unwrap();
        assert!(guard.list(None, 0).is_empty(), "no entry before the commit");
        drop(guard);

        // The writer pauses inside the commit after staging the row but before the journal sync. Probing the normal
        // read boundary here must either be excluded by the commit mutex or see no entry. If a future ordering
        // published the row before durability, the reader would see it and this assertion would fail.
        let release = CommitGateRelease::new(&gate);
        gate.wait_until_arrived();
        match archive.try_lock() {
            Ok(a) => assert!(a.list(None, 0).is_empty(), "entry became visible before journal durability"),
            Err(TryLockError::WouldBlock) => {} // expected: writer holds the commit mutex
            Err(TryLockError::Poisoned(_)) => panic!("archive mutex poisoned"),
        }
        release.release();

        let entry = writer.join().unwrap();
        assert_eq!(entry.n_tokens, tokens.len());
        assert!(archive.lock().unwrap().lookup(owner, &tokens, tokens.len(), FP, 16).unwrap().is_some());
    }

    /// The deferred-finish error path: a commit failure must surface at `join`, publish no entry and release the
    /// segment references. A zero budget fails `finish_segmented` deterministically at `reserve_budget`.
    #[test]
    fn async_save_deferred_commit_error_surfaces_at_join() {
        let tmp = TempDir::new("async-deferred-error");
        let owner = 11u64;
        let tokens = vec![20u32, 21, 22, 23, 24, 25];
        let cfg = ArchiveConfig {
            dir: tmp.path().to_path_buf(),
            budget_bytes: 0,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        };
        let archive = Arc::new(Mutex::new(Archive::open(cfg).unwrap()));
        let (mut sink, writer) = start_async_segmented_save(archive.clone(), owner, "test").unwrap();
        sink.begin(&tokens, owner, FP, 0).unwrap();
        let mut parent: Option<String> = None;
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(sink.put(parent.as_deref(), chunk, &payload).unwrap());
        }
        sink.state(&tokens, b"test-recurrent-payload").unwrap();
        sink.finish_deferred().unwrap();

        let err = writer.join().unwrap_err().to_string();
        assert!(err.contains("budget"), "unexpected error: {err}");
        let mut a = archive.lock().unwrap();
        assert!(a.list(None, 0).is_empty(), "a failed commit publishes no entry");
        assert!(a.lookup(owner, &tokens, tokens.len(), FP, 16).unwrap().is_none());
    }

    /// A journal commit failure during an async save surfaces at `join` with its original I/O cause and is not
    /// typed as a recoverable conflict, so the automatic checkpoint cannot route it to v1.
    #[test]
    fn async_commit_io_error_surfaces_at_join_without_conflict_type() {
        let tmp = TempDir::new("async-commit-io");
        let dir = tmp.path();
        let owner = 12u64;
        let tokens = vec![30u32, 31, 32, 33, 34, 35];
        let cfg = config(dir);
        let archive = Arc::new(Mutex::new(Archive::open(cfg).unwrap()));
        let (mut sink, writer) = start_async_segmented_save(archive.clone(), owner, "test").unwrap();
        sink.begin(&tokens, owner, FP, 0).unwrap();
        let mut parent = None;
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(sink.put(parent.as_deref(), chunk, &payload).unwrap());
        }
        sink.state(&tokens, b"test-recurrent-payload").unwrap();
        // Turning the journal into a directory makes the commit fail when the writer opens it.
        fs::create_dir(dir.join(JOURNAL)).unwrap();
        sink.finish_deferred().unwrap();
        let err = writer.join().unwrap_err();
        assert!(format!("{err:#}").contains(JOURNAL), "the journal I/O cause must survive at join: {err:#}");
        assert!(!slot_segments::is_segment_conflict(&err), "a commit failure must not look like a conflict");
        assert!(archive.lock().unwrap().list(None, 0).is_empty(), "a failed commit publishes no entry");
        fs::remove_dir(dir.join(JOURNAL)).unwrap();
    }

    /// A validated same-id payload mismatch is the only recoverable v2 failure. The abort it triggers must leave
    /// the stored segment and its refs untouched, while a separate v1 full snapshot of the new content remains
    /// usable and does not touch the conflicting `.seg`.
    #[test]
    fn collision_aborts_then_v1_snapshot_preserves_shared_segment() {
        fn temps(root: &Path) -> Vec<PathBuf> {
            fn walk(p: &Path, out: &mut Vec<PathBuf>) {
                for entry in fs::read_dir(p).unwrap().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path, out);
                    } else if path.to_string_lossy().contains(".tmp") {
                        out.push(path);
                    }
                }
            }
            let mut out = Vec::new();
            walk(root, &mut out);
            out
        }

        let tmp = TempDir::new("collision-v1");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let owner = 7u64;
        let tokens: Vec<u32> = (1..=8).collect();

        let original = v2_entry_conv(&mut archive, owner, None, &tokens, "segmented");
        let conflicting_id = original.segments[1].id.clone();
        let conflicting_file = archive.segments.segment(&conflicting_id).unwrap().file.clone();
        let conflicting_bytes = fs::read(&conflicting_file).unwrap();
        assert_eq!(archive.segments.segment(&conflicting_id).unwrap().refs, 1);

        // A different conversation gives a different entry id but the same content-addressed segment ids.
        let mut save = archive
            .begin_segmented_conv(&tokens, owner, Some("other"), FP, 0, "segmented")
            .unwrap();
        assert!(!save.is_reusable());
        let mut parent = save.parent().map(str::to_string);
        let first = &tokens[..4];
        let matching: Vec<u8> = first.iter().flat_map(|t| t.to_le_bytes()).collect();
        parent = Some(archive.put_segment(&mut save, parent.as_deref(), first, &matching).unwrap());
        assert_eq!(
            archive.segments.segment(&slot_segments::segment_id(FP, None, first)).unwrap().refs,
            2,
            "the identical payload dedupes and takes a ref"
        );

        let second = &tokens[4..8];
        let different: Vec<u8> = second.iter().flat_map(|t| t.wrapping_add(100).to_le_bytes()).collect();
        let err = archive
            .put_segment(&mut save, parent.as_deref(), second, &different)
            .unwrap_err();
        assert!(slot_segments::is_segment_conflict(&err), "expected a typed conflict: {err:#}");
        assert_eq!(err.downcast_ref::<slot_segments::SegmentConflictError>().unwrap().id, conflicting_id);
        assert!(save.aborted);
        // The conflict and its abort leave the stored segment, its bytes and its refs exactly as they were.
        assert_eq!(archive.segments.segment(&conflicting_id).unwrap().refs, 1);
        assert_eq!(fs::read(&conflicting_file).unwrap(), conflicting_bytes);
        assert_eq!(
            archive.segments.segment(&slot_segments::segment_id(FP, None, first)).unwrap().refs,
            1,
            "the ref taken by the deduped first segment was released by abort"
        );
        assert!(temps(dir).is_empty(), "the aborted save left temp files: {:?}", temps(dir));

        // The original v2 entry is still fully usable.
        assert_eq!(
            archive.lookup_leased_conv(owner, None, &tokens, 16, FP, 100).unwrap().unwrap().0.id,
            original.id
        );
        assert_eq!(archive.segmented_restore_plan(&original).unwrap().tokens, tokens);

        // A v1 snapshot of the same content in the other scope commits without changing the shared segment.
        // The archive-layer fixture is a fully framed STRATASLOT header + footer with no KV frames (n_parts = 0):
        // it proves commit, header/token validation and scoped lookup here. The GPU-side KV-frame preflight is
        // covered separately by gpu_model::slot::tests::preflight_accepts_a_well_formed_slot_stream.
        let (v1_id, path) = match archive.prepare_save_conv(owner, Some("other"), &tokens, FP, "segmented").unwrap() {
            SaveSlot::Existing(_) => panic!("the aborted save must not publish an entry"),
            SaveSlot::New { id, path, .. } => (id, path),
        };
        write_slot(&path, owner, FP, &tokens);
        let v1 = archive
            .commit_save_conv(&v1_id, &path, owner, Some("other"), &tokens, FP, "segmented")
            .unwrap();
        assert_eq!(v1.format, 1);
        assert_eq!(read_entry_tokens(&v1).unwrap(), tokens);
        assert_eq!(
            archive.lookup_leased_conv(owner, Some("other"), &tokens, 16, FP, 100).unwrap().unwrap().0.id,
            v1.id
        );
        assert_eq!(fs::read(&conflicting_file).unwrap(), conflicting_bytes);
    }

    /// Restore one entry's segment payloads through the production async reader, without a GPU.
    fn restore_payloads(archive: Arc<Mutex<Archive>>, entry: &ArchiveEntry) -> Vec<Vec<u8>> {
        use crate::gpu_model::SegmentSource;
        let (_plan, mut source, handle) =
            start_async_segmented_restore(archive, entry.clone(), None).unwrap();
        let mut out = Vec::new();
        while let Some((_, _, payload)) = source.next().unwrap() {
            out.push(payload);
        }
        source.state().unwrap();
        handle.join().unwrap();
        out
    }

    /// A transient read error while saving different KV for a shared segment used to delete that segment and write
    /// the replacement bytes, so an older entry restored the wrong KV with no signal. The save must abort instead:
    /// the older entry keeps its bytes, its row and its refs, and the deferred prior v1 checkpoint stays usable.
    #[test]
    fn transient_segment_read_error_preserves_shared_restore_and_prior_v1() {
        let tmp = TempDir::new("read-io-restore");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let owner = 7u64;
        let tokens: Vec<u32> = (1..=8).collect();
        let expected: Vec<Vec<u8>> = tokens
            .chunks(4)
            .map(|chunk| chunk.iter().flat_map(|t| t.to_le_bytes()).collect())
            .collect();

        // The older v2 entry owns two 4-token segments that the replacement save will also address.
        let original = v2_entry_conv(&mut archive, owner, Some("older"), &tokens, "checkpoint");
        assert_eq!(original.segments.len(), 2);
        let shared_id = original.segments[1].id.clone();
        let shared_file = archive.segments.segment(&shared_id).unwrap().file.clone();
        let shared_bytes = fs::read(&shared_file).unwrap();

        // A prior v1 checkpoint with the same id as the new v2 save must survive the aborted save (#47).
        let (v1_id, v1_path) = match archive
            .prepare_save_conv(owner, Some("target"), &tokens, FP, "checkpoint")
            .unwrap()
        {
            SaveSlot::Existing(_) => panic!("no entry should exist in the target scope"),
            SaveSlot::New { id, path, .. } => (id, path),
        };
        write_slot(&v1_path, owner, FP, &tokens);
        let prior_v1 = archive
            .commit_save_conv(&v1_id, &v1_path, owner, Some("target"), &tokens, FP, "checkpoint")
            .unwrap();
        assert_eq!(prior_v1.format, 1);

        let mut save = archive
            .begin_segmented_conv(&tokens, owner, Some("target"), FP, 0, "checkpoint")
            .unwrap();
        assert!(save.replaced_v1.is_some(), "begin must defer the prior v1 checkpoint");
        assert!(!save.is_reusable());

        let mut parent = save.parent().map(str::to_string);
        parent = Some(
            archive
                .put_segment(&mut save, parent.as_deref(), &tokens[..4], &expected[0])
                .unwrap(),
        );
        assert_eq!(
            archive.segments.segment(&slot_segments::segment_id(FP, None, &tokens[..4])).unwrap().refs,
            2,
            "the identical payload dedupes and takes a ref"
        );

        let different: Vec<u8> = tokens[4..8].iter().flat_map(|t| t.wrapping_add(100).to_le_bytes()).collect();
        slot_segments::test_fault::arm(slot_segments::test_fault::Point::SegmentFull);
        let put = archive.put_segment(&mut save, parent.as_deref(), &tokens[4..8], &different);
        slot_segments::test_fault::disarm();

        // Restore the older entry from disk whatever the save did. On the unfixed code the shared segment was
        // rewritten, so this reads the replacement KV instead of the older entry's own payload.
        let shared = Arc::new(Mutex::new(archive));
        let restored = restore_payloads(Arc::clone(&shared), &original);
        assert_eq!(restored, expected, "the older entry must restore its own KV, not the replacement bytes");

        // With the fix, the save aborted on the inconclusive read and touched nothing else.
        let err = put.unwrap_err();
        assert_eq!(slot_segments::classify_segment_read(&err), slot_segments::SegmentReadFault::Io);
        assert!(
            !slot_segments::is_segment_conflict(&err),
            "an I/O error must not route to v1 through #47's typed gate"
        );
        let mut archive = Arc::try_unwrap(shared).ok().expect("no helper retains the archive").into_inner().unwrap();
        assert!(save.aborted);
        assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
        assert_eq!(fs::read(&shared_file).unwrap(), shared_bytes);
        assert_eq!(
            archive.segments.segment(&slot_segments::segment_id(FP, None, &tokens[..4])).unwrap().refs,
            1,
            "the ref taken by the deduped first segment was released by abort"
        );
        assert_eq!(archive.list(None, 0).len(), 2, "the failed save published no v2 entry");
        assert!(archive.entry_data_present(&archive.entries[&prior_v1.id]).unwrap());
        let hit = archive
            .lookup_leased_conv(owner, Some("target"), &tokens, 16, FP, 100)
            .unwrap()
            .unwrap();
        assert_eq!(hit.0.id, prior_v1.id, "the prior v1 checkpoint survives");
        drop(hit);

        drop(archive);
        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.list(None, 0).len(), 2);
        assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
        assert_eq!(archive.gc().unwrap().evicted, 0, "a valid checkpoint is not evicted after a retry");
    }

    /// An inconclusive segment read at startup must fail open: publishing an index without the row would let a
    /// later `put` overwrite bytes that another entry may still need. A retry with no fault loads it normally.
    #[test]
    fn transient_segment_read_error_fails_archive_open_without_dropping_the_entry() {
        let tmp = TempDir::new("open-io-archive");
        let dir = tmp.path();
        let entry = {
            let mut archive = Archive::open(config(dir)).unwrap();
            v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented")
        };
        let segment_file = entry.segments[0].id.clone();
        let bytes = fs::read(archive_segment_file(dir, &segment_file)).unwrap();
        let manifest = fs::read(dir.join(MANIFEST)).unwrap();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::SegmentInfo);
        assert!(Archive::open(config(dir)).is_err(), "startup must retry an inconclusive segment read");
        slot_segments::test_fault::disarm();
        assert_eq!(fs::read(archive_segment_file(dir, &segment_file)).unwrap(), bytes);
        assert_eq!(fs::read(dir.join(MANIFEST)).unwrap(), manifest);

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.segments.segment(&segment_file).unwrap().refs, 1);
    }

    /// GC must keep an entry and its segment refs when a stat is inconclusive, not evict it as missing data.
    #[test]
    fn gc_keeps_entry_when_data_stat_is_inconclusive() {
        let tmp = TempDir::new("gc-io-archive");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let entry = v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented");
        let shared_id = entry.segments[0].id.clone();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::EntryStat);
        let report = archive.gc().unwrap();
        slot_segments::test_fault::disarm();
        assert_eq!(report.evicted, 0, "an inconclusive stat must not evict the entry");
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);

        let report = archive.gc().unwrap();
        assert_eq!(report.evicted, 0, "a valid entry stays after a retry");
        assert!(archive.entry_data_present(&archive.entries[&entry.id]).unwrap());
    }

    /// An inconclusive archive journal read must abort open: treating it as an empty repaired journal would
    /// compact away an entry whose row only the journal carried.
    #[test]
    fn transient_archive_journal_read_error_fails_open_without_trimming_the_journal() {
        let tmp = TempDir::new("archive-journal-io");
        let dir = tmp.path();
        let journal_added = {
            let mut archive = Archive::open(config(dir)).unwrap();
            save(&mut archive, 1, &(1..=6).collect::<Vec<_>>());
            let added = orphan_v1_entry(dir, 9, &(80..=86).collect::<Vec<_>>(), "journal-add");
            archive
                .append_journal(&JournalOp::Add { v: JOURNAL_VERSION, entry: archive.manifest_row(&added) })
                .unwrap();
            added
        };
        let journal = fs::read(dir.join(JOURNAL)).unwrap();
        assert!(!journal.is_empty());
        let manifest = fs::read(dir.join(MANIFEST)).unwrap();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::ArchiveJournal);
        assert!(Archive::open(config(dir)).is_err(), "an inconclusive journal read must abort open");
        slot_segments::test_fault::disarm();
        assert_eq!(fs::read(dir.join(JOURNAL)).unwrap(), journal, "the journal was not cleared or compacted");
        assert_eq!(fs::read(dir.join(MANIFEST)).unwrap(), manifest);

        let archive = Archive::open(config(dir)).unwrap();
        assert!(archive.list(None, 0).iter().any(|entry| entry.id == journal_added.id), "the journal row survived");
    }

    /// An inconclusive manifest read must abort open rather than move the manifest aside and rebuild.
    #[test]
    fn transient_archive_manifest_read_error_fails_open_without_rebuilding() {
        let tmp = TempDir::new("archive-manifest-io");
        let dir = tmp.path();
        let entry = {
            let mut archive = Archive::open(config(dir)).unwrap();
            v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented")
        };
        let manifest = fs::read(dir.join(MANIFEST)).unwrap();
        let state = fs::read(entry.state_file.as_ref().unwrap()).unwrap();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::ArchiveManifest);
        assert!(Archive::open(config(dir)).is_err(), "an inconclusive manifest read must abort open");
        slot_segments::test_fault::disarm();
        assert_eq!(fs::read(dir.join(MANIFEST)).unwrap(), manifest);
        assert_eq!(fs::read(entry.state_file.as_ref().unwrap()).unwrap(), state);

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.segments.segment(&entry.segments[0].id).unwrap().refs, 1);
    }

    /// The archive validation loop's io guard must be reached when the manifest is valid.
    #[test]
    fn transient_validate_error_during_archive_open_preserves_entry() {
        let tmp = TempDir::new("open-validate-io");
        let dir = tmp.path();
        let entry = {
            let mut archive = Archive::open(config(dir)).unwrap();
            v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented")
        };

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::ArchiveValidate);
        assert!(Archive::open(config(dir)).is_err(), "an inconclusive validation must abort open");
        slot_segments::test_fault::disarm();
        assert!(entry.state_file.as_ref().unwrap().exists());
        assert!(archive_segment_file(dir, &entry.segments[0].id).exists());

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.segments.segment(&entry.segments[0].id).unwrap().refs, 1);
    }

    /// A rebuild must not drop a v2 entry on an inconclusive state read: the later refcount sync and segment GC
    /// would delete its exclusive segments permanently.
    #[test]
    fn transient_state_read_during_rebuild_aborts_archive_open_without_dropping_the_entry() {
        let tmp = TempDir::new("rebuild-state-io");
        let dir = tmp.path();
        let entry = {
            let mut archive = Archive::open(config(dir)).unwrap();
            v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented")
        };
        let state = fs::read(entry.state_file.as_ref().unwrap()).unwrap();
        let segments: Vec<(String, Vec<u8>)> = entry
            .segments
            .iter()
            .map(|s| (s.id.clone(), fs::read(archive_segment_file(dir, &s.id)).unwrap()))
            .collect();
        fs::remove_file(dir.join(MANIFEST)).unwrap();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::ArchiveStateRead);
        assert!(Archive::open(config(dir)).is_err(), "an inconclusive rebuild read must abort open");
        slot_segments::test_fault::disarm();
        assert_eq!(fs::read(entry.state_file.as_ref().unwrap()).unwrap(), state);
        for (id, bytes) in &segments {
            assert_eq!(fs::read(archive_segment_file(dir, id)).unwrap(), *bytes, "segment {id} survived");
        }
        assert!(!dir.join(MANIFEST).exists(), "no index was published");

        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert!(archive.segmented_restore_plan(&entry).is_ok());
        assert_eq!(archive.gc().unwrap().evicted, 0, "the rebuilt entry is not evicted after a retry");
    }

    /// The same protection applies to a validation failure inside the rebuild path.
    #[test]
    fn transient_validate_error_during_rebuild_aborts_archive_open_without_dropping_the_entry() {
        let tmp = TempDir::new("rebuild-validate-io");
        let dir = tmp.path();
        let entry = {
            let mut archive = Archive::open(config(dir)).unwrap();
            v2_entry(&mut archive, 3, &(1..=8).collect::<Vec<_>>(), "segmented")
        };
        let segment_file = archive_segment_file(dir, &entry.segments[0].id);
        let bytes = fs::read(&segment_file).unwrap();
        fs::remove_file(dir.join(MANIFEST)).unwrap();

        slot_segments::test_fault::arm(slot_segments::test_fault::Point::ArchiveValidate);
        assert!(Archive::open(config(dir)).is_err(), "an inconclusive rebuild validation must abort open");
        slot_segments::test_fault::disarm();
        assert_eq!(fs::read(&segment_file).unwrap(), bytes, "the exclusive segment was not GC'd");
        assert!(!dir.join(MANIFEST).exists());

        let mut archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.segments.segment(&entry.segments[0].id).unwrap().refs, 1);
        assert_eq!(archive.gc().unwrap().evicted, 0);
    }

    /// Create enough v2 entries that both rebuild scans see at least two shards and two candidate files. A fault
    /// armed with `arm_after(point, 1)` therefore fires after one valid candidate has been observed.
    fn dense_rebuild_entries(archive: &mut Archive) -> Vec<ArchiveEntry> {
        let mut entries = Vec::new();
        let mut entry_shards = std::collections::BTreeSet::new();
        let mut segment_shards = std::collections::BTreeSet::new();
        for seed in 0..128u32 {
            let tokens: Vec<u32> = (seed * 64 + 1..seed * 64 + 9).collect();
            // Vary the fingerprint so entry ids span shards; with a fixed fingerprint the shard prefix is fixed.
            let fp = FP ^ (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let entry = v2_entry_fp(archive, fp, 3, &tokens, "rebuild-fault");
            entry_shards.insert(entry.id[..2].to_string());
            segment_shards.extend(entry.segments.iter().map(|seg| seg.id[..2].to_string()));
            entries.push(entry);
            if entry_shards.len() >= 2 && segment_shards.len() >= 2 {
                break;
            }
        }
        assert!(entry_shards.len() >= 2, "the archive rebuild needs at least two shards");
        assert!(segment_shards.len() >= 2, "the segment rebuild needs at least two shards");
        entries
    }

    fn entry_segment_bytes(dir: &Path, entries: &[ArchiveEntry]) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<(String, Vec<u8>)> = entries
            .iter()
            .flat_map(|entry| entry.segments.iter())
            .map(|seg| (seg.id.clone(), fs::read(archive_segment_file(dir, &seg.id)).unwrap()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.dedup_by(|a, b| a.0 == b.0);
        out
    }

    /// A per-entry `ReadDir` error in the segment rebuild must fail open instead of publishing a partial index.
    #[test]
    fn transient_dir_iter_error_during_segment_rebuild_fails_open_without_publishing_manifest() {
        use slot_segments::test_fault::{self, Point};

        for point in [Point::SegmentRebuildRootIter, Point::SegmentRebuildShardIter] {
            let tmp = TempDir::new("seg-rebuild-iter");
            let dir = tmp.path();
            let entries = {
                let mut archive = Archive::open(config(dir)).unwrap();
                dense_rebuild_entries(&mut archive)
            };
            let segments = entry_segment_bytes(dir, &entries);
            let manifest = fs::read(dir.join(MANIFEST)).unwrap();
            fs::remove_file(dir.join(slot_segments::MANIFEST)).unwrap();

            test_fault::arm_after(point, 1);
            let opened = Archive::open(config(dir));
            test_fault::disarm();
            assert!(opened.is_err(), "{point:?}: an inconclusive directory read must abort open");
            assert!(
                !dir.join(slot_segments::MANIFEST).exists(),
                "{point:?}: no partial segment index was published"
            );
            assert_eq!(
                fs::read(dir.join(MANIFEST)).unwrap(),
                manifest,
                "{point:?}: the archive manifest was unchanged"
            );
            for (id, bytes) in &segments {
                assert_eq!(
                    fs::read(archive_segment_file(dir, id)).unwrap(),
                    *bytes,
                    "{point:?}: segment {id} was untouched"
                );
            }

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.stats().entries, entries.len(), "{point:?}: a clean retry restores every entry");
            for entry in &entries {
                assert!(archive.segmented_restore_plan(entry).is_ok(), "{point:?}: the restore plan is valid");
            }
            assert_eq!(archive.gc().unwrap().evicted, 0, "{point:?}: no exclusive segment was evicted");
        }
    }

    /// A per-entry `DirEntry::file_type` error in the segment rebuild must fail open too.
    #[test]
    fn transient_file_type_error_during_segment_rebuild_fails_open_without_publishing_manifest() {
        use slot_segments::test_fault::{self, Point};

        for point in [Point::SegmentRebuildShardType, Point::SegmentRebuildFileType] {
            let tmp = TempDir::new("seg-rebuild-type");
            let dir = tmp.path();
            let entries = {
                let mut archive = Archive::open(config(dir)).unwrap();
                dense_rebuild_entries(&mut archive)
            };
            let segments = entry_segment_bytes(dir, &entries);
            let manifest = fs::read(dir.join(MANIFEST)).unwrap();
            fs::remove_file(dir.join(slot_segments::MANIFEST)).unwrap();

            test_fault::arm_after(point, 1);
            let opened = Archive::open(config(dir));
            test_fault::disarm();
            assert!(opened.is_err(), "{point:?}: an inconclusive file type must abort open");
            assert!(
                !dir.join(slot_segments::MANIFEST).exists(),
                "{point:?}: no partial segment index was published"
            );
            assert_eq!(
                fs::read(dir.join(MANIFEST)).unwrap(),
                manifest,
                "{point:?}: the archive manifest was unchanged"
            );
            for (id, bytes) in &segments {
                assert_eq!(
                    fs::read(archive_segment_file(dir, id)).unwrap(),
                    *bytes,
                    "{point:?}: segment {id} was untouched"
                );
            }

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.stats().entries, entries.len(), "{point:?}: a clean retry restores every entry");
            for entry in &entries {
                assert!(archive.segmented_restore_plan(entry).is_ok(), "{point:?}: the restore plan is valid");
            }
            assert_eq!(archive.gc().unwrap().evicted, 0, "{point:?}: no exclusive segment was evicted");
        }
    }

    /// A per-entry `ReadDir` error in the archive rebuild must fail open before the manifest is compacted or GC
    /// can evict the segments of an entry the incomplete scan would have dropped.
    #[test]
    fn transient_dir_iter_error_during_archive_rebuild_fails_open_without_dropping_entry() {
        use slot_segments::test_fault::{self, Point};

        for point in [Point::ArchiveRebuildRootIter, Point::ArchiveRebuildShardIter] {
            let tmp = TempDir::new("archive-rebuild-iter");
            let dir = tmp.path();
            let entries = {
                let mut archive = Archive::open(config(dir)).unwrap();
                dense_rebuild_entries(&mut archive)
            };
            let states: Vec<(PathBuf, Vec<u8>)> = entries
                .iter()
                .filter_map(|entry| entry.state_file.as_ref().map(|path| (path.clone(), fs::read(path).unwrap())))
                .collect();
            let segments = entry_segment_bytes(dir, &entries);
            fs::remove_file(dir.join(MANIFEST)).unwrap();

            test_fault::arm_after(point, 1);
            let opened = Archive::open(config(dir));
            test_fault::disarm();
            assert!(opened.is_err(), "{point:?}: an inconclusive directory read must abort open");
            assert!(!dir.join(MANIFEST).exists(), "{point:?}: no partial archive manifest was published");
            for (path, bytes) in &states {
                assert_eq!(fs::read(path).unwrap(), *bytes, "{point:?}: state bytes were untouched");
            }
            for (id, bytes) in &segments {
                assert_eq!(
                    fs::read(archive_segment_file(dir, id)).unwrap(),
                    *bytes,
                    "{point:?}: segment {id} was untouched"
                );
            }

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.stats().entries, entries.len(), "{point:?}: a clean retry restores every entry");
            for entry in &entries {
                assert!(archive.segmented_restore_plan(entry).is_ok(), "{point:?}: the restore plan is valid");
            }
            assert_eq!(archive.gc().unwrap().evicted, 0, "{point:?}: no exclusive segment was evicted");
        }
    }

    /// A per-entry `DirEntry::file_type` error in the archive rebuild must fail open before compaction or GC.
    #[test]
    fn transient_file_type_error_during_archive_rebuild_fails_open_without_dropping_entry() {
        use slot_segments::test_fault::{self, Point};

        for point in [Point::ArchiveRebuildShardType, Point::ArchiveRebuildFileType] {
            let tmp = TempDir::new("archive-rebuild-type");
            let dir = tmp.path();
            let entries = {
                let mut archive = Archive::open(config(dir)).unwrap();
                dense_rebuild_entries(&mut archive)
            };
            let states: Vec<(PathBuf, Vec<u8>)> = entries
                .iter()
                .filter_map(|entry| entry.state_file.as_ref().map(|path| (path.clone(), fs::read(path).unwrap())))
                .collect();
            let segments = entry_segment_bytes(dir, &entries);
            fs::remove_file(dir.join(MANIFEST)).unwrap();

            test_fault::arm_after(point, 1);
            let opened = Archive::open(config(dir));
            test_fault::disarm();
            assert!(opened.is_err(), "{point:?}: an inconclusive file type must abort open");
            assert!(!dir.join(MANIFEST).exists(), "{point:?}: no partial archive manifest was published");
            for (path, bytes) in &states {
                assert_eq!(fs::read(path).unwrap(), *bytes, "{point:?}: state bytes were untouched");
            }
            for (id, bytes) in &segments {
                assert_eq!(
                    fs::read(archive_segment_file(dir, id)).unwrap(),
                    *bytes,
                    "{point:?}: segment {id} was untouched"
                );
            }

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.stats().entries, entries.len(), "{point:?}: a clean retry restores every entry");
            for entry in &entries {
                assert!(archive.segmented_restore_plan(entry).is_ok(), "{point:?}: the restore plan is valid");
            }
            assert_eq!(archive.gc().unwrap().evicted, 0, "{point:?}: no exclusive segment was evicted");
        }
    }

    /// A non-UTF-8 filename ending in `.state` becomes U+FFFD under `to_string_lossy`; slicing its id at byte 2
    /// used to panic. The rebuild must treat it as a structural skip and open cleanly.
    #[cfg(unix)]
    #[test]
    fn non_utf8_state_filename_is_skipped_without_panicking() {
        use std::os::unix::ffi::OsStringExt;

        let tmp = TempDir::new("nonutf8-state");
        let dir = tmp.path();
        let shard = dir.join("ab");
        fs::create_dir_all(&shard).unwrap();
        let bad = std::ffi::OsString::from_vec(vec![0xff, 0xfe, b'x', b'.', b's', b't', b'a', b't', b'e']);
        fs::write(shard.join(bad), b"not a state file").unwrap();

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 0, "a malformed state filename is skipped, not fatal");
    }

    /// A save that repairs a corrupt segment and then hits a transient read must release exactly the ref it took,
    /// returning the shared segment to its prior refcount with the repaired bytes intact.
    #[test]
    fn repair_then_transient_io_abort_releases_exactly_one_ref() {
        fn temps(root: &Path) -> Vec<PathBuf> {
            fn walk(p: &Path, out: &mut Vec<PathBuf>) {
                for entry in fs::read_dir(p).unwrap().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path, out);
                    } else if path.to_string_lossy().contains(".tmp") {
                        out.push(path);
                    }
                }
            }
            let mut out = Vec::new();
            walk(root, &mut out);
            out
        }

        let tmp = TempDir::new("repair-abort-archive");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let owner = 7u64;
        let tokens: Vec<u32> = (1..=8).collect();
        let older = v2_entry_conv(&mut archive, owner, Some("older"), &tokens, "checkpoint");
        let shared_id = older.segments[0].id.clone();
        let shared_file = archive.segments.segment(&shared_id).unwrap().file.clone();
        let matching: Vec<u8> = tokens[..4].iter().flat_map(|t| t.to_le_bytes()).collect();

        // Proven corruption: the shared file's footer is bad but its framing can be repaired.
        let mut raw = fs::read(&shared_file).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        fs::write(&shared_file, &raw).unwrap();

        let mut save = archive
            .begin_segmented_conv(&tokens, owner, Some("new"), FP, 0, "checkpoint")
            .unwrap();
        let first = archive.put_segment(&mut save, None, &tokens[..4], &matching).unwrap();
        assert_eq!(first, shared_id);
        assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 2, "repair took one ref");
        let repaired_bytes = fs::read(&shared_file).unwrap();

        let second: Vec<u8> = tokens[4..8].iter().flat_map(|t| t.to_le_bytes()).collect();
        slot_segments::test_fault::arm(slot_segments::test_fault::Point::SegmentFull);
        let err = archive.put_segment(&mut save, Some(&first), &tokens[4..8], &second).unwrap_err();
        slot_segments::test_fault::disarm();
        assert_eq!(slot_segments::classify_segment_read(&err), slot_segments::SegmentReadFault::Io);
        assert!(save.aborted);
        assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1, "the repair ref was released once");
        assert_eq!(fs::read(&shared_file).unwrap(), repaired_bytes);
        assert!(temps(dir).is_empty(), "temp files leaked: {:?}", temps(dir));
        assert_eq!(archive.list(None, 0).len(), 1, "the failed save published no entry");
        assert_eq!(restore_payloads(Arc::new(Mutex::new(archive)), &older)[0], matching);
    }

    /// A state-file I/O failure and a manifest-journal commit failure must keep their original error, publish no
    /// entry, release the refs taken so far and remove state/temp files. A reopen plus GC proves the accounting.
    #[test]
    fn failed_finish_releases_refs_and_temps_after_restart_gc() {
        fn temps(root: &Path) -> Vec<PathBuf> {
            fn walk(p: &Path, out: &mut Vec<PathBuf>) {
                for entry in fs::read_dir(p).unwrap().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path, out);
                    } else if path.to_string_lossy().contains(".tmp") {
                        out.push(path);
                    }
                }
            }
            let mut out = Vec::new();
            walk(root, &mut out);
            out
        }

        // Case 1: the state file cannot be renamed into place.
        {
            let tmp = TempDir::new("finish-state-io");
            let dir = tmp.path();
            let mut archive = Archive::open(config(dir)).unwrap();
            let owner = 9u64;
            let tokens: Vec<u32> = (1..=8).collect();
            let anchor = v2_entry_conv(&mut archive, owner, None, &tokens[..4], "segmented");
            let shared_id = anchor.segments[0].id.clone();
            let shared_file = archive.segments.segment(&shared_id).unwrap().file.clone();
            let shared_bytes = fs::read(&shared_file).unwrap();

            let mut save = archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "segmented").unwrap();
            let state = state_path(dir, &save.id).unwrap();
            fs::create_dir_all(state.parent().unwrap()).unwrap();
            fs::create_dir(&state).unwrap();
            let mut parent = save.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
            }
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 2);
            let err = archive.put_state(&mut save, &tokens, b"recurrent").unwrap_err();
            assert!(format!("{err:#}").contains("renaming"), "the I/O cause must survive: {err:#}");
            assert!(save.aborted && save.state_path.is_none());
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
            assert_eq!(fs::read(&shared_file).unwrap(), shared_bytes);
            assert_eq!(archive.list(None, 0).len(), 1, "no entry was published");
            assert!(temps(dir).is_empty(), "temp files leaked: {:?}", temps(dir));
            fs::remove_dir(&state).unwrap();
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
            assert_eq!(archive.gc().unwrap().evicted, 0);
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
        }

        // Case 2: the manifest journal cannot be opened at commit.
        {
            let tmp = TempDir::new("finish-journal-io");
            let dir = tmp.path();
            let mut archive = Archive::open(config(dir)).unwrap();
            let owner = 10u64;
            let tokens: Vec<u32> = (100..=108).collect();
            let anchor = v2_entry_conv(&mut archive, owner, None, &tokens[..4], "segmented");
            let shared_id = anchor.segments[0].id.clone();
            let shared_file = archive.segments.segment(&shared_id).unwrap().file.clone();
            let shared_bytes = fs::read(&shared_file).unwrap();

            let mut save = archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "segmented").unwrap();
            let mut parent = save.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut save, parent.as_deref(), chunk, &payload).unwrap());
            }
            archive.put_state(&mut save, &tokens, b"recurrent").unwrap();
            let state = save.state_path.clone().unwrap();
            assert!(state.exists());
            fs::remove_file(dir.join(JOURNAL)).unwrap();
            fs::create_dir(dir.join(JOURNAL)).unwrap();
            let err = archive.finish_segmented(&mut save).unwrap_err();
            assert!(format!("{err:#}").contains(JOURNAL), "the commit I/O cause must survive: {err:#}");
            assert!(save.aborted);
            assert!(!state.exists(), "abort must remove the state file");
            assert!(!archive.entries.contains_key(&save.id), "no entry was published");
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
            assert_eq!(fs::read(&shared_file).unwrap(), shared_bytes);
            assert!(temps(dir).is_empty(), "temp files leaked: {:?}", temps(dir));
            fs::remove_dir(dir.join(JOURNAL)).unwrap();
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.stats().entries, 1);
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
            assert_eq!(archive.gc().unwrap().evicted, 0);
            assert_eq!(archive.segments.segment(&shared_id).unwrap().refs, 1);
        }
    }

    /// A valid same-id v1 checkpoint is held back until the v2 entry commits, not deleted at `begin`. A budget
    /// failure (the narrow gate now surfaces it instead of retrying v1) and a journal-commit I/O failure must both
    /// leave that prior checkpoint usable, with no leaked v2 state/temp files or segment refs.
    #[test]
    fn prior_same_id_v1_survives_failed_v2_save() {
        fn temps(root: &Path) -> Vec<PathBuf> {
            fn walk(p: &Path, out: &mut Vec<PathBuf>) {
                for entry in fs::read_dir(p).unwrap().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path, out);
                    } else if path.to_string_lossy().contains(".tmp") {
                        out.push(path);
                    }
                }
            }
            let mut out = Vec::new();
            walk(root, &mut out);
            out
        }

        // Case 1: the budget fits the prior v1 snapshot but not the larger v2 charge.
        {
            let tmp = TempDir::new("v1-survives-budget");
            let dir = tmp.path();
            let owner = 21u64;
            let tokens: Vec<u32> = (1..=64).collect();
            let mut archive = Archive::open(config(dir)).unwrap();
            let v1 = save(&mut archive, owner, &tokens);
            let v1_file = v1.file.clone();
            let v1_bytes = v1.bytes;
            drop(archive);

            let tight = ArchiveConfig {
                budget_bytes: RESERVE_BYTES + v1_bytes + 16,
                ..config(dir)
            };
            let mut archive = Archive::open(tight.clone()).unwrap();
            let mut pending =
                archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
            assert!(!pending.is_reusable());
            assert_eq!(pending.replaced_v1.as_ref().unwrap().id, v1.id);
            assert!(v1_file.exists(), "begin must not touch the prior v1 file");
            assert!(archive.entries.contains_key(&v1.id), "the row stays indexed so compaction persists it");
            let mut parent = pending.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut pending, parent.as_deref(), chunk, &payload).unwrap());
            }
            archive.put_state(&mut pending, &tokens, b"recurrent").unwrap();
            let err = archive.finish_segmented(&mut pending).unwrap_err();
            assert!(format!("{err:#}").contains("does not fit"), "unexpected: {err:#}");
            assert!(pending.aborted);
            assert!(archive.entries.contains_key(&v1.id), "abort must restore the prior v1 row");
            assert!(v1_file.exists());
            assert!(archive.entry_data_present(&archive.entries[&v1.id]).unwrap(), "the prior v1 checkpoint stays usable");
            assert_eq!(archive.lookup(owner, &tokens, tokens.len(), FP, 128).unwrap().unwrap().id, v1.id);
            assert!(temps(dir).is_empty(), "the failed v2 left temp files: {:?}", temps(dir));

            drop(archive);
            let mut archive = Archive::open(tight).unwrap();
            assert_eq!(archive.stats().entries, 1);
            assert_eq!(archive.stats().bytes, v1_bytes);
            assert_eq!(archive.gc().unwrap().evicted, 0, "the prior checkpoint must survive GC");
            assert!(v1_file.exists());
            assert!(archive.segments().list().is_empty(), "the failed v2 left segment refs behind");
        }

        // Case 2: the journal cannot be opened at commit.
        {
            let tmp = TempDir::new("v1-survives-commit-io");
            let dir = tmp.path();
            let owner = 22u64;
            let tokens: Vec<u32> = (200..=264).collect();
            let mut archive = Archive::open(config(dir)).unwrap();
            let v1 = save(&mut archive, owner, &tokens);
            let v1_file = v1.file.clone();
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            let mut pending =
                archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
            let mut parent = pending.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut pending, parent.as_deref(), chunk, &payload).unwrap());
            }
            archive.put_state(&mut pending, &tokens, b"recurrent").unwrap();
            fs::remove_file(dir.join(JOURNAL)).unwrap();
            fs::create_dir(dir.join(JOURNAL)).unwrap();
            let err = archive.finish_segmented(&mut pending).unwrap_err();
            assert!(format!("{err:#}").contains(JOURNAL), "unexpected: {err:#}");
            assert!(pending.aborted);
            assert!(archive.entries.contains_key(&v1.id));
            assert!(v1_file.exists());
            assert_eq!(archive.lookup(owner, &tokens, tokens.len(), FP, 128).unwrap().unwrap().id, v1.id);
            assert_eq!(archive.stats().entries, 1);
            assert!(temps(dir).is_empty(), "the failed v2 left temp files: {:?}", temps(dir));
            fs::remove_dir(dir.join(JOURNAL)).unwrap();
        }
    }

    /// The hold-back is only temporary: a successful v2 commit must still replace the same-id v1 file, leaving a
    /// format-2 entry and no stale v1 file behind.
    #[test]
    fn same_id_v1_is_removed_only_after_v2_commits() {
        let tmp = TempDir::new("v1-replaced-on-commit");
        let dir = tmp.path();
        let owner = 31u64;
        let tokens: Vec<u32> = (1..=16).collect();
        let mut archive = Archive::open(config(dir)).unwrap();
        let v1 = save(&mut archive, owner, &tokens);
        let v1_file = v1.file.clone();
        assert!(v1_file.exists());

        let mut pending = archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
        assert!(pending.replaced_v1.is_some());
        assert!(v1_file.exists(), "the old file must survive until the commit");
        let mut parent = pending.parent().map(str::to_string);
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(archive.put_segment(&mut pending, parent.as_deref(), chunk, &payload).unwrap());
        }
        archive.put_state(&mut pending, &tokens, b"recurrent").unwrap();
        let v2 = archive.finish_segmented(&mut pending).unwrap();
        assert_eq!(v2.id, v1.id);
        assert_eq!(v2.format, 2);
        assert!(pending.finished && pending.replaced_v1.is_none());
        assert!(!v1_file.exists(), "the committed v2 replaces the old v1 file");
        assert!(v2.state_file.as_ref().unwrap().exists());
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.entries[&v2.id].format, 2);
        drop(archive);

        let archive = Archive::open(config(dir)).unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert_eq!(archive.entries[&v2.id].format, 2);
        assert!(!v1_file.exists());
    }

    /// The deferred v1 row stays indexed, so a concurrent compaction/DELETE/GC keeps it in `manifest.json` and a
    /// reopen still finds it after a failed v2 save. The same holds when the writer never reaches `abort_segmented`.
    #[test]
    fn prior_v1_survives_failed_v2_across_concurrent_compaction_and_reopen() {
        // Case 1: a normal DELETE of another entry compacts the manifest while the v2 save is pending, then the
        // v2 commit fails at the journal and the archive is reopened.
        {
            let tmp = TempDir::new("v1-concurrent-compaction");
            let dir = tmp.path();
            let owner = 41u64;
            let tokens: Vec<u32> = (1..=48).collect();
            let others: Vec<u32> = (500..=512).collect();
            let mut archive = Archive::open(config(dir)).unwrap();
            let v1 = save(&mut archive, owner, &tokens);
            let other = save(&mut archive, owner + 1, &others);
            let v1_file = v1.file.clone();
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            let mut pending =
                archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
            assert!(archive.entries.contains_key(&v1.id), "the deferred row must stay indexed");
            assert_eq!(pending.replaced_v1.as_ref().unwrap().id, v1.id);

            assert_eq!(archive.delete(&other.id).unwrap(), other.bytes);
            let manifest = manifest_json(dir);
            assert!(
                manifest["entries"].as_array().unwrap().iter().any(|row| {
                    row.get("id").and_then(|v| v.as_str()) == Some(v1.id.as_str())
                }),
                "the deferred v1 row must survive a concurrent compaction"
            );

            let mut parent = pending.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut pending, parent.as_deref(), chunk, &payload).unwrap());
            }
            archive.put_state(&mut pending, &tokens, b"recurrent").unwrap();
            let _ = fs::remove_file(dir.join(JOURNAL));
            fs::create_dir(dir.join(JOURNAL)).unwrap();
            let err = archive.finish_segmented(&mut pending).unwrap_err();
            assert!(format!("{err:#}").contains(JOURNAL), "unexpected: {err:#}");
            fs::remove_dir(dir.join(JOURNAL)).unwrap();
            assert!(archive.entries.contains_key(&v1.id));
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.lookup(owner, &tokens, tokens.len(), FP, 128).unwrap().unwrap().id, v1.id);
            assert!(archive.entry_data_present(&archive.entries[&v1.id]).unwrap());
            assert!(v1_file.exists());
            assert_eq!(archive.gc().unwrap().evicted, 0);
            assert!(v1_file.exists(), "the prior checkpoint must survive GC after reopen");
        }

        // Case 2: a pending save is abandoned without abort (as a writer-thread panic would leave it) after a GC
        // compaction. The row is still indexed, so a reopen must find the checkpoint.
        {
            let tmp = TempDir::new("v1-panic-no-abort");
            let dir = tmp.path();
            let owner = 42u64;
            let tokens: Vec<u32> = (600..=648).collect();
            let mut archive = Archive::open(config(dir)).unwrap();
            let v1 = save(&mut archive, owner, &tokens);
            let v1_file = v1.file.clone();
            let mut pending =
                archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
            let mut parent = pending.parent().map(str::to_string);
            for chunk in tokens.chunks(4) {
                let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                parent = Some(archive.put_segment(&mut pending, parent.as_deref(), chunk, &payload).unwrap());
            }
            archive.put_state(&mut pending, &tokens, b"recurrent").unwrap();
            archive.gc().unwrap();
            assert!(
                manifest_json(dir)["entries"].as_array().unwrap().iter().any(|row| {
                    row.get("id").and_then(|v| v.as_str()) == Some(v1.id.as_str())
                }),
                "a GC compaction must keep the deferred row"
            );
            drop(pending); // no abort_segmented: the writer panic path
            drop(archive);

            let mut archive = Archive::open(config(dir)).unwrap();
            assert_eq!(archive.lookup(owner, &tokens, tokens.len(), FP, 128).unwrap().unwrap().id, v1.id);
            assert!(archive.entry_data_present(&archive.entries[&v1.id]).unwrap());
            assert!(v1_file.exists());
            assert_eq!(archive.gc().unwrap().evicted, 0);
        }
    }

    /// After a typed conflict and abort, `checkpoint_slot_v1` reuses the restored prior v1 entry (`Existing`).
    /// That is correct, not stale data: the entry has the same fingerprint, owner, token history and scope, so it
    /// is a usable format-1 checkpoint for exactly that history. The collision is a byte-level KV difference from
    /// nondeterministic recomputation, not a different conversation state.
    #[test]
    fn typed_conflict_fallback_reuses_the_restored_prior_v1() {
        let tmp = TempDir::new("conflict-reuses-v1");
        let dir = tmp.path();
        let owner = 51u64;
        let tokens: Vec<u32> = (1..=8).collect();
        let mut archive = Archive::open(config(dir)).unwrap();
        let v1 = save(&mut archive, owner, &tokens);
        let v1_file = v1.file.clone();
        // A scoped v2 entry seeds segments under the same content-addressed ids.
        v2_entry_conv(&mut archive, owner, Some("seed"), &tokens, "segmented");

        let mut pending = archive.begin_segmented_conv(&tokens, owner, None, FP, 0, "checkpoint").unwrap();
        let mut parent = pending.parent().map(str::to_string);
        let first = &tokens[..4];
        let matching: Vec<u8> = first.iter().flat_map(|t| t.to_le_bytes()).collect();
        parent = Some(archive.put_segment(&mut pending, parent.as_deref(), first, &matching).unwrap());
        let second = &tokens[4..8];
        let different: Vec<u8> = second.iter().flat_map(|t| t.wrapping_add(50).to_le_bytes()).collect();
        let err = archive
            .put_segment(&mut pending, parent.as_deref(), second, &different)
            .unwrap_err();
        assert!(slot_segments::is_segment_conflict(&err), "unexpected: {err:#}");
        archive.abort_segmented(&mut pending);
        assert!(archive.entries.contains_key(&v1.id));

        match archive.prepare_save_conv(owner, None, &tokens, FP, "checkpoint").unwrap() {
            SaveSlot::Existing(existing) => {
                assert_eq!(existing.id, v1.id);
                assert_eq!(existing.format, 1);
                assert_eq!(read_entry_tokens(&existing).unwrap(), tokens);
                assert!(existing.file.exists());
                assert_eq!(existing.file, v1_file);
            }
            SaveSlot::New { .. } => panic!("the restored prior v1 must be reused by the fallback"),
        }
    }

    /// The spill-side reservation never evicts archive rows: without proven global/per-owner headroom it is
    /// declined, and a normal save accounts for reserved bytes without touching the reserved entry.
    #[test]
    fn spill_reservation_declines_without_eviction_and_accounts_competitors() {
        let tmp = TempDir::new("spill-reserve");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let existing_tokens: Vec<u32> = (1..=16).collect();
        let existing = v2_entry_conv(&mut archive, 3, Some("existing"), &existing_tokens, "checkpoint");
        assert!(archive.set_pinned(&existing.id, true).is_ok());
        let used = archive.used_bytes();
        archive.cfg.budget_bytes = RESERVE_BYTES + used + 1_500;
        let spill_tokens: Vec<u32> = (100..=116).collect();
        let res = archive.reserve_spill(&spill_tokens, 7, Some("spill"), FP, 0, 1_000).unwrap();
        assert_eq!(res.bytes, 1_000);
        assert_eq!(archive.spill_reservations.get(&res.id).map(|r| r.bytes), Some(1_000));
        let evictions = archive.stats().evictions;
        // Headroom left after the 1,000-byte reservation is 500 bytes. A 400-byte normal save fits; a 600-byte
        // save cannot fit without evicting (the only existing row is pinned), so it is refused with no eviction.
        archive.reserve_budget("small-normal", 3, 400, FP, false).unwrap();
        assert!(archive.reserve_budget("large-normal", 3, 600, FP, false).is_err());
        assert_eq!(archive.stats().evictions, evictions, "no eviction for a failed budget check");
        assert!(archive.entries.contains_key(&existing.id), "existing row untouched");
        // A second spill reservation beyond the remaining 500 bytes is declined without eviction.
        assert!(archive.reserve_spill(&(200..=216).collect::<Vec<_>>(), 7, None, FP, 0, 600).is_err());
        assert_eq!(archive.stats().evictions, evictions);
        // Releasing the reservation returns the headroom.
        assert!(archive.release_spill(&res.id));
        assert!(!archive.release_spill(&res.id), "release is idempotent");
        archive.reserve_budget("large-after-release", 3, 1_100, FP, false).unwrap();
    }

    /// A spill with no archive headroom is declined synchronously: no writer starts, no entry or segment is
    /// created and existing rows are not evicted.
    #[test]
    fn async_spill_without_budget_declines_without_evicting() {
        let tmp = TempDir::new("spill-nobudget");
        let dir = tmp.path();
        let mut archive = Archive::open(config(dir)).unwrap();
        let existing_tokens: Vec<u32> = (1..=16).collect();
        let existing = v2_entry_conv(&mut archive, 3, Some("existing"), &existing_tokens, "checkpoint");
        let used = archive.used_bytes();
        archive.cfg.budget_bytes = RESERVE_BYTES + used + 500;
        let archive = Arc::new(Mutex::new(archive));
        let tokens: Vec<u32> = (100..=116).collect();
        let err = start_async_segmented_spill_save(
            archive.clone(), 7, Some("spill"), "spill", &tokens, FP, 0, 1_024,
        ).err().expect("no headroom must decline the spill");
        assert!(format!("{err:#}").contains("headroom"), "{err:#}");
        let a = archive.lock().unwrap();
        assert_eq!(a.list(None, 0).len(), 1, "existing entry only");
        assert_eq!(a.list(None, 0)[0].id, existing.id);
        assert_eq!(a.stats().evictions, 0, "no eviction attempted");
        assert!(a.spill_reservations.is_empty(), "failed reserve leaves no reservation");
    }

    /// An aborted or never-begun spill releases its reservation, removes its state file and releases every segment
    /// reference: no logical entry and no ref leak remain.
    #[test]
    fn aborted_spill_releases_reservation_state_and_segment_refs() {
        let tmp = TempDir::new("spill-abort");
        let dir = tmp.path();
        let archive = Arc::new(Mutex::new(Archive::open(config(dir)).unwrap()));
        let tokens: Vec<u32> = (400..=415).collect();
        let expected_id = id_for_conv(FP, 7, tokens.len(), prefix_hash(&tokens), Some("spill"));
        // Abort after one segment was accepted.
        let (mut sink, writer) = start_async_segmented_spill_save(
            archive.clone(), 7, Some("spill"), "spill", &tokens, FP, 0, 8_192,
        ).unwrap();
        sink.begin(&tokens, 7, FP, 0).unwrap();
        let first = &tokens[..4];
        let payload: Vec<u8> = first.iter().flat_map(|t| t.to_le_bytes()).collect();
        let seg_id = sink.put(None, first, &payload).unwrap();
        assert_eq!(seg_id, slot_segments::segment_id(FP, None, first));
        drop(sink);
        assert!(writer.join().is_err(), "an unfinished spill must not commit");
        let mut a = archive.lock().unwrap();
        assert!(a.list(None, 0).is_empty(), "no durable entry");
        assert!(a.spill_reservations.is_empty(), "reservation released on abort");
        assert!(!a.release_spill(&expected_id), "reservation was already released");
        assert!(a.segments.segment(&seg_id).is_none(), "segment ref released and file removed");
        assert!(find_temp_files(dir).is_empty(), "abort leaked temp files: {:?}", find_temp_files(dir));
        drop(a);

        // Dropping a sink before begin aborts the waiting writer and releases its reservation too.
        let (sink, writer) = start_async_segmented_spill_save(
            archive.clone(), 7, Some("spill"), "spill", &tokens, FP, 0, 8_192,
        ).unwrap();
        drop(sink);
        assert!(writer.join().is_err());
        let a = archive.lock().unwrap();
        assert!(a.spill_reservations.is_empty(), "pre-begin drop released the reservation");
        assert!(a.list(None, 0).is_empty());
    }

    fn find_temp_files(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            for item in fs::read_dir(dir).unwrap() {
                let path = item.unwrap().path();
                if path.is_dir() { walk(&path, out); }
                else if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".tmp")) {
                    out.push(path);
                }
            }
        }
        walk(dir, &mut out);
        out
    }

    /// A reusable spill commits without evicting an existing row even when only the reserved headroom fits, and
    /// its reservation is released on commit. GC/delete protect the reserved id while the spill is in flight.
    #[test]
    fn spill_reservation_commit_does_not_evict_and_protects_reserved_id() {
        let tmp = TempDir::new("spill-commit");
        let dir = tmp.path();
        let tokens: Vec<u32> = (500..=515).collect();
        let mut archive = Archive::open(config(dir)).unwrap();
        let existing_tokens: Vec<u32> = (1..=16).collect();
        let existing = v2_entry_conv(&mut archive, 3, Some("existing"), &existing_tokens, "checkpoint");
        let used = archive.used_bytes();
        // Only the reserved upper bound fits beside the existing row; a commit that ignored the reservation would
        // have to evict it.
        let reserved = 8_192u64;
        archive.cfg.budget_bytes = RESERVE_BYTES + used + reserved + 32;
        let archive = Arc::new(Mutex::new(archive));
        let (mut sink, writer) = start_async_segmented_spill_save(
            archive.clone(), 7, Some("spill"), "spill", &tokens, FP, 0, reserved,
        ).unwrap();
        sink.begin(&tokens, 7, FP, 0).unwrap();
        let mut parent = None;
        for chunk in tokens.chunks(4) {
            let payload: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            parent = Some(sink.put(parent.as_deref(), chunk, &payload).unwrap());
        }
        sink.state(&tokens, b"spill-state").unwrap();
        sink.finish().unwrap();
        let entry = writer.join().unwrap();
        let mut a = archive.lock().unwrap();
        assert_eq!(a.list(None, 0).len(), 2, "existing row retained beside the new spill entry");
        assert!(a.entries.contains_key(&existing.id));
        assert_eq!(a.stats().evictions, 0);
        assert!(a.spill_reservations.is_empty(), "commit released the reservation");
        assert!(a.lookup_leased_conv(7, Some("spill"), &tokens, tokens.len(), FP, 4096).unwrap().is_some());
        drop(a);

        // Reusable existing entry: a 0-byte reservation protects it from delete and GC until released.
        let mut a = archive.lock().unwrap();
        a.set_pinned(&entry.id, true).unwrap();
        let res = a.reserve_spill(&existing_tokens, 3, Some("existing"), FP, 0, 0).unwrap();
        assert_eq!((res.bytes, res.id.as_str()), (0, existing.id.as_str()));
        assert!(a.delete(&existing.id).is_err(), "delete refuses a reserved id");
        let e = match a.begin_segmented_conv(&existing_tokens, 3, Some("existing"), FP, 0, "checkpoint") {
            Ok(_) => panic!("a competing save must refuse a reserved id"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("spill reservation"), "competing save refuses a reserved id: {e}");
        a.cfg.budget_bytes = RESERVE_BYTES; // over target: GC would evict the unpinned existing row
        let report = a.gc().unwrap();
        assert_eq!(report.evicted, 0, "GC must not evict a reserved entry");
        assert!(a.entries.contains_key(&existing.id));
        assert!(a.release_spill(&res.id));
        let report = a.gc().unwrap();
        assert!(report.evicted >= 1, "after release GC evicts normally: {report:?}");
        assert!(!a.entries.contains_key(&existing.id));
        let _ = entry;
    }
}
