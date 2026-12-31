//! `STRATASLOT` v1 save/restore for one slot (see `docs/SLOT-SAVE.md`).
//!
//! The state is streamed in bounded chunks: a 1M-token q8 slot is about 10.9 GB and must never be held in host
//! RAM. The file framing lives in `crate::slot_file`; this module knows the `GpuModel` buffers and the fingerprint.
//!
//! Wave 1 of the async pipeline lives here too: [`GpuModel::save_slot_to`] and [`GpuModel::restore_slot_from`] split
//! the format from the file handling, and [`GpuModel::save_slot_file_async`] / [`GpuModel::restore_slot_file_async`]
//! move the disk I/O to a writer/reader thread through a bounded channel. The model thread still performs every
//! GPU→host and host→GPU copy; only `write`/`fsync`/`rename` (save) and `read` (restore) leave it.

use super::{Buf, GpuModel, Mixer, Scope};
use crate::slot_file::{self, SlotHeader};
use anyhow::{bail, ensure, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Bytes copied between the GPU and the host in one `get`/`put`, and the payload of one channel chunk.
const CHUNK: usize = 64 << 20;

/// Depth of the async save ring (4 × 64 MB of staged bytes, see `docs/SLOT-ARCHIVE-PHASE2.md` §5.3).
const RING: usize = 4;

/// One bounded GPU↔host copy: part index, buffer, byte offset, byte length. `len` is at most [`CHUNK`].
type CopyPlan = (usize, Buf, usize, usize);

/// The live recurrent state of one model part, captured into host memory for a checkpoint.
///
/// `bufs` is in the file order of [`GpuModel::slot`] / [`GpuModel::slot_file_recurrent_lengths`]: the DeltaNet
/// conv/scan pairs per layer, then the MTP draft row, the PLE ring and the QSA ring. `ple_prev` is the live PLE
/// pair of the part (the header/frame field `saved_ple_prev` used to hold after `save_state`).
struct PartCapture {
    ple_prev: [i64; 2],
    bufs: Vec<Vec<u8>>,
}

impl PartCapture {
    /// The captured buffer lengths, in file order.
    fn lengths(&self) -> Vec<u64> { self.bufs.iter().map(|b| b.len() as u64).collect() }
}

/// The `index`-th live DeltaNet buffer of `p` (conv then scan state, layer by layer), the order and pairing of
/// [`GpuModel::slot`]. `p.cur` is the slot `capture_recurrent` selected.
fn delta_buffer<'p>(p: &'p GpuModel<'_>, index: usize) -> Result<&'p Buf> {
    let mut i = 0usize;
    for l in &p.layers {
        if let Mixer::Delta { conv, s, .. } = &l.mixer {
            for b in [&conv[p.cur], &s[p.cur]] {
                if i == index { return Ok(b); }
                i += 1;
            }
        }
    }
    bail!("recurrent capture: the model has {i} DeltaNet buffers, asked for {index}")
}

/// Split `len` bytes of `buf` into at most-[`CHUNK`] copy steps, attributed to `part` and starting at `offset`.
///
/// This is the unit the resumable `_with` variants yield on: after every entry of the resulting plan the callback
/// runs, so the longest stretch without a scheduler turn is one 64 MiB copy (plus the caller's own framing).
fn push_copy_chunks(plan: &mut Vec<CopyPlan>, part: usize, buf: &Buf, offset: usize, len: usize) {
    let mut done = 0;
    while done < len {
        let n = (len - done).min(CHUNK);
        plan.push((part, Buf::clone(buf), offset + done, n));
        done += n;
    }
}

/// The bounded copy plan of one already-validated v1 frame, starting at offset 0. Both the recurrent frames and
/// the KV frames in [`GpuModel::install_slot_stream`] go through this helper, so the v1 restore and the CPU-only
/// unit tests exercise the same copy cadence as the production path.
fn plan_v1_frame(part: usize, buf: &Buf, len: usize) -> Vec<CopyPlan> {
    let mut plan = Vec::new();
    push_copy_chunks(&mut plan, part, buf, 0, len);
    plan
}

/// The target of one bounded restore copy plan. `GpuModel` puts into device memory and runs `between`; the
/// unit tests use an in-memory target so the exact v1 copy cadence is observable without a GPU.
trait CopyTarget {
    fn put_copy(&mut self, part: usize, buf: &Buf, offset: usize, bytes: &[u8]) -> Result<()>;
    fn after_copy(&mut self) -> Result<()>;
}

struct GpuCopyTarget<'a, 'm, F> {
    model: &'a mut GpuModel<'m>,
    slot: usize,
    between: &'a mut F,
}

impl<'a, 'm, F> CopyTarget for GpuCopyTarget<'a, 'm, F>
where
    F: FnMut(&mut GpuModel<'_>) -> Result<()>,
{
    fn put_copy(&mut self, part: usize, buf: &Buf, offset: usize, bytes: &[u8]) -> Result<()> {
        self.model.use_slot(self.slot);
        self.model.part_ref(part)?.put(bytes, buf, offset)
    }

    fn after_copy(&mut self) -> Result<()> {
        if let Err(e) = (self.between)(self.model) {
            self.model.use_slot(self.slot);
            Err(e)
        } else {
            Ok(())
        }
    }
}

/// Read a restore plan from `inp` through `target`, yielding after each completed chunk. A short read or a
/// read error leaves the incomplete chunk unput and unyielded; the caller's reset path clears partial state.
fn execute_copy_plan<R: Read, T: CopyTarget + ?Sized>(
    plan: &[CopyPlan],
    inp: &mut R,
    target: &mut T,
) -> Result<()> {
    for &(part, ref b, offset, len) in plan {
        let mut v = vec![0u8; len];
        inp.read_exact(&mut v)?;
        target.put_copy(part, b, offset, &v)?;
        target.after_copy()?;
    }
    Ok(())
}

/// The no-op interleaving point used by the existing public API: `save_slot_to`, `restore_slot_from` and the
/// segmented variants keep their old behaviour by passing this for `between`.
fn no_yield(_: &mut GpuModel<'_>) -> Result<()> { Ok(()) }

/// One step of a `STRATASLOT` save: a framing write, a bounded GPU→host copy or one captured recurrent buffer. The
/// frame and its data must stay interleaved exactly as the v1 format defines (`len`, bytes, `len`, bytes, ...).
enum SlotWriteStep {
    Frame(Vec<u8>),
    Copy(CopyPlan),
    /// A recurrent buffer already copied to host memory by [`GpuModel::capture_recurrent`].
    Bytes(Vec<u8>),
    /// The scheduler turn after a part, where the old writer's per-buffer `write_copies` used to yield.
    Yield,
}

/// The recurrent and KV buffers of one model part, as the v1 framing describes them.
#[derive(Clone, Debug)]
struct SlotPartLayout {
    /// Recurrent/DeltaNet/MTP/PLE/QSA buffer lengths, in file order.
    recurrent: Vec<u64>,
    /// KV bytes per position (row size) per buffer, in file order. The live buffer may be smaller than the file:
    /// a valid restore grows the target after the preflight, and `n_tokens <= ctx` is the only size bound here.
    kv_rows: Vec<u64>,
}

/// The per-part buffer layout a `STRATASLOT` v1 stream must match.
#[derive(Clone, Debug)]
struct SlotFileLayout {
    parts: Vec<SlotPartLayout>,
}

/// Seek over a framed payload without allocating it. A seek says nothing about whether the bytes exist; the footer
/// read that follows fails on a truncated file, so this stays O(frames) instead of O(file).
fn skip_slot_payload<R: Seek>(inp: &mut R, len: u64) -> Result<()> {
    if len == 0 { return Ok(()); }
    let n = i64::try_from(len).context("slot file frame is too large to seek")?;
    inp.seek(SeekFrom::Current(n)).context("skipping slot file payload")?;
    Ok(())
}

/// Validate the complete framing of a v1 slot stream against the model layout, without touching the model.
///
/// `inp` must already be positioned after the header/token list (the caller reads them with
/// [`slot_file::read_header`]). The walker reads every length, seeks over every payload, checks the footer against
/// the offset at which it starts and requires the stream to end exactly there, so trailing bytes are rejected.
/// It mirrors the install loop in [`GpuModel::install_slot_stream`].
fn validate_slot_stream<R: Read + Seek>(
    inp: &mut R,
    header: &SlotHeader,
    n_tokens: usize,
    layout: &SlotFileLayout,
) -> Result<()> {
    ensure!(header.n_tokens as usize == n_tokens, "slot file token count mismatch");
    ensure!(
        header.n_parts as usize == layout.parts.len(),
        "slot file has {} parts, this model has {}",
        header.n_parts,
        layout.parts.len()
    );

    for part in &layout.parts {
        // The PLE pair is opaque.
        let _ = slot_file::read_u64(inp)?;
        let _ = slot_file::read_u64(inp)?;

        let n_slot = slot_file::read_u32(inp)? as usize;
        ensure!(
            n_slot == part.recurrent.len(),
            "slot file has {n_slot} recurrent buffers, this model has {}",
            part.recurrent.len()
        );
        for &expected in &part.recurrent {
            let len = slot_file::read_u64(inp)?;
            ensure!(
                len == expected,
                "slot file recurrent buffer {len} bytes, this model has {expected}"
            );
            skip_slot_payload(inp, len)?;
        }

        let n_kv = slot_file::read_u32(inp)? as usize;
        ensure!(
            n_kv == part.kv_rows.len(),
            "slot file has {n_kv} KV buffers, this model has {}",
            part.kv_rows.len()
        );
        for &expected in &part.kv_rows {
            let row = slot_file::read_u64(inp)?;
            ensure!(
                row == expected,
                "slot file KV row is {row} bytes, this model has {expected}"
            );
            let bytes = row.checked_mul(n_tokens as u64).context("slot file KV size overflow")?;
            // Do not compare `bytes` with the live buffer length: `prepare_segmented_restore` grows the target
            // after this preflight, and `n_tokens <= ctx` is already enforced by the caller. The install pass
            // checks the grown buffers as it copies.
            skip_slot_payload(inp, bytes)?;
        }
    }

    let payload = inp.stream_position().context("locating the slot file footer")?;
    slot_file::read_footer(inp, payload)?;
    let end = inp.stream_position().context("locating the end of the slot file")?;
    let file_len = inp.seek(SeekFrom::End(0)).context("measuring the slot file")?;
    ensure!(
        end == file_len,
        "slot file has {} trailing bytes after the footer",
        file_len.saturating_sub(end)
    );
    Ok(())
}

/// Magic of a segmented K/V payload (`STRKVSEG`), see [`GpuModel::save_kv_segment`].
const KV_SEGMENT_MAGIC: [u8; 8] = *b"STRKVSEG";
/// Magic of a segmented recurrent/DeltaNet/MTP/PLE/QSA payload (`STRRSEG`), see
/// [`GpuModel::save_recurrent_to`].
const RECURRENT_SEGMENT_MAGIC: [u8; 7] = *b"STRRSEG";
/// Version of both segmented payloads understood by this module.
const SEGMENT_VERSION: u32 = 1;
/// Sanity bound on the number of model parts in a segmented payload. A split model has a handful; the bound is
/// only there so a corrupt header cannot make the reader allocate an arbitrary vector.
const MAX_SEGMENT_PARTS: usize = 256;
/// Sanity bound on the number of buffers in one part (KV pairs, DeltaNet pairs, MTP/PLE/QSA copies).
const MAX_SEGMENT_BUFFERS: usize = 4096;
/// Sanity bound on one buffer or KV row. 16 GiB is far above any per-layer buffer but keeps length arithmetic from
/// accepting an impossible value before it is compared with the model layout.
const MAX_SEGMENT_BUFFER_LEN: u64 = 1 << 34;

/// Restores the request owner when `save_slot_file_as` finishes or unwinds. The owner field is the caller's
/// request identity; only the saved state and header carry the explicit conversation owner.
struct OwnerGuard<'m, 'a> {
    model: &'m mut GpuModel<'a>,
    prev: u64,
}
impl Drop for OwnerGuard<'_, '_> {
    fn drop(&mut self) { self.model.owner = self.prev; }
}

/// Restores the caller's current slot when a segmented save/restore finishes or unwinds. Selecting another slot is
/// safe: `use_slot` swaps the whole per-slot state, so the caller finds its cursor where it left it.
struct SlotGuard<'m, 'a> {
    model: &'m mut GpuModel<'a>,
    prev: usize,
}
impl Drop for SlotGuard<'_, '_> {
    fn drop(&mut self) { self.model.use_slot(self.prev); }
}

/// A source of the pieces of a v2 segmented restore, independent of the archive and the filesystem.
///
/// The archive reader thread implements this over a bounded channel ([`crate::slot_archive::ChannelSegmentSource`]),
/// but the model bridge only sees validated payloads. [`SegmentSource::next`] returns the ordered KV segments as
/// `(start, end, STRKVSEG payload)`; `None` ends the segment stream. [`SegmentSource::state`] then returns the
/// `STRRSEG` recurrent snapshot. An error from either method aborts the restore and clears the target slot.
pub trait SegmentSource {
    /// The next KV segment of the history, or `None` after the last one.
    fn next(&mut self) -> Result<Option<(usize, usize, Vec<u8>)>>;
    /// The recurrent/DeltaNet/MTP/PLE/QSA snapshot (`STRRSEG` payload) for the slot.
    fn state(&mut self) -> Result<Vec<u8>>;
}

/// Tokens per content-addressed KV segment. This mirrors `crate::slot_archive::SEGMENT_TOKENS`; the GPU core does
/// not depend on the archive module, so the constant is repeated here. [`GpuModel::save_segmented_to`] is the only
/// place that uses it.
const SEGMENT_TOKENS: usize = 1024;

/// Receives the pieces of a segmented v2 save while the model thread still owns the GPU copies.
///
/// The trait deliberately knows nothing about files, archives or manifests: an implementation may collect the
/// pieces in memory (tests), or hand them to a writer thread over a bounded channel (`slot_archive`). `begin` is
/// called once before the first segment, `put` once per 1024-token KV range in history order, `state` once with the
/// recurrent/DeltaNet/MTP/PLE/QSA snapshot, and `finish` once last.
///
/// `put` returns the content id of the segment it accepted; the next call passes that id as `parent`, so the chain
/// is built exactly as the synchronous archive path builds it. The payload bytes are opaque
/// (`STRKVSEG`/`STRRSEG` v1); the sink must not interpret them.
///
/// A sink may block (for example on a bounded channel). The model thread keeps doing the GPU→host copies; the sink
/// is responsible for moving the bytes to disk. An implementation must not make the model thread hold an archive
/// lock: the writer thread owns that lock.
pub trait SegmentSink {
    /// Start a save of `tokens` for `owner`. `fingerprint` is the model/KV fingerprint and `rope_offset` the
    /// slot's M-RoPE offset, both captured before the first copy.
    fn begin(&mut self, tokens: &[u32], owner: u64, fingerprint: u64, rope_offset: i32) -> Result<()>;
    /// Accept one KV segment payload. `parent` is the previous segment id (the chain root uses `None`); returns
    /// this segment's id.
    fn put(&mut self, parent: Option<&str>, tokens: &[u32], payload: &[u8]) -> Result<String>;
    /// Accept the entry's recurrent snapshot payload. `tokens` is the full history, not a segment range.
    fn state(&mut self, tokens: &[u32], payload: &[u8]) -> Result<()>;
    /// Finish the save. Implementations that own a writer thread must report a commit failure here; the entry is
    /// only durable once this returns `Ok`. The save never changes the slot's prompt-cache snapshot or its marker.
    fn finish(&mut self) -> Result<()>;
}

/// A writer that counts the bytes it passes through (the footer stores the payload length).
struct Count<W> { w: W, n: u64 }
impl<W> Count<W> {
    fn new(w: W) -> Self { Self { w, n: 0 } }
    fn count(&self) -> u64 { self.n }
}
impl<W: Write> Write for Count<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.w.write(b)?;
        self.n += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> { self.w.flush() }
}
impl<R: Read> Read for Count<R> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = self.w.read(b)?;
        self.n += n as u64;
        Ok(n)
    }
}

// ---------------------------------------------------------------------------------------------------------
// Segmented payloads
// ---------------------------------------------------------------------------------------------------------
//
// The archive v2 dedup stores one opaque payload per KV segment and one per entry's fixed recurrent state. They
// are deliberately small, self-delimiting streams (no file path, temp file, footer or fingerprint: the entry
// header and the segment id carry those). All integers are little-endian, like the `STRATASLOT` format.
//
// `STRKVSEG` v1 for the K/V rows of `[start, end)`:
//
// ```text
// magic[8] = "STRKVSEG"
// version: u32 = 1
// start: u64
// end: u64                       (start < end)
// n_parts: u32
// per part:
//     n_buffers: u32
//     per buffer: row_bytes: u64
// then the bytes of every part/buffer in the same order, each buffer `row_bytes * (end - start)` long.
// ```
//
// `STRRSEG` v1 for the recurrent state of one slot:
//
// ```text
// magic[7] = "STRRSEG"
// version: u32 = 1
// ple_prev[0]: u64 (i64 bits), ple_prev[1]: u64
// n_parts: u32
// per part:
//     n_slot: u32
//     per saved buffer: len: u64, then `len` bytes
// ```
//
// `n_parts` and `n_buffers` are validated against the model before any GPU copy; a corrupt count, an empty range
// or a payload length overflow is rejected up front. The model/layout fingerprint is not in these payloads: the
// caller (the archive entry) owns that check, because a segment may be shared by several entries of one model.

/// Parsed `STRKVSEG` header: the range, one row-size vector per part, and the computed payload length.
#[derive(Debug, PartialEq, Eq)]
struct KvSegmentHeader {
    start: u64,
    end: u64,
    parts: Vec<Vec<u64>>,
    payload_len: u64,
}

/// The bytes of all KV rows of a segment, checked for overflow.
fn kv_segment_payload_len(start: u64, end: u64, parts: &[Vec<u64>]) -> Result<u64> {
    let rows = end.checked_sub(start).context("KV segment range underflow")?;
    ensure!(rows > 0, "KV segment range [{start}, {end}) is empty or reversed");
    let mut total = 0u64;
    for &row in parts.iter().flatten() {
        let bytes = row
            .checked_mul(rows)
            .context("KV segment payload length overflow")?;
        total = total
            .checked_add(bytes)
            .context("KV segment payload length overflow")?;
    }
    Ok(total)
}

/// Write a `STRKVSEG` v1 header and return the payload length it describes.
fn write_kv_segment_header<W: Write>(out: &mut W, start: u64, end: u64, parts: &[Vec<u64>]) -> Result<u64> {
    ensure!(
        (1..=MAX_SEGMENT_PARTS).contains(&parts.len()),
        "KV segment has {} parts, the range is 1..={MAX_SEGMENT_PARTS}",
        parts.len()
    );
    let payload_len = kv_segment_payload_len(start, end, parts)?;
    out.write_all(&KV_SEGMENT_MAGIC).context("writing the KV segment magic")?;
    slot_file::write_u32(out, SEGMENT_VERSION)?;
    slot_file::write_u64(out, start)?;
    slot_file::write_u64(out, end)?;
    slot_file::write_u32(out, parts.len() as u32)?;
    for part in parts {
        ensure!(
            part.len() <= MAX_SEGMENT_BUFFERS,
            "KV segment part has {} buffers, the limit is {MAX_SEGMENT_BUFFERS}",
            part.len()
        );
        slot_file::write_u32(out, part.len() as u32)?;
        for &row in part {
            ensure!(row > 0, "KV segment row is empty");
            ensure!(
                row <= MAX_SEGMENT_BUFFER_LEN,
                "KV segment row of {row} bytes exceeds the {MAX_SEGMENT_BUFFER_LEN}-byte limit"
            );
            slot_file::write_u64(out, row)?;
        }
    }
    Ok(payload_len)
}

/// Read and validate a `STRKVSEG` v1 header, including its counts and its computed payload length.
fn read_kv_segment_header<R: Read>(inp: &mut R) -> Result<KvSegmentHeader> {
    let mut magic = [0u8; 8];
    inp.read_exact(&mut magic).context("reading the KV segment magic")?;
    ensure!(
        magic == KV_SEGMENT_MAGIC,
        "bad KV segment magic {magic:02x?}, expected {KV_SEGMENT_MAGIC:02x?}"
    );
    let version = slot_file::read_u32(inp).context("reading the KV segment version")?;
    ensure!(
        version == SEGMENT_VERSION,
        "unsupported KV segment version {version}, expected {SEGMENT_VERSION}"
    );
    let start = slot_file::read_u64(inp).context("reading the KV segment start")?;
    let end = slot_file::read_u64(inp).context("reading the KV segment end")?;
    ensure!(
        start < end,
        "KV segment range [{start}, {end}) is empty or reversed"
    );
    let n_parts = slot_file::read_u32(inp).context("reading the KV segment part count")? as usize;
    ensure!(
        (1..=MAX_SEGMENT_PARTS).contains(&n_parts),
        "KV segment has {n_parts} parts, the range is 1..={MAX_SEGMENT_PARTS}"
    );
    let mut parts = Vec::with_capacity(n_parts);
    for part_index in 0..n_parts {
        let n_buffers = slot_file::read_u32(inp)
            .with_context(|| format!("reading the KV buffer count of part {part_index}"))?
            as usize;
        ensure!(
            n_buffers <= MAX_SEGMENT_BUFFERS,
            "KV segment part {part_index} has {n_buffers} buffers, the limit is {MAX_SEGMENT_BUFFERS}"
        );
        let mut rows = Vec::with_capacity(n_buffers);
        for buffer_index in 0..n_buffers {
            let row = slot_file::read_u64(inp).with_context(|| {
                format!("reading the row size of part {part_index} buffer {buffer_index}")
            })?;
            ensure!(
                row > 0,
                "KV segment part {part_index} buffer {buffer_index} has a zero row size"
            );
            ensure!(
                row <= MAX_SEGMENT_BUFFER_LEN,
                "KV segment row of {row} bytes exceeds the {MAX_SEGMENT_BUFFER_LEN}-byte limit"
            );
            rows.push(row);
        }
        parts.push(rows);
    }
    let payload_len = kv_segment_payload_len(start, end, &parts)?;
    Ok(KvSegmentHeader { start, end, parts, payload_len })
}

/// Validate the shape of a parked state for the existing v2 `STRKVSEG`/`STRRSEG` encodings without copying.
fn validate_parked_spill(job: &super::ParkedSpillJob) -> Result<()> {
    let n = job.ids.len();
    ensure!(n > 0, "parked spill has no tokens");
    ensure!(n <= (1usize << 24), "parked spill has {n} tokens, above the archive state limit");
    ensure!((1..=MAX_SEGMENT_PARTS).contains(&job.parts.len()),
        "parked spill has {} parts, the range is 1..={MAX_SEGMENT_PARTS}", job.parts.len());
    let Some(first) = job.parts.first() else { bail!("parked spill has no parts") };
    for (pi, part) in job.parts.iter().enumerate() {
        ensure!(part.rows == n, "parked spill part {pi} has {} rows for {n} tokens", part.rows);
        ensure!(part.ple_prev == first.ple_prev,
            "parked spill part {pi} has a different PLE token pair; the v2 state header holds one");
        ensure!(part.slot.len() <= MAX_SEGMENT_BUFFERS,
            "parked spill part {pi} has {} slot buffers, limit {MAX_SEGMENT_BUFFERS}", part.slot.len());
        ensure!(part.kv.len() <= MAX_SEGMENT_BUFFERS,
            "parked spill part {pi} has {} KV buffers, limit {MAX_SEGMENT_BUFFERS}", part.kv.len());
        for (bi, b) in part.slot.iter().enumerate() {
            ensure!((b.len() as u64) <= MAX_SEGMENT_BUFFER_LEN,
                "parked spill part {pi} slot buffer {bi} is {} bytes, above the limit", b.len());
        }
        for (bi, kv) in part.kv.iter().enumerate() {
            ensure!(!kv.is_empty() && kv.len() % n == 0,
                "parked spill part {pi} KV buffer {bi} is {} bytes for {n} rows", kv.len());
            let row = kv.len() / n;
            ensure!((row as u64) <= MAX_SEGMENT_BUFFER_LEN,
                "parked spill part {pi} KV buffer {bi} row {row} exceeds the limit");
        }
    }
    Ok(())
}

/// Encode one 1024-token KV range of the parked state as a `STRKVSEG` v1 payload without touching the GPU.
fn parked_kv_segment_payload(job: &super::ParkedSpillJob, start: usize, end: usize) -> Result<Vec<u8>> {
    let n = job.ids.len();
    ensure!(start < end && end <= n, "parked KV segment range [{start}, {end}) is outside {n} tokens");
    let rows = end - start;
    let mut parts: Vec<Vec<u64>> = Vec::with_capacity(job.parts.len());
    for part in &job.parts {
        let mut lens = Vec::with_capacity(part.kv.len());
        for kv in &part.kv {
            let row = kv.len() / n;
            ensure!(row > 0, "parked spill KV buffer has an empty row");
            lens.push(row as u64);
        }
        parts.push(lens);
    }
    let mut out = Vec::new();
    let payload_len = write_kv_segment_header(&mut out, start as u64, end as u64, &parts)?;
    let mut written = 0u64;
    for part in &job.parts {
        for kv in &part.kv {
            let row = kv.len() / n;
            let offset = row * start;
            let bytes = row * rows;
            out.extend_from_slice(&kv[offset..offset + bytes]);
            written = written.saturating_add(bytes as u64);
        }
    }
    ensure!(written == payload_len,
        "parked spill KV segment wrote {written} payload bytes, header describes {payload_len}");
    Ok(out)
}

/// Encode the parked state's recurrent snapshot as an opaque `STRRSEG` v1 payload without touching the GPU.
fn parked_recurrent_payload(job: &super::ParkedSpillJob) -> Result<Vec<u8>> {
    let first = job.parts.first().context("parked spill has no parts")?;
    let header = RecurrentSegmentHeader {
        ple_prev: first.ple_prev,
        parts: job.parts.iter().map(|p| p.slot.iter().map(|b| b.len() as u64).collect()).collect(),
    };
    let mut out = Vec::new();
    write_recurrent_segment_header(&mut out, &header)?;
    for part in &job.parts {
        for b in &part.slot {
            out.extend_from_slice(b);
        }
    }
    Ok(out)
}

/// Stream a parked prompt state into a [`SegmentSink`] as the existing v2 segmented format: 1024-token
/// `STRKVSEG` KV segments followed by one `STRRSEG` recurrent payload. Host-only: no GPU buffer is touched, so
/// the spill worker never needs the model or its backend. `cancelled` is polled between segments so a shutdown
/// cutoff aborts the writer cleanly.
pub fn write_parked_spill(
    job: &super::ParkedSpillJob,
    sink: &mut dyn SegmentSink,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    validate_parked_spill(job)?;
    if cancelled() { bail!("parked spill cancelled"); }
    let tokens = &job.ids;
    sink.begin(tokens, job.scope.owner, job.fingerprint, job.rope_offset)?;
    let mut parent: Option<String> = None;
    for (index, chunk) in tokens.chunks(SEGMENT_TOKENS).enumerate() {
        if cancelled() { bail!("parked spill cancelled"); }
        let start = index * SEGMENT_TOKENS;
        let end = start + chunk.len();
        let payload = parked_kv_segment_payload(job, start, end)?;
        parent = Some(sink.put(parent.as_deref(), chunk, &payload)?);
    }
    if cancelled() { bail!("parked spill cancelled"); }
    let state = parked_recurrent_payload(job)?;
    sink.state(tokens, &state)?;
    if cancelled() { bail!("parked spill cancelled"); }
    sink.finish()
}

/// Conservative upper bound of the committed v2 entry's logical bytes for a parked spill: the `STRSTATE` file
/// size plus every `STRATSEG` segment file assuming none deduplicates. Checked arithmetic rejects overflow.
pub fn parked_spill_upper_bound(job: &super::ParkedSpillJob) -> Result<u64> {
    validate_parked_spill(job)?;
    let n = job.ids.len() as u64;
    let n_segments = n.div_ceil(SEGMENT_TOKENS as u64);
    let conv = match job.scope.conversation.as_deref() {
        Some(id) => {
            ensure!(id.len() <= (1 << 20), "parked spill conversation id is {} bytes", id.len());
            5u64.checked_add(id.len() as u64).context("state conversation length overflow")?
        }
        None => 0,
    };
    let header = 40u64; // STATE_HEADER_LEN (v2/v3 shared header through n_segments)
    let refs = n_segments.checked_mul(32).context("state refs overflow")?;
    let tokens_bytes = n.checked_mul(4).context("state tokens overflow")?;
    let state_fixed = 7u64 + 4 + 16 + 4;
    let state_header = state_fixed
        .checked_add(
            (job.parts.len() as u64).checked_mul(4).context("state part count overflow")?
        ).context("state recurrent header overflow")?;
    let slot_lens = job.parts.iter().map(|p| p.slot.len() as u64).sum::<u64>();
    let slot_bytes = job.parts.iter().flat_map(|p| p.slot.iter()).map(|b| b.len() as u64).sum::<u64>();
    let state_payload = state_header
        .checked_add(slot_lens.checked_mul(8).context("slot length header overflow")?)
        .and_then(|v| v.checked_add(slot_bytes))
        .context("state payload size overflow")?;
    let state_size = header
        .checked_add(conv)
        .and_then(|v| v.checked_add(refs))
        .and_then(|v| v.checked_add(tokens_bytes))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(state_payload))
        .context("state file size overflow")?;

    let n_parts = job.parts.len() as u64;
    let n_kv: u64 = job.parts.iter().map(|p| p.kv.len() as u64).sum();
    let row_bytes: u64 = job.parts.iter().flat_map(|p| p.kv.iter()).map(|kv| (kv.len() / job.ids.len()) as u64).sum();
    let kv_header = 40u64
        .checked_add(n_parts.checked_mul(4).context("KV part header overflow")?)
        .and_then(|v| v.checked_add(n_kv.checked_mul(8)?))
        .context("KV segment header overflow")?;
    let mut files = 0u64;
    let mut left = n as usize;
    while left > 0 {
        let chunk = left.min(SEGMENT_TOKENS) as u64;
        let payload = kv_header
            .checked_add(row_bytes.checked_mul(chunk).context("KV payload size overflow")?)
            .context("KV payload size overflow")?;
        // STRATSEG file: 40-byte header + 16-byte parent id (worst case) + token ids + payload + 16-byte footer.
        let file = 40u64
            .checked_add(16)
            .and_then(|v| v.checked_add(chunk.checked_mul(4)?))
            .and_then(|v| v.checked_add(payload))
            .and_then(|v| v.checked_add(16))
            .context("segment file size overflow")?;
        files = files.checked_add(file).context("total segment size overflow")?;
        left -= chunk as usize;
    }
    state_size.checked_add(files).context("spill archive size overflow")
}

/// Parsed `STRRSEG` header: the PLE token pair and one saved-buffer length vector per part.
#[derive(Debug, PartialEq, Eq)]
struct RecurrentSegmentHeader {
    ple_prev: [i64; 2],
    parts: Vec<Vec<u64>>,
}

/// Write a `STRRSEG` v1 header.
fn write_recurrent_segment_header<W: Write>(out: &mut W, header: &RecurrentSegmentHeader) -> Result<()> {
    ensure!(
        (1..=MAX_SEGMENT_PARTS).contains(&header.parts.len()),
        "recurrent segment has {} parts, the range is 1..={MAX_SEGMENT_PARTS}",
        header.parts.len()
    );
    out.write_all(&RECURRENT_SEGMENT_MAGIC)
        .context("writing the recurrent segment magic")?;
    slot_file::write_u32(out, SEGMENT_VERSION)?;
    for value in header.ple_prev {
        slot_file::write_u64(out, value as u64)?;
    }
    slot_file::write_u32(out, header.parts.len() as u32)?;
    for (part_index, part) in header.parts.iter().enumerate() {
        ensure!(
            part.len() <= MAX_SEGMENT_BUFFERS,
            "recurrent segment part {part_index} has {} buffers, the limit is {MAX_SEGMENT_BUFFERS}",
            part.len()
        );
        slot_file::write_u32(out, part.len() as u32)?;
        for &len in part {
            ensure!(
                len <= MAX_SEGMENT_BUFFER_LEN,
                "recurrent segment buffer of {len} bytes exceeds the {MAX_SEGMENT_BUFFER_LEN}-byte limit"
            );
            slot_file::write_u64(out, len)?;
        }
    }
    Ok(())
}

/// Read and validate a `STRRSEG` v1 header, including its counts and buffer lengths.
fn read_recurrent_segment_header<R: Read>(inp: &mut R) -> Result<RecurrentSegmentHeader> {
    let mut magic = [0u8; 7];
    inp.read_exact(&mut magic)
        .context("reading the recurrent segment magic")?;
    ensure!(
        magic == RECURRENT_SEGMENT_MAGIC,
        "bad recurrent segment magic {magic:02x?}, expected {RECURRENT_SEGMENT_MAGIC:02x?}"
    );
    let version = slot_file::read_u32(inp).context("reading the recurrent segment version")?;
    ensure!(
        version == SEGMENT_VERSION,
        "unsupported recurrent segment version {version}, expected {SEGMENT_VERSION}"
    );
    let ple0 = slot_file::read_u64(inp).context("reading the recurrent PLE position")? as i64;
    let ple1 = slot_file::read_u64(inp).context("reading the recurrent PLE position")? as i64;
    let n_parts = slot_file::read_u32(inp).context("reading the recurrent part count")? as usize;
    ensure!(
        (1..=MAX_SEGMENT_PARTS).contains(&n_parts),
        "recurrent segment has {n_parts} parts, the range is 1..={MAX_SEGMENT_PARTS}"
    );
    let mut parts = Vec::with_capacity(n_parts);
    for part_index in 0..n_parts {
        let n_slot = slot_file::read_u32(inp)
            .with_context(|| format!("reading the recurrent buffer count of part {part_index}"))?
            as usize;
        ensure!(
            n_slot <= MAX_SEGMENT_BUFFERS,
            "recurrent segment part {part_index} has {n_slot} buffers, the limit is {MAX_SEGMENT_BUFFERS}"
        );
        let mut lens = Vec::with_capacity(n_slot);
        for buffer_index in 0..n_slot {
            let len = slot_file::read_u64(inp).with_context(|| {
                format!("reading the length of part {part_index} buffer {buffer_index}")
            })?;
            ensure!(
                len <= MAX_SEGMENT_BUFFER_LEN,
                "recurrent segment buffer of {len} bytes exceeds the {MAX_SEGMENT_BUFFER_LEN}-byte limit"
            );
            lens.push(len);
        }
        parts.push(lens);
    }
    Ok(RecurrentSegmentHeader { ple_prev: [ple0, ple1], parts })
}


/// The first worker error, kept so that both `write()` and `join()` report it instead of a bare "channel closed".
#[derive(Clone, Default)]
struct SharedErr(Arc<Mutex<Option<(io::ErrorKind, String)>>>);
impl SharedErr {
    fn set(&self, e: &io::Error) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some((e.kind(), e.to_string()));
    }
    fn get(&self) -> Option<io::Error> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|(k, m)| io::Error::new(*k, m.clone()))
    }
}

/// One message from the model thread to the writer thread.
enum Chunk {
    Data(Vec<u8>),
    /// The stream is complete: flush, fsync and rename the temp file.
    End,
}

/// A `Write` that hands bounded chunks to the writer thread.
///
/// `write` blocks when the ring is full, so a slow disk backpressures the model thread once it is more than
/// `RING` chunks behind. The worker error is kept in [`SharedErr`], so a `write` that loses the channel returns the
/// disk error rather than a generic disconnect, and `AsyncSave::join` returns it too.
struct ChannelWriter {
    tx: Option<SyncSender<Chunk>>,
    limit: usize,
    abort: Arc<AtomicBool>,
    err: SharedErr,
    finished: bool,
}

impl ChannelWriter {
    fn new(tx: SyncSender<Chunk>, limit: usize, abort: Arc<AtomicBool>, err: SharedErr) -> Self {
        Self { tx: Some(tx), limit: limit.max(1), abort, err, finished: false }
    }

    fn send_error(&self) -> io::Error {
        self.err.get().unwrap_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "slot writer thread stopped"))
    }

    fn send(&self, v: Vec<u8>) -> io::Result<()> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "slot writer already finished"));
        };
        tx.send(Chunk::Data(v)).map_err(|_| self.send_error())
    }

    /// Send the end marker. Only after this may the writer make the file visible.
    fn finish(&mut self) -> io::Result<()> {
        if self.finished { return Ok(()); }
        self.finished = true;
        let Some(tx) = self.tx.take() else { return Ok(()) };
        tx.send(Chunk::End).map_err(|_| self.send_error())
    }
}

impl Write for ChannelWriter {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if let Some(e) = self.err.get() { return Err(e); }
        if b.is_empty() { return Ok(0); }
        if b.len() <= self.limit {
            self.send(b.to_vec())?;
        } else {
            for c in b.chunks(self.limit) { self.send(c.to_vec())?; }
        }
        Ok(b.len())
    }

    /// The writer thread flushes and syncs before the rename; there is nothing to flush here.
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

impl Drop for ChannelWriter {
    /// Dropping without `finish` aborts the save (error path): the writer removes the temp file and never renames.
    fn drop(&mut self) {
        if !self.finished { self.abort.store(true, Ordering::Relaxed); }
    }
}

/// A `Read` over the chunks produced by the reader thread. Holds at most one chunk plus the caller's buffer.
struct ChannelReader {
    rx: Receiver<io::Result<Vec<u8>>>,
    buf: Vec<u8>,
    pos: usize,
    done: bool,
}

impl ChannelReader {
    fn new(rx: Receiver<io::Result<Vec<u8>>>) -> Self {
        Self { rx, buf: Vec::new(), pos: 0, done: false }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() { return Ok(0); }
        loop {
            if self.pos < self.buf.len() {
                let n = (self.buf.len() - self.pos).min(out.len());
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            if self.done { return Ok(0); }
            match self.rx.recv() {
                Ok(Ok(v)) => { self.buf = v; self.pos = 0; }
                Ok(Err(e)) => { self.done = true; return Err(e); }
                Err(_) => { self.done = true; return Ok(0); }
            }
        }
    }
}

/// Handle for an in-flight async save. `join` waits for the fsync/rename and returns the stream length.
///
/// Dropping the handle before `join` aborts the save: the writer thread removes the temp file, and a previous
/// target file is left untouched.
pub struct AsyncSave {
    handle: Option<JoinHandle<Result<u64>>>,
    abort: Arc<AtomicBool>,
}

impl AsyncSave {
    /// Wait for the writer to fsync and rename the temp file and return the number of bytes written.
    pub fn join(mut self) -> Result<u64> {
        let Some(h) = self.handle.take() else { return Err(anyhow::anyhow!("slot save already joined")); };
        match h.join() {
            Ok(r) => r,
            Err(_) => Err(anyhow::anyhow!("slot writer thread panicked")),
        }
    }
}

impl Drop for AsyncSave {
    fn drop(&mut self) {
        if self.handle.is_some() { self.abort.store(true, Ordering::Relaxed); }
    }
}

/// Spawn the writer thread: it owns the temp file and renames it only after `Chunk::End` and an fsync.
fn spawn_writer(f: File, tmp: PathBuf, path: PathBuf) -> (ChannelWriter, AsyncSave) {
    let abort = Arc::new(AtomicBool::new(false));
    let err = SharedErr::default();
    let (tx, rx) = sync_channel::<Chunk>(RING);
    let w = ChannelWriter::new(tx, CHUNK, abort.clone(), err.clone());
    let a = abort.clone();
    let e = err.clone();
    let handle = std::thread::spawn(move || writer_thread(f, &tmp, &path, rx, &a, &e));
    (w, AsyncSave { handle: Some(handle), abort })
}

fn writer_thread(
    mut f: File,
    tmp: &Path,
    path: &Path,
    rx: Receiver<Chunk>,
    abort: &AtomicBool,
    err: &SharedErr,
) -> Result<u64> {
    let mut n = 0u64;
    let r = (|| -> io::Result<u64> {
        loop {
            if abort.load(Ordering::Relaxed) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "slot save aborted"));
            }
            match rx.recv() {
                Ok(Chunk::Data(v)) => {
                    if abort.load(Ordering::Relaxed) {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "slot save aborted"));
                    }
                    f.write_all(&v)?;
                    n = n.saturating_add(v.len() as u64);
                }
                Ok(Chunk::End) => break,
                Err(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "slot save aborted before the stream was complete",
                    ));
                }
            }
        }
        f.flush()?;
        f.sync_all()?;
        Ok(n)
    })();
    match r {
        Ok(n) => match std::fs::rename(tmp, path) {
            Ok(()) => Ok(n),
            Err(e) => {
                let _ = std::fs::remove_file(tmp);
                err.set(&e);
                Err(anyhow::Error::new(e).context(format!("renaming {} to {}", tmp.display(), path.display())))
            }
        },
        Err(e) => {
            let _ = std::fs::remove_file(tmp);
            err.set(&e);
            Err(anyhow::Error::new(e).context(format!("writing {}", tmp.display())))
        }
    }
}

/// Spawn the reader thread. Chunks are `chunk` bytes (the async restore uses 64 MB); a read error is sent before the
/// thread ends so the model-side `read_exact` fails instead of seeing a silent EOF.
fn spawn_reader<R: Read + Send + 'static>(
    mut r: R,
    tx: SyncSender<io::Result<Vec<u8>>>,
    chunk: usize,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = vec![0u8; chunk.max(1)];
        loop {
            match r.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if tx.send(Ok(buf[..n].to_vec())).is_err() { break; }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        }
    })
}

/// A restore that cannot fit under `--kv-unified` without reclaiming non-empty slots. `force=1` allows it.
///
/// The `/slots/{id}` route keys `409 Conflict` on this type, not on the message: a slot-file error whose path
/// happens to contain `evict` stays `400 Bad Request`. The `Display` text is the message clients already match.
#[derive(Debug)]
pub struct EvictionConflict {
    /// The non-empty slots the restore would reclaim.
    pub victims: Vec<usize>,
}

impl std::fmt::Display for EvictionConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "restore needs to evict non-empty slot(s) {:?}; pass force=1 to allow it", self.victims)
    }
}

impl std::error::Error for EvictionConflict {}

impl GpuModel<'_> {
    /// Seconds of a slot's state file. The file contains plaintext KV: prompt, system prompt, tools and reply.
    pub fn save_slot_file(&mut self, slot: usize, path: &Path) -> Result<u64> {
        self.save_slot_file_as(slot, path, self.owner)
    }

    /// Upstream-compatible name for [`Self::save_slot_file`]. It writes the slot's **complete live state**
    /// (`STRATASLOT` v1), not only its cached prompt, and returns `(tokens in the slot, bytes written)`.
    /// Upstream returns the cached-prompt token count; here it is the full live history.
    pub fn save_slot(&mut self, slot: usize, path: &Path) -> Result<(usize, u64)> {
        self.check_reload()?;
        let bytes = self.save_slot_file(slot, path)?;
        Ok((self.slot_tokens(slot).len(), bytes))
    }

    /// Upstream-compatible name for [`Self::restore_slot_file`] with `allow_evict = true`. The `owner`
    /// argument is **ignored**: a `STRATASLOT` file carries its owner in the header (written by
    /// `save_slot_file_as`), and the fork never re-labels a state on restore. Returns the tokens restored.
    pub fn restore_slot(&mut self, slot: usize, path: &Path, owner: u64) -> Result<usize> {
        self.check_reload()?;
        let _ = owner;
        self.restore_slot_file(slot, path, true)?;
        Ok(self.slot_tokens(slot).len())
    }

    /// `save_slot_file` with an explicit conversation owner. The archive uses `slot_owner` here, not the owner of
    /// the request that triggered the checkpoint: an eviction caused by another key must not re-label the state. The
    /// caller's request owner is restored on success, error and unwind.
    pub fn save_slot_file_as(&mut self, slot: usize, path: &Path, owner: u64) -> Result<u64> {
        let prev = std::mem::replace(&mut self.owner, owner);
        let guard = OwnerGuard { model: self, prev };
        guard.model.save_slot_file_owned(slot, path)
    }

    /// Write the complete `STRATASLOT` v1 stream (header, token ids, every part's recurrent and KV bytes, footer)
    /// for `slot` to `out`, and return the number of bytes written. No file is created or renamed.
    ///
    /// The payload is the slot's **live** recurrent state, captured into host memory; `saved`, `saved_pos`,
    /// `saved_ids` and `saved_scope` (the prompt-cache snapshot and its marker) are left untouched.
    pub fn save_slot_to<W: Write>(&mut self, slot: usize, out: &mut W) -> Result<u64> {
        self.save_slot_to_with(slot, out, &mut no_yield)
    }

    /// Resumable [`Self::save_slot_to`]: `between(self)` runs after every captured recurrent buffer and after every
    /// 64 MiB KV chunk, so a scheduler can service other slots between copies. The callback must not change
    /// `slot`'s state (buffers, history or saved marker); the caller marks the target active/saving for the
    /// duration so no request can use it. The target slot is selected again before each copy because the callback
    /// may have switched the current slot.
    pub fn save_slot_to_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        let (tokens, header) = self.slot_snapshot(slot)?;
        self.write_slot_stream_with(slot, &tokens, &header, out, between)
    }

    /// Restore a `STRATASLOT` v1 stream from `inp` into `slot`. Same validation, unified-KV growth, install and
    /// error handling (a partially installed slot is cleared) as [`Self::restore_slot_file`], without opening a
    /// path. `allow_evict` is as in `restore_slot_file`.
    ///
    /// `inp` need not be seekable: the stream is staged to a temporary file and the complete framing is validated
    /// before the target, the unified KV capacity or any other slot is touched. A rejected stream therefore leaves
    /// every slot exactly as it was. Staging uses a writable temporary directory and O(1) host memory.
    pub fn restore_slot_from<R: Read>(&mut self, slot: usize, inp: &mut R, allow_evict: bool) -> Result<u64> {
        self.restore_slot_from_with(slot, inp, allow_evict, &mut no_yield)
    }

    /// Resumable [`Self::restore_slot_from`]: `between(self)` runs after every 64 MiB host→GPU chunk. The callback
    /// must not change `slot`'s state (buffers, history or saved marker); the caller marks the target active/saving
    /// for the duration so no request can use it. The target slot is selected again before each copy because the
    /// callback may have switched the current slot.
    pub fn restore_slot_from_with<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        inp: &mut R,
        allow_evict: bool,
        between: &mut F,
    ) -> Result<u64> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        // A generic reader cannot be rewound after a validation pass, so spool it first: no header, capacity
        // growth, eviction or buffer copy runs until the complete stream is on disk and has passed the preflight.
        let (_staged, mut f) = stage_slot_stream(inp)?;
        // Select the target before any per-slot layout query: the preflight must see the slot the file is for.
        self.use_slot(slot);
        self.preflight_slot_stream(&mut f).context("validating the staged slot stream")?;
        f.seek(SeekFrom::Start(0)).context("rewinding the staged slot stream")?;
        self.install_slot_stream(slot, &mut f, allow_evict, between)
    }

    /// Save `slot` to `path` on a writer thread. The temp file is created (and freed) as in the synchronous path;
    /// the model thread streams the complete format through a bounded ring, then returns.
    ///
    /// The returned [`AsyncSave`] must be joined to learn whether the `fsync`/`rename` succeeded. The stream is the
    /// live state (see [`Self::save_slot_to`]); the save never changes the prompt-cache snapshot or its marker, so a
    /// failed file write leaves the in-memory state exactly as it was.
    ///
    /// Backpressure: `write` blocks when the writer is more than `RING` chunks behind, so a disk slower than the
    /// GPU→host copies still stalls the model thread (after ~256 MB of staging), and `join` waits for the disk.
    pub fn save_slot_file_async(&mut self, slot: usize, path: &Path) -> Result<AsyncSave> {
        self.save_slot_file_async_as(slot, path, self.owner)
    }

    /// `save_slot_file_async` with an explicit conversation owner. The archive uses `slot_owner` here, not the
    /// owner of the request that triggered the checkpoint: an eviction caused by another key must not re-label the
    /// state. The owner is put in the header; the caller's request owner is restored on success, error and unwind,
    /// as in [`Self::save_slot_file_as`].
    pub fn save_slot_file_async_as(&mut self, slot: usize, path: &Path, owner: u64) -> Result<AsyncSave> {
        let prev = std::mem::replace(&mut self.owner, owner);
        let guard = OwnerGuard { model: self, prev };
        guard.model.save_slot_file_async_owned(slot, path)
    }

    fn save_slot_file_async_owned(&mut self, slot: usize, path: &Path) -> Result<AsyncSave> {
        let (tokens, header) = self.slot_snapshot(slot)?;
        let (tmp, f) = create_tmp(path)?;
        let (mut out, save) = spawn_writer(f, tmp, path.to_path_buf());
        match self.write_slot_stream(&tokens, &header, &mut out) {
            Ok(_) => {
                if let Err(e) = out.finish() {
                    drop(out);
                    let _ = save.join();
                    return Err(anyhow::Error::new(e).context(format!("finishing {}", path.display())));
                }
                Ok(save)
            }
            Err(e) => {
                drop(out);
                let _ = save.join();
                Err(e)
            }
        }
    }

    fn save_slot_file_owned(&mut self, slot: usize, path: &Path) -> Result<u64> {
        let (tokens, header) = self.slot_snapshot(slot)?;
        let (tmp, f) = create_tmp(path)?;
        let r = (|| -> Result<u64> {
            let mut out = BufWriter::with_capacity(8 << 20, f);
            let n = self.write_slot_stream(&tokens, &header, &mut out)?;
            let f = out.into_inner().map_err(|e| anyhow::anyhow!("flushing {}: {}", tmp.display(), e.error()))?;
            f.sync_all().with_context(|| format!("syncing {}", tmp.display()))?;
            Ok(n)
        })();
        let n = match r {
            Ok(n) => n,
            Err(e) => { let _ = std::fs::remove_file(&tmp); return Err(e); }
        };
        std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
        // The prompt-cache snapshot is not the live state: the save leaves `saved_ids`/`saved_scope` alone.
        Ok(n)
    }

    /// Restore a slot file into `slot`. `allow_evict`: under `--kv-unified`, allow reclaiming non-empty slots when
    /// the state does not fit; otherwise such a restore is refused. The caller is responsible for pinning `slot`
    /// (it is marked active here while the restore runs).
    ///
    /// The complete file is validated before anything changes: the preflight walks the framing, dimensions,
    /// fingerprint, footer and end-of-file, so a rejected file leaves the target and every other slot untouched.
    pub fn restore_slot_file(&mut self, slot: usize, path: &Path, allow_evict: bool) -> Result<u64> {
        ensure!(self.rpc.is_empty(), "restoring a slot does not work with --rpc");
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // The preflight reads per-slot layout data; make the target current without changing its contents.
        self.use_slot(slot);
        self.preflight_slot_stream(&mut f)
            .with_context(|| format!("validating {}", path.display()))?;
        f.seek(SeekFrom::Start(0))
            .with_context(|| format!("rewinding {}", path.display()))?;
        self.install_slot_stream(slot, &mut f, allow_evict, &mut no_yield)
            .with_context(|| format!("restoring {}", path.display()))
    }

    /// Read `path` on a reader thread and install it on the model thread. Same semantics as
    /// [`Self::restore_slot_file`]; the disk reads are off the model thread but the host→GPU copies are not. The
    /// preflight runs on the model thread before the reader is spawned, so a rejected file changes nothing.
    pub fn restore_slot_file_async(&mut self, slot: usize, path: &Path, allow_evict: bool) -> Result<u64> {
        ensure!(self.rpc.is_empty(), "restoring a slot does not work with --rpc");
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // The preflight reads per-slot layout data; make the target current without changing its contents.
        self.use_slot(slot);
        self.preflight_slot_stream(&mut f)
            .with_context(|| format!("validating {}", path.display()))?;
        f.seek(SeekFrom::Start(0))
            .with_context(|| format!("rewinding {}", path.display()))?;
        let (tx, rx) = sync_channel::<io::Result<Vec<u8>>>(RING);
        let handle = spawn_reader(f, tx, CHUNK);
        let mut inp = ChannelReader::new(rx);
        let r = self.install_slot_stream(slot, &mut inp, allow_evict, &mut no_yield)
            .with_context(|| format!("restoring {}", path.display()));
        // Stop a reader that is blocked on a full ring before joining it.
        drop(inp);
        match handle.join() {
            Ok(()) => r,
            Err(_) => match r {
                Err(e) => Err(e),
                Ok(_) => Err(anyhow::anyhow!("slot reader thread panicked")),
            },
        }
    }

    /// Validate the complete framing of a seekable v1 slot stream without touching the model. Cost is O(frames):
    /// payloads are sought over, not read. Rejects a wrong fingerprint/count, a bad footer and trailing bytes.
    fn preflight_slot_stream<R: Read + Seek>(&self, inp: &mut R) -> Result<()> {
        // The same refusal as upstream's `restore_slot`: workers own the earlier layers, so a restored file would
        // rewind only this machine and leave the workers on another sequence's KV.
        ensure!(self.rpc.is_empty(), "restoring a slot does not work with --rpc");
        let mut inp = BufReader::with_capacity(1 << 20, inp);
        let (header, tokens) = self.read_validated_slot_header(&mut inp)?;
        let layout = self.slot_file_layout();
        validate_slot_stream(&mut inp, &header, tokens.len(), &layout)
    }

    /// Read and validate the header/token list shared by the preflight and the install pass.
    fn read_validated_slot_header<R: Read>(&self, inp: &mut R) -> Result<(SlotHeader, Vec<u32>)> {
        let (header, tokens) = slot_file::read_header(inp)?;
        ensure!(header.fingerprint == self.slot_fingerprint(), "slot file model/config fingerprint mismatch");
        ensure!(header.n_tokens as usize == tokens.len(), "slot file token count mismatch");
        ensure!(!tokens.is_empty(), "slot file has no tokens");
        ensure!(tokens.len() <= self.ctx, "slot file has {} tokens, --ctx is {}", tokens.len(), self.ctx);
        let n_parts = self.parts().count();
        ensure!(header.n_parts as usize == n_parts, "slot file has {} parts, this model has {n_parts}", header.n_parts);
        Ok((header, tokens))
    }

    /// The v1 framing layout of this model: per part, the recurrent buffer lengths and the KV bytes per position.
    fn slot_file_layout(&self) -> SlotFileLayout {
        SlotFileLayout {
            parts: self
                .parts()
                .map(|p| SlotPartLayout {
                    recurrent: p.slot_file_recurrent_lengths(),
                    kv_rows: p
                        .kv_bufs()
                        .iter()
                        .map(|&(b, rows)| (b.len() / rows.max(1)) as u64)
                        .collect(),
                })
                .collect(),
        }
    }

    /// The recurrent buffer lengths a save writes for this part. Derived from the live model buffers, not from the
    /// `saved` snapshot: the preflight runs before the capture, and `saved` may not be allocated yet (it is lazy).
    fn slot_file_recurrent_lengths(&self) -> Vec<u64> {
        let mut v = Vec::new();
        for l in &self.layers {
            if let super::Mixer::Delta { conv, s, .. } = &l.mixer {
                v.push(conv[self.cur].len() as u64);
                v.push(s[self.cur].len() as u64);
            }
        }
        if let Some(h) = &self.mtp { v.push(h.saved_x.len() as u64); }
        if let Some(pr) = &self.ple_ring { v.push(pr[self.cur].1.len() as u64); }
        if let Some(q) = &self.qsa { v.push(q.saved[self.cur].len() as u64); }
        v
    }

    /// Copy the live recurrent state of every part into host memory, for a checkpoint.
    ///
    /// The checkpoint writers used to call `save_state`, which copies the live state into `saved` and clears
    /// `saved_ids`: the very save taken because a prompt diverged overwrote the prompt-cache snapshot, so the next
    /// request could not reuse the still-valid prefix and re-prefilled the whole prompt (#73). Reading the same live
    /// buffers into a transient host capture serializes the full live state while leaving `saved`, `saved_pos`,
    /// `saved_ids`, `saved_scope` and `saved_ple_prev` untouched. A slot that never saved a state does not need
    /// `saved` allocated either.
    ///
    /// Order and lengths are those of [`Self::slot`] / [`Self::slot_file_recurrent_lengths`]. The shared-scratch
    /// auxiliary buffers (MTP draft row, PLE ring, QSA ring) and the live `ple_prev` belong to the process, not to a
    /// slot: a forward on another slot during a `between` turn would overwrite them, so phase 1 reads them for every
    /// part before the first yield. The per-slot DeltaNet buffers are read in phase 2, one `between` per buffer, the
    /// cadence [`Self::write_copies`] had; the target slot is selected again before each read because the callback
    /// may have left another slot current.
    fn capture_recurrent<F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        between: &mut F,
    ) -> Result<Vec<PartCapture>> {
        // DFlash keeps the tail of its draft context pending until the next forward; `save_state` commits it first.
        self.dflash_commit_ctx()?;
        let n_parts = self.parts().count();

        // Phase 1: the shared scratch of every part, before any yield.
        let mut ple_prev = Vec::with_capacity(n_parts);
        let mut aux: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_parts);
        for part in 0..n_parts {
            let p = self.part_mut(part)?;
            let mut v = Vec::new();
            if let Some(h) = &p.mtp {
                let src = h.eagle.as_ref().map_or(&p.x, |e| &e.cur_g);
                v.push(p.gpu.get::<u8>(src, 0, h.saved_x.len())?);
            }
            if let Some(pr) = &p.ple_ring { let (r, _) = &pr[p.cur]; v.push(p.gpu.get::<u8>(r, 0, r.len())?); }
            if let Some(q) = &p.qsa { let r = &q.ring[p.cur]; v.push(p.gpu.get::<u8>(r, 0, r.len())?); }
            ple_prev.push(p.ple_prev);
            aux.push(v);
        }

        // Phase 2: the per-slot DeltaNet pairs, in file order; another slot's forward cannot change them.
        let mut caps: Vec<PartCapture> = Vec::with_capacity(n_parts);
        for part in 0..n_parts {
            let n_delta = {
                let p = self.part_mut(part)?;
                p.layers.iter().filter(|l| matches!(l.mixer, Mixer::Delta { .. })).count() * 2
            };
            let mut bufs = Vec::with_capacity(n_delta + aux[part].len());
            for index in 0..n_delta {
                self.use_slot(slot);
                let v = {
                    let p = self.part_mut(part)?;
                    let b = delta_buffer(&*p, index)?;
                    p.gpu.get::<u8>(b, 0, b.len())?
                };
                bufs.push(v);
                between(self)?;
            }
            self.use_slot(slot);
            bufs.extend(std::mem::take(&mut aux[part]));
            caps.push(PartCapture { ple_prev: ple_prev[part], bufs });
        }
        debug_assert!(
            caps.iter().zip(self.parts()).all(|(c, p)| c.lengths() == p.slot_file_recurrent_lengths()),
            "the recurrent capture and the slot layout drifted"
        );
        Ok(caps)
    }

    /// Install a v1 slot stream after [`Self::preflight_slot_stream`] accepted the same framing from a seekable
    /// copy. The header is read again from the rewound stream; then capacity growth, the buffer allocation, the
    /// copies and the footer check run. Only a residual I/O/GPU failure can reach the reset path here: a rejected
    /// file never gets this far.
    fn install_slot_stream<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        inp: &mut R,
        allow_evict: bool,
        between: &mut F,
    ) -> Result<u64> {
        let mut inp = Count::new(BufReader::with_capacity(8 << 20, inp));
        let (header, tokens) = self.read_validated_slot_header(&mut inp)?;
        let n = tokens.len();
        let n_parts = self.parts().count();
        self.prepare_segmented_restore(slot, n, allow_evict)?;
        // The install overwrites `saved` from the file, so only its allocation is needed (not the live-state copy
        // `save_state` makes, which would also clear the marker). Committing a pending DFlash draft context keeps
        // the side effect the old call had on the KV rows.
        self.dflash_commit_ctx()?;
        self.ensure_saved_buffers()?;
        let r = (|| -> Result<u64> {
            for part in 0..n_parts {
                // The v1 format interleaves each length with its bytes: PLE pair, n_slot, then
                // (len, bytes) per recurrent buffer, n_kv, then (row, bytes) per KV buffer. Read and install each
                // buffer immediately; the resumable callback runs between its bounded chunks.
                self.use_slot(slot);
                let (ple0, ple1) = {
                    let p = self.part_mut(part)?;
                    let _ = p;
                    (slot_file::read_u64(&mut inp)? as i64, slot_file::read_u64(&mut inp)? as i64)
                };
                let n_slot = {
                    self.use_slot(slot);
                    let p = self.part_mut(part)?;
                    let n_slot = slot_file::read_u32(&mut inp)? as usize;
                    ensure!(n_slot == p.slot().len(), "slot file has {n_slot} recurrent buffers, this model has {}", p.slot().len());
                    n_slot
                };
                for i in 0..n_slot {
                    self.use_slot(slot);
                    let (b, len) = {
                        let p = self.part_mut(part)?;
                        let b = p.slot()[i];
                        let len = slot_file::read_u64(&mut inp)? as usize;
                        ensure!(len == b.len(), "slot file recurrent buffer {len} bytes, this model has {}", b.len());
                        (Buf::clone(b), len)
                    };
                    let plan = plan_v1_frame(part, &b, len);
                    self.read_copies(slot, &plan, &mut inp, between)?;
                }
                let n_kv = {
                    self.use_slot(slot);
                    let p = self.part_mut(part)?;
                    let n_kv = slot_file::read_u32(&mut inp)? as usize;
                    ensure!(n_kv == p.kv_bufs().len(), "slot file has {n_kv} KV buffers, this model has {}", p.kv_bufs().len());
                    n_kv
                };
                for i in 0..n_kv {
                    self.use_slot(slot);
                    let (b, bytes) = {
                        let p = self.part_mut(part)?;
                        let (b, rows) = p.kv_bufs()[i];
                        let row = slot_file::read_u64(&mut inp)? as usize;
                        ensure!(row == b.len() / rows.max(1), "slot file KV row is {row} bytes, this model has {}", b.len() / rows.max(1));
                        let bytes = row.checked_mul(n).context("slot file KV size overflow")?;
                        ensure!(bytes <= b.len(), "slot file KV rows do not fit the slot buffer");
                        (Buf::clone(b), bytes)
                    };
                    let plan = plan_v1_frame(part, &b, bytes);
                    self.read_copies(slot, &plan, &mut inp, between)?;
                }
                self.use_slot(slot);
                let p = self.part_mut(part)?;
                p.saved_ple_prev = [ple0, ple1];
                p.saved_pos = n;
                p.saved_ids = tokens.clone();
                p.history = tokens.clone();
                let cvec = header.flags & slot_file::FLAG_CVEC != 0;
                let scope = Scope::new(header.owner, None).with_cvec(cvec);
                p.saved_scope = scope.clone();
                p.live_scope = scope;
                p.rope_offset = header.rope_offset;
            }
            let payload = inp.count();
            slot_file::read_footer(&mut inp, payload)?;
            let n_read = inp.count();
            self.use_slot(slot);
            self.restore_state()?;
            Ok(n_read)
        })();
        match r {
            Ok(n) => Ok(n),
            Err(e) => {
                // A partially written slot must not be used: clear it and report the error. The stream was
                // preflighted, so this is a residual I/O/GPU failure, not a rejected file.
                self.use_slot(slot);
                let _ = self.reset();
                Err(e)
            }
        }
    }

    /// Validate `slot` and capture the token list and header a save would write. Shared by the sync, streaming and
    /// async paths so they reject the same states with the same messages and before any file is created.
    fn slot_snapshot(&mut self, slot: usize) -> Result<(Vec<u32>, SlotHeader)> {
        // Upstream refuses this combination: with `--rpc` a slot file would hold only this machine's layers while
        // claiming to be complete. The guard is at the shared snapshot so sync, streaming and async saves all fail.
        ensure!(self.rpc.is_empty(), "saving a slot does not work with --rpc");
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        self.use_slot(slot);
        let tokens = self.history.clone();
        ensure!(!tokens.is_empty(), "slot {slot} has no token history to save");
        ensure!(self.pos == tokens.len(), "slot {slot}: pos {} but {} tokens in its history", self.pos, tokens.len());
        let fp = self.slot_fingerprint();
        let header = SlotHeader {
            fingerprint: fp,
            n_tokens: tokens.len() as u64,
            rope_offset: self.rope_offset,
            owner: self.owner,
            flags: (self.rope_offset != 0).then_some(slot_file::FLAG_IMAGE).unwrap_or(0)
                | (self.kv_budget > 0).then_some(slot_file::FLAG_UNIFIED).unwrap_or(0)
                // Informational: the model has MTP/PLE/QSA buffers, not whether `saved` happens to be allocated
                // yet. Computing this from `slot()` made the flags depend on whether an earlier save had run.
                | (self.mtp.is_some() || self.ple_ring.is_some() || self.qsa.is_some()).then_some(slot_file::FLAG_AUX).unwrap_or(0)
                | (self.saved_scope.cvec || self.live_scope.cvec).then_some(slot_file::FLAG_CVEC).unwrap_or(0),
            n_parts: self.parts().count() as u32,
        };
        Ok((tokens, header))
    }

    /// The framing and buffer copies of a save: capture the live recurrent state, header, every part, footer.
    fn write_slot_stream<W: Write>(&mut self, tokens: &[u32], header: &SlotHeader, out: &mut W) -> Result<u64> {
        let slot = self.current_slot();
        self.write_slot_stream_with(slot, tokens, header, out, &mut no_yield)
    }

    /// [`Self::write_slot_stream`] with resumable copies: `between(self)` runs after every captured recurrent buffer
    /// and after every 64 MiB KV chunk.
    fn write_slot_stream_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        tokens: &[u32],
        header: &SlotHeader,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        // The live recurrent state, captured in host memory without touching the prompt-cache snapshot in `saved`.
        let mut captured = self.capture_recurrent(slot, between)?;
        self.use_slot(slot);

        // Capture the framing once, preserving the v1 interleaving: each buffer's length is written immediately
        // before its bytes. The recurrent bytes come from the capture; the KV clones keep the target slot's device
        // memory alive if the callback selects another slot, and `use_slot(slot)` at each copy targets it again.
        let mut steps = Vec::new();
        let mut part = 0usize;
        for (cap, p) in captured.iter_mut().zip(self.parts()) {
            let mut head = Vec::new();
            for v in cap.ple_prev { slot_file::write_u64(&mut head, v as u64)?; }
            slot_file::write_u32(&mut head, cap.bufs.len() as u32)?;
            steps.push(SlotWriteStep::Frame(head));
            for b in std::mem::take(&mut cap.bufs) {
                let mut len = Vec::new();
                slot_file::write_u64(&mut len, b.len() as u64)?;
                steps.push(SlotWriteStep::Frame(len));
                steps.push(SlotWriteStep::Bytes(b));
            }
            let kv = p.kv_bufs();
            let mut kv_head = Vec::new();
            slot_file::write_u32(&mut kv_head, kv.len() as u32)?;
            steps.push(SlotWriteStep::Frame(kv_head));
            for (b, rows) in kv {
                let row = b.len() / rows.max(1);
                let mut frame = Vec::new();
                slot_file::write_u64(&mut frame, row as u64)?;
                steps.push(SlotWriteStep::Frame(frame));
                let bytes = row.checked_mul(tokens.len()).context("slot file KV size overflow")?;
                let mut plan = Vec::new();
                push_copy_chunks(&mut plan, part, b, 0, bytes);
                steps.extend(plan.into_iter().map(SlotWriteStep::Copy));
            }
            // Keep a scheduler turn per part: the capture already yields per recurrent buffer, the KV copies per
            // chunk, and this covers a part that has only the tiny auxiliary buffers.
            steps.push(SlotWriteStep::Yield);
            part += 1;
        }

        let mut out = Count::new(out);
        slot_file::write_header(&mut out, header, tokens)?;
        for step in steps {
            match step {
                SlotWriteStep::Frame(frame) => out.write_all(&frame)?,
                SlotWriteStep::Bytes(b) => out.write_all(&b)?,
                SlotWriteStep::Copy(copy) => self.write_copies(slot, &[copy], &mut out, between)?,
                SlotWriteStep::Yield => between(self)?,
            }
        }
        // Leave the target current, as `write_copies` used to after its last chunk.
        self.use_slot(slot);
        let payload = out.count();
        slot_file::write_footer(&mut out, payload)?;
        out.flush()?;
        Ok(out.count())
    }

    /// Copy the bytes of a save plan to `out`, calling `between(self)` after each bounded chunk. The target slot is
    /// selected again before every copy because the callback may have left a different slot current.
    fn write_copies<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        plan: &[CopyPlan],
        out: &mut W,
        between: &mut F,
    ) -> Result<()> {
        for (part, b, offset, len) in plan {
            self.use_slot(slot);
            let v = {
                let g = self.part_ref(*part)?;
                g.get::<u8>(b, *offset, *len)?
            };
            out.write_all(&v)?;
            if let Err(e) = between(self) {
                self.use_slot(slot);
                return Err(e);
            }
        }
        self.use_slot(slot);
        Ok(())
    }

    /// Read a restore plan from `inp` into the target slot, calling `between(self)` after each bounded chunk. The
    /// target slot is selected again before every copy because the callback may have left a different slot current.
    fn read_copies<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        plan: &[CopyPlan],
        inp: &mut R,
        between: &mut F,
    ) -> Result<()> {
        let mut target = GpuCopyTarget { model: self, slot, between };
        execute_copy_plan(plan, inp, &mut target)?;
        target.model.use_slot(slot);
        Ok(())
    }

    /// The backend of model part `index` (0 is `self`, then the `next` chain).
    fn part_ref(&self, index: usize) -> Result<&dyn crate::backend::Backend> {
        let mut p = self;
        for _ in 0..index {
            p = p.next.as_deref().with_context(|| format!("model part {index} is missing"))?;
        }
        Ok(p.gpu.as_ref())
    }

    /// Model part `index` (0 is `self`, then the `next` chain).
    fn part_mut(&mut self, index: usize) -> Result<&mut Self> {
        let mut p = self;
        for _ in 0..index {
            p = p.next.as_deref_mut().with_context(|| format!("model part {index} is missing"))?;
        }
        Ok(p)
    }

    /// Save the K/V rows of the token range `[start, end)` of `slot` as an opaque `STRKVSEG` v1 payload and return
    /// the number of bytes written.
    ///
    /// The K/V representation is exactly the running model's (q8/f16/q4/q2), so this is a raw row copy: the caller
    /// checks the model fingerprint through the archive entry. `use_slot` selects the slot; `pos`, `history`,
    /// `saved_*` and the caller's current slot are left as they were.
    pub fn save_kv_segment<W: Write>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        out: &mut W,
    ) -> Result<u64> {
        self.save_kv_segment_with(slot, start, end, out, &mut no_yield)
    }

    /// Resumable [`Self::save_kv_segment`]: `between(self)` runs after each at-most-64-MiB GPU→host chunk of the
    /// segment (at least once for a non-empty segment). The callback must not change `slot`'s KV rows; the caller
    /// marks the target active/saving for the duration. The target slot is selected again before each copy.
    pub fn save_kv_segment_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        ensure!(
            start < end,
            "KV segment range [{start}, {end}) is empty or reversed"
        );
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.write_kv_segment_with(slot, start, end, out, between)
    }

    /// Restore a `STRKVSEG` v1 payload into the K/V rows of `[start, end)` of `slot` and return the bytes consumed.
    ///
    /// Every header count, the range, the row sizes and the model layout are validated before the first host→GPU
    /// copy, so a malformed header does not partially change the slot. The recurrent state, `pos`, `history`, the
    /// saved history and the caller's current slot are untouched.
    pub fn restore_kv_segment<R: Read>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        inp: &mut R,
    ) -> Result<u64> {
        self.restore_kv_segment_with(slot, start, end, inp, &mut no_yield)
    }

    /// Resumable [`Self::restore_kv_segment`]: `between(self)` runs after each at-most-64-MiB host→GPU chunk of the
    /// segment (at least once for a non-empty segment). The callback must not change `slot`'s KV rows; the caller
    /// marks the target active/saving for the duration. The target slot is selected again before each copy.
    pub fn restore_kv_segment_with<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        inp: &mut R,
        between: &mut F,
    ) -> Result<u64> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        ensure!(
            start < end,
            "KV segment range [{start}, {end}) is empty or reversed"
        );
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.read_kv_segment_with(slot, start, end, inp, between)
    }

    fn write_kv_segment_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        // Capture and validate one row size per buffer first, so a state that cannot be addressed fails before the
        // header is written. The same pass records the bounded copies the callback can yield between.
        let mut parts: Vec<Vec<u64>> = Vec::new();
        let mut plan: Vec<CopyPlan> = Vec::new();
        let mut part = 0usize;
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            let kv = p.kv_bufs();
            let mut rows = Vec::with_capacity(kv.len());
            for &(b, n_rows) in &kv {
                ensure!(n_rows > 0, "slot {slot}: a KV buffer has no rows");
                let row = b.len() / n_rows;
                ensure!(
                    row > 0,
                    "slot {slot}: a KV buffer is {}-1 rows, shorter than {n_rows} rows",
                    b.len()
                );
                ensure!(
                    end <= n_rows,
                    "KV segment ends at {end}, but slot {slot} has {n_rows} rows"
                );
                let offset = row.checked_mul(start).context("KV segment offset overflow")?;
                let bytes = row
                    .checked_mul(end - start)
                    .context("KV segment size overflow")?;
                push_copy_chunks(&mut plan, part, b, offset, bytes);
                rows.push(row as u64);
            }
            parts.push(rows);
            part += 1;
            q = p.next.as_deref_mut();
        }

        let mut out = Count::new(out);
        let payload_len = write_kv_segment_header(&mut out, start as u64, end as u64, &parts)?;
        self.write_copies(slot, &plan, &mut out, between)?;
        let written: u64 = plan.iter().map(|&(_, _, _, len)| len as u64).sum();
        ensure!(
            written == payload_len,
            "KV segment wrote {written} payload bytes, the header describes {payload_len}"
        );
        out.flush()?;
        Ok(out.count())
    }

    fn read_kv_segment_with<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        start: usize,
        end: usize,
        inp: &mut R,
        between: &mut F,
    ) -> Result<u64> {
        let mut inp = Count::new(inp);
        let header = read_kv_segment_header(&mut inp)?;
        ensure!(
            header.start == start as u64 && header.end == end as u64,
            "KV segment range [{}, {}) does not match the requested [{start}, {end})",
            header.start,
            header.end
        );
        let n_parts = self.parts().count();
        ensure!(
            header.parts.len() == n_parts,
            "KV segment has {} parts, this model has {n_parts}",
            header.parts.len()
        );

        // Validation pass: compare every descriptor with the model before touching the slot. The same pass records
        // the bounded host→GPU copies the callback can yield between.
        let rows = end - start;
        let mut plan: Vec<CopyPlan> = Vec::new();
        let mut part_index = 0;
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            let kv = p.kv_bufs();
            let described = &header.parts[part_index];
            ensure!(
                described.len() == kv.len(),
                "KV segment part {part_index} has {} buffers, this model has {}",
                described.len(),
                kv.len()
            );
            for (buffer_index, &(b, n_rows)) in kv.iter().enumerate() {
                ensure!(
                    n_rows > 0,
                    "slot {slot}: part {part_index} buffer {buffer_index} has no rows"
                );
                let row = b.len() / n_rows;
                ensure!(
                    row > 0,
                    "slot {slot}: part {part_index} buffer {buffer_index} has an empty row"
                );
                ensure!(
                    end <= n_rows,
                    "KV segment ends at {end}, but slot {slot} part {part_index} has {n_rows} rows"
                );
                ensure!(
                    described[buffer_index] == row as u64,
                    "KV segment part {part_index} buffer {buffer_index} has {} bytes a row, this model has {row}",
                    described[buffer_index]
                );
                let offset = row
                    .checked_mul(start)
                    .context("KV segment offset overflow")?;
                let bytes = row
                    .checked_mul(rows)
                    .context("KV segment size overflow")?;
                ensure!(
                    offset.checked_add(bytes).is_some_and(|n| n <= b.len()),
                    "KV segment part {part_index} buffer {buffer_index} does not fit its slot buffer"
                );
                push_copy_chunks(&mut plan, part_index, b, offset, bytes);
            }
            part_index += 1;
            q = p.next.as_deref_mut();
        }

        // Install pass: the header and the layout are known good.
        let header_bytes = inp.count();
        self.read_copies(slot, &plan, &mut inp, between)?;
        let payload_read = inp.count() - header_bytes;
        ensure!(
            payload_read == header.payload_len,
            "KV segment payload is {payload_read} bytes, the header describes {}",
            header.payload_len
        );
        Ok(inp.count())
    }

    /// Save `slot`'s recurrent/DeltaNet/MTP/PLE/QSA state as an opaque `STRRSEG` v1 payload and return the number
    /// of bytes written.
    ///
    /// The payload is the live state, captured into host memory: `saved`, `saved_pos`, `saved_ids` and
    /// `saved_scope` (the prompt-cache snapshot and its marker) are not touched. `pos`/`history` and the caller's
    /// current slot are left alone. `saved_owner` is not part of the payload: the archive entry stores it and passes
    /// it to [`Self::finish_segmented_restore`].
    pub fn save_recurrent_to<W: Write>(&mut self, slot: usize, out: &mut W) -> Result<u64> {
        self.save_recurrent_to_with(slot, out, &mut no_yield)
    }

    /// Resumable [`Self::save_recurrent_to`]: `between(self)` runs after each captured recurrent buffer and once per
    /// part while the captured bytes are written (at least once when the snapshot has buffers). The callback must
    /// not change `slot`'s live buffers; the caller marks the target active/saving for the duration. The target slot
    /// is selected again before each capture because the callback may have left another slot current.
    pub fn save_recurrent_to_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.write_recurrent_segment_with(slot, out, between)
    }

    /// Stream a v2 segmented save into `sink` without touching the archive or the disk from the model thread.
    ///
    /// The history is split into [`SEGMENT_TOKENS`]-token ranges. Each range is copied from the GPU with
    /// [`Self::save_kv_segment_with`] and handed to [`SegmentSink::put`]; the recurrent snapshot is copied with
    /// [`Self::save_recurrent_to_with`] and handed to [`SegmentSink::state`]; [`SegmentSink::finish`] commits. The
    /// sink (and any writer thread behind it) owns the disk I/O and the archive lock. `between(self)` is invoked
    /// after every bounded GPU→host copy exactly as the two `_with` methods describe, so a scheduler can service
    /// another slot while the target is being copied.
    ///
    /// `owner` is the conversation owner stored in the archive entry, not the current request owner. The save is
    /// the live state and does not change the slot's prompt-cache snapshot or its marker, exactly like
    /// [`crate::slot_archive::Archive::save_segmented`].
    ///
    /// The caller's current slot is restored when this returns, on error and on unwind: the target slot is selected
    /// for each copy, and a `between` callback that selects another slot is followed by selecting the target again
    /// before the next copy. The callback must not change `slot`'s buffers, `pos` or `history` while the save runs.
    pub fn save_segmented_to<S: SegmentSink, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        owner: u64,
        sink: &mut S,
        between: &mut F,
    ) -> Result<()> {
        // Archive segments share the slot-file seam: under `--rpc` they would omit the workers' layers/KV.
        ensure!(self.rpc.is_empty(), "saving a slot does not work with --rpc");
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.save_segmented_to_owned(slot, owner, sink, between)
    }

    fn save_segmented_to_owned<S: SegmentSink, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        owner: u64,
        sink: &mut S,
        between: &mut F,
    ) -> Result<()> {
        let tokens = self.slot_tokens(slot).to_vec();
        ensure!(!tokens.is_empty(), "slot {slot} has no token history to save");
        ensure!(
            self.slot_pos(slot) == tokens.len(),
            "slot {slot}: pos {} but {} tokens in its history",
            self.slot_pos(slot),
            tokens.len()
        );
        sink.begin(&tokens, owner, self.slot_fingerprint(), self.slot_rope_offset(slot))?;

        let mut parent: Option<String> = None;
        for (index, chunk) in tokens.chunks(SEGMENT_TOKENS).enumerate() {
            let start = index * SEGMENT_TOKENS;
            let end = start + chunk.len();
            let mut payload = Vec::new();
            self.save_kv_segment_with(slot, start, end, &mut payload, between)?;
            parent = Some(sink.put(parent.as_deref(), chunk, &payload)?);
        }

        let mut state = Vec::new();
        self.save_recurrent_to_with(slot, &mut state, between)?;
        sink.state(&tokens, &state)?;
        sink.finish()?;
        Ok(())
    }

    /// Restore a `STRRSEG` v1 payload into `slot`'s saved buffers and return the bytes consumed.
    ///
    /// The saved buffers are filled and `saved_ple_prev` is set, but `saved_pos`, `saved_ids`, `history` and
    /// `saved_owner` are left for [`Self::finish_segmented_restore`], after every KV segment has also been installed.
    /// A corrupt header/count/length is rejected before any buffer is changed.
    pub fn restore_recurrent_from<R: Read>(&mut self, slot: usize, inp: &mut R) -> Result<u64> {
        self.restore_recurrent_from_with(slot, inp, &mut no_yield)
    }

    /// Resumable [`Self::restore_recurrent_from`]: `between(self)` runs after each at-most-64-MiB host→GPU chunk of
    /// the snapshot (at least once when the snapshot has buffers). The callback must not change `slot`'s saved
    /// buffers; the caller marks the target active/saving for the duration. The target slot is selected again before
    /// each copy.
    pub fn restore_recurrent_from_with<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        inp: &mut R,
        between: &mut F,
    ) -> Result<u64> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.read_recurrent_segment_with(slot, inp, between)
    }

    fn write_recurrent_segment_with<W: Write, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        out: &mut W,
        between: &mut F,
    ) -> Result<u64> {
        // The payload is the live state, captured into host memory: `save_state` would overwrite the prompt-cache
        // snapshot in `saved` and clear its marker (#73).
        let captured = self.capture_recurrent(slot, between)?;
        let header = RecurrentSegmentHeader {
            // PLE lives on one part of a split model; the single header field takes that part's live pair (what
            // `save_state` used to put in `saved_ple_prev` for every part).
            ple_prev: self
                .parts()
                .zip(&captured)
                .find(|(p, _)| p.ple_ring.is_some())
                .map_or(self.ple_prev, |(_, c)| c.ple_prev),
            parts: captured.iter().map(PartCapture::lengths).collect(),
        };
        let mut out = Count::new(out);
        write_recurrent_segment_header(&mut out, &header)?;
        for c in &captured {
            for b in &c.bufs {
                let mut done = 0;
                while done < b.len() {
                    let n = (b.len() - done).min(CHUNK);
                    out.write_all(&b[done..done + n])?;
                    done += n;
                }
            }
            // The capture yielded after every recurrent buffer; this is the part boundary the old writer had.
            between(self)?;
        }
        out.flush()?;
        Ok(out.count())
    }

    fn read_recurrent_segment_with<R: Read, F: FnMut(&mut GpuModel<'_>) -> Result<()>>(
        &mut self,
        slot: usize,
        inp: &mut R,
        between: &mut F,
    ) -> Result<u64> {
        let mut inp = Count::new(inp);
        let header = read_recurrent_segment_header(&mut inp)?;
        let n_parts = self.parts().count();
        ensure!(
            header.parts.len() == n_parts,
            "recurrent segment has {} parts, this model has {n_parts}",
            header.parts.len()
        );
        // A fresh model that never saved a state has no DeltaNet copies yet. Allocate the same set `save_state`
        // would, without overwriting the target's saved position/history/owner.
        self.ensure_saved_buffers()?;

        // Validate every count and length before the first copy, and record the bounded copies.
        let mut plan: Vec<CopyPlan> = Vec::new();
        let mut part_index = 0;
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            let bufs = p.slot();
            let described = &header.parts[part_index];
            ensure!(
                described.len() == bufs.len(),
                "recurrent segment part {part_index} has {} buffers, this model has {}",
                described.len(),
                bufs.len()
            );
            for (buffer_index, b) in bufs.iter().enumerate() {
                ensure!(
                    described[buffer_index] == b.len() as u64,
                    "recurrent segment part {part_index} buffer {buffer_index} has {} bytes, this model has {}",
                    described[buffer_index],
                    b.len()
                );
                push_copy_chunks(&mut plan, part_index, b, 0, b.len());
            }
            part_index += 1;
            q = p.next.as_deref_mut();
        }

        self.read_copies(slot, &plan, &mut inp, between)?;
        for part_index in 0..n_parts {
            self.use_slot(slot);
            self.part_mut(part_index)?.saved_ple_prev = header.ple_prev;
        }
        Ok(inp.count())
    }

    /// Complete a segmented restore: adopt `tokens` as the slot's history at position `tokens.len()`, set its owner
    /// and rope offset on every part, and install the recurrent snapshot loaded by [`Self::restore_recurrent_from`].
    ///
    /// A segmented restore has no full-slot header, so this is where the history marker (`saved_ids`), `saved_pos`,
    /// `history` and `saved_owner` are committed. The K/V rows must already be installed. After it returns, `pos`
    /// and `history` are consistent for the next prefill/decode.
    pub fn finish_segmented_restore(
        &mut self,
        slot: usize,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        rope_offset: i32,
    ) -> Result<()> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        ensure!(!tokens.is_empty(), "segmented restore has no tokens");
        ensure!(
            tokens.len() <= self.ctx,
            "segmented restore has {} tokens, --ctx is {}",
            tokens.len(),
            self.ctx
        );
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        guard.model.finish_segmented(slot, tokens, owner, conversation, rope_offset)
    }

    fn finish_segmented(
        &mut self,
        slot: usize,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        rope_offset: i32,
    ) -> Result<()> {
        // Reject a state that was never installed rather than letting `restore_state` find an empty snapshot.
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            let has_delta = p
                .layers
                .iter()
                .any(|l| matches!(l.mixer, super::Mixer::Delta { .. }));
            ensure!(
                !has_delta || !p.saved.is_empty(),
                "slot {slot}: no recurrent state restored (call restore_recurrent_from first)"
            );
            q = p.next.as_deref_mut();
        }

        let mut q = Some(&mut *self);
        let scope = Scope::new(owner, conversation);
        while let Some(p) = q {
            p.saved_pos = tokens.len();
            p.saved_ids = tokens.to_vec();
            p.history = tokens.to_vec();
            p.saved_scope = scope.clone();
            p.live_scope = scope.clone();
            p.rope_offset = rope_offset;
            q = p.next.as_deref_mut();
        }
        self.restore_state()
    }

    /// Restore a v2 entry from a [`SegmentSource`] into `slot`, yielding to `between` between bounded copies.
    ///
    /// This is the model-thread half of an asynchronous segmented restore: the source may be fed by a reader thread,
    /// but every host→GPU copy and the install still run here. `prepare_segmented_restore(slot, tokens.len(), false)`
    /// runs once before the first copy (an automatic restore never evicts a non-empty victim); the source must then
    /// cover `[0, tokens.len())` with contiguous ranges, followed by the recurrent snapshot.
    ///
    /// `between(self)` runs after each at-most-64-MiB copy and must not modify the target slot. The target is selected
    /// again before every copy because the callback may leave a different slot current; the caller's current slot is
    /// restored when the method returns. Any error clears the target slot before returning, so no partial state is
    /// ever left behind.
    pub fn restore_segmented_from<S, F>(
        &mut self,
        slot: usize,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        rope_offset: i32,
        source: &mut S,
        between: &mut F,
    ) -> Result<()>
    where
        S: SegmentSource,
        F: FnMut(&mut GpuModel<'_>) -> Result<()>,
    {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        ensure!(!tokens.is_empty(), "segmented restore has no tokens");
        ensure!(
            tokens.len() <= self.ctx,
            "segmented restore has {} tokens, --ctx is {}",
            tokens.len(),
            self.ctx
        );
        let prev = self.current_slot();
        self.use_slot(slot);
        let guard = SlotGuard { model: self, prev };
        let result = guard.model.restore_segmented_from_inner(
            slot,
            tokens,
            owner,
            conversation,
            rope_offset,
            source,
            between,
        );
        if result.is_err() {
            // A partially installed state must never be used; the caller falls back to prefill.
            if let Err(err) = guard.model.erase_slot(slot) {
                crate::say!("slot {slot}: clearing after a failed segmented restore: {err:#}");
            }
        }
        result
    }

    fn restore_segmented_from_inner<S, F>(
        &mut self,
        slot: usize,
        tokens: &[u32],
        owner: u64,
        conversation: Option<&str>,
        rope_offset: i32,
        source: &mut S,
        between: &mut F,
    ) -> Result<()>
    where
        S: SegmentSource,
        F: FnMut(&mut GpuModel<'_>) -> Result<()>,
    {
        // Capacity/unified growth first; never evicts. Tokens are already validated by the caller.
        self.prepare_segmented_restore(slot, tokens.len(), false)?;

        let mut next = 0usize;
        while let Some((start, end, payload)) = source.next()? {
            ensure!(
                start == next,
                "segmented source returned [{start}, {end}), expected it to start at {next}"
            );
            ensure!(end > start, "segmented source returned an empty range [{start}, {end})");
            ensure!(
                end <= tokens.len(),
                "segmented source returned [{start}, {end}) past the {} restored tokens",
                tokens.len()
            );
            self.use_slot(slot);
            let mut inp = &payload[..];
            let consumed = self.restore_kv_segment_with(slot, start, end, &mut inp, between)?;
            ensure!(
                consumed == payload.len() as u64,
                "KV segment [{start}, {end}) is {} bytes, {consumed} were consumed",
                payload.len()
            );
            next = end;
        }
        ensure!(
            next == tokens.len(),
            "segmented source covered {next} of {} tokens",
            tokens.len()
        );

        let state = source.state()?;
        self.use_slot(slot);
        let mut inp = &state[..];
        let consumed = self.restore_recurrent_from_with(slot, &mut inp, between)?;
        ensure!(
            consumed == state.len() as u64,
            "recurrent payload is {} bytes, {consumed} were consumed",
            state.len()
        );
        self.use_slot(slot);
        self.finish_segmented_restore(slot, tokens, owner, conversation, rope_offset)
    }

    /// Allocate the per-part saved buffers if they were not allocated yet, without touching the saved marker.
    fn ensure_saved_buffers(&mut self) -> Result<()> {
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            if p.saved.is_empty() {
                p.saved = super::alloc_saved(&*p.gpu, &p.layers, p.seqs.len() > 1)?;
            }
            q = p.next.as_deref_mut();
        }
        Ok(())
    }

    /// Clear `slot` and return how many tokens it held.
    pub fn erase_slot(&mut self, slot: usize) -> Result<usize> {
        self.check_reload()?;
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        let n = self.slot_tokens(slot).len();
        self.use_slot(slot);
        self.reset()?;
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            p.saved.clear();
            p.saved_pos = 0;
            p.saved_scope = Scope::default();
            p.live_scope = Scope::default();
            p.checkpoints.clear();
            p.saved_ple_prev = [-1, -1];
            q = p.next.as_deref_mut();
        }
        Ok(n)
    }

    /// Make `slot` able to hold `n` tokens: validate the context/budget, grow a unified slot when needed, and refuse
    /// (or reclaim empty victims, when `allow_evict`) exactly like [`Self::restore_slot_from`].
    ///
    /// This is the capacity half of a restore without reading a file: a segmented restore calls it before
    /// [`Self::restore_kv_segment`], which needs the rows `[0, n)` to exist. An automatic restore passes
    /// `allow_evict = false` and never touches a non-empty victim.
    pub fn prepare_segmented_restore(&mut self, slot: usize, n: usize, allow_evict: bool) -> Result<()> {
        ensure!(slot < self.slots(), "slot {slot} of {}", self.slots());
        ensure!(n > 0, "restored state has no tokens");
        ensure!(n <= self.ctx, "restored state has {n} tokens, --ctx is {}", self.ctx);
        self.use_slot(slot);
        let cap = self.kv_cap.get(slot).copied().unwrap_or(self.ctx);
        if self.kv_budget > 0 {
            // A restore is exact: grow only to the restored `n`, never by the proactive prefill step. One plan decides
            // the rounded target and the victims; an infeasible plan errors before any mutation.
            let plan = self.kv_plan_exact(slot, n)?;
            if plan.target > cap {
                let victims: Vec<usize> = plan.victims.iter().copied()
                    .filter(|&i| !self.slot_empty(i)).collect();
                if !victims.is_empty() && !allow_evict {
                    return Err(EvictionConflict { victims }.into());
                }
                // The target is not a victim of its own growth.
                let mut active = self.active.clone();
                active.resize(self.kv_cap.len(), false);
                if slot < active.len() { active[slot] = true; }
                self.set_active(&active);
                // Apply exactly the plan the preflight inspected (the other parts grow on the same capacities).
                // Automatic restore (`allow_evict=false`) uses the S5b save-first path; manual force=1 keeps its
                // documented best-effort eviction contract.
                return if allow_evict {
                    self.kv_need_plan_manual_restore(slot, n, Some(&plan))
                } else {
                    self.kv_need_plan(slot, n, Some(&plan))
                };
            }
            return Ok(());
        }
        self.kv_need(slot, n)?;
        Ok(())
    }

    /// The M-RoPE offset of slot `s` (0 for a plain text slot), read without switching slots.
    pub fn slot_rope_offset(&self, s: usize) -> i32 {
        if s == self.cur { self.rope_offset } else { self.seqs[s].rope }
    }

    fn slot_empty(&self, s: usize) -> bool {
        let q = &self.seqs[s];
        q.pos <= 1 && q.history.is_empty() && q.saved_ids.is_empty()
    }

    /// The model/layout identity a slot file is tied to. It must not depend on a slot's current KV capacity: under
    /// `--kv-unified` the capacities change as prompts grow, while the bytes per token do not.
    pub fn slot_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let c = &self.m.cfg;
        c.arch.hash(&mut h);
        for v in [c.n_layer, c.n_embd, c.n_vocab, c.n_head, c.n_head_kv, c.head_dim, c.n_rot, c.n_expert, c.n_expert_used,
                  c.n_ff, c.n_ff_exp, c.n_ff_shexp, c.ssm_d_inner, c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_conv,
                  c.hc_n, c.mhc_streams] {
            v.hash(&mut h);
        }
        c.mrope_sections.hash(&mut h);
        c.dflash.is_some().hash(&mut h);
        c.rope.base.to_bits().hash(&mut h);
        c.rope.n_rot.hash(&mut h);
        c.rope.freq_scale.to_bits().hash(&mut h);
        c.rope.ext_factor.to_bits().hash(&mut h);
        c.rope.corr.map(f32::to_bits).hash(&mut h);
        for (name, t) in &self.m.w.g.tensors {
            name.hash(&mut h);
            t.dims.hash(&mut h);
            t.ty.hash(&mut h);
            t.offset.hash(&mut h);
            t.file.hash(&mut h);
        }
        let mut p = Some(self);
        while let Some(q) = p {
            q.first.hash(&mut h);
            q.layers.len().hash(&mut h);
            for l in &q.layers {
                if let super::Mixer::Delta { conv, s, .. } = &l.mixer {
                    conv.first().map_or(0, |b| b.len()).hash(&mut h);
                    s.first().map_or(0, |b| b.len()).hash(&mut h);
                }
            }
            if let Some(m) = &q.mtp { m.saved_x.len().hash(&mut h); }
            if let Some(pr) = &q.ple_ring { pr[q.cur].0.len().hash(&mut h); }
            if let Some(qsa) = &q.qsa { qsa.ring[q.cur].len().hash(&mut h); }
            q.kv_bufs().len().hash(&mut h);
            for (b, rows) in q.kv_bufs() { (b.len() / rows.max(1)).hash(&mut h); }
            q.gpu.kv_words(q.ctx, q.m.cfg.head_dim).hash(&mut h);
            q.gpu.kv_words_v(q.ctx, q.m.cfg.head_dim).hash(&mut h);
            p = q.next.as_deref();
        }
        h.finish()
    }
}

/// Create the temp file next to `path` (`create_new`, `0600` on unix) and return its name.
fn create_tmp(path: &Path) -> Result<(PathBuf, File)> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let name = path.file_name().map_or_else(|| "slot".into(), |s| s.to_string_lossy().into_owned());
    let tmp = dir.join(format!(".{name}.{}.{stamp}.tmp", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let f = match opts.open(&tmp) {
        Ok(f) => f,
        Err(e) => return Err(e).with_context(|| format!("creating {}", tmp.display())),
    };
    Ok((tmp, f))
}

/// Removes a temporary staging file when it goes out of scope, on success and on every error path.
struct TempSlotFile(PathBuf);
impl Drop for TempSlotFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Spool a non-seekable slot stream to a temporary file so the complete snapshot can be validated before any
/// capacity change or buffer copy. The whole stream goes to disk, never to host RAM.
fn stage_slot_stream<R: Read>(inp: &mut R) -> Result<(TempSlotFile, File)> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "strata-slot-restore-{}-{stamp}.tmp",
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(&path)
        .with_context(|| format!("creating {}", path.display()))?;
    let guard = TempSlotFile(path);
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = inp.read(&mut buf).context("staging the slot stream")?;
        if n == 0 { break; }
        f.write_all(&buf[..n]).context("staging the slot stream")?;
    }
    f.flush().context("staging the slot stream")?;
    f.seek(SeekFrom::Start(0)).context("rewinding the staged slot stream")?;
    Ok((guard, f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn test_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("strata-slot-unit-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect()
    }

    /// The handle crosses threads, so the model thread can return it to the scheduler.
    #[test]
    fn async_save_handle_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<AsyncSave>();
    }

    /// Arbitrary bytes through several small chunks, with a capacity of 2, reassemble exactly.
    #[test]
    fn channel_writer_streams_whole_chunks_to_the_consumer() {
        let data = pattern(10_000);
        let (tx, rx) = sync_channel::<Chunk>(2);
        let mut w = ChannelWriter::new(tx, 64, Arc::new(AtomicBool::new(false)), SharedErr::default());
        let consumer = std::thread::spawn(move || {
            let mut out = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    Chunk::Data(v) => out.extend_from_slice(&v),
                    Chunk::End => break,
                }
            }
            out
        });
        w.write_all(&data).unwrap();
        w.finish().unwrap();
        assert_eq!(consumer.join().unwrap(), data);
    }

    /// A worker error is returned by `write`, not hidden behind the channel disconnect.
    #[test]
    fn channel_writer_propagates_the_worker_error() {
        let err = SharedErr::default();
        let (tx, rx) = sync_channel::<Chunk>(1);
        let e2 = err.clone();
        let worker = std::thread::spawn(move || {
            let _ = rx.recv();
            e2.set(&io::Error::new(io::ErrorKind::Other, "disk full"));
            drop(rx);
        });
        let mut w = ChannelWriter::new(tx, 8, Arc::new(AtomicBool::new(false)), err);
        let e = w.write_all(&[7u8; 1024]).unwrap_err();
        assert!(e.to_string().contains("disk full"), "{e}");
        worker.join().unwrap();
    }

    /// The reader thread produces many small chunks and the adapter returns them short-read by short-read.
    #[test]
    fn channel_reader_streams_chunks_to_eof() {
        let data = pattern(300);
        let (tx, rx) = sync_channel(1);
        let worker = spawn_reader(Cursor::new(data.clone()), tx, 7);
        let mut r = ChannelReader::new(rx);
        let mut out = Vec::new();
        let mut small = [0u8; 5];
        loop {
            let n = r.read(&mut small).unwrap();
            if n == 0 { break; }
            out.extend_from_slice(&small[..n]);
        }
        worker.join().unwrap();
        assert_eq!(out, data);
    }

    struct FailAfter { left: usize }
    impl Read for FailAfter {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            if self.left == 0 { return Err(io::Error::new(io::ErrorKind::Other, "read failed")); }
            let n = self.left.min(b.len());
            b[..n].fill(b'x');
            self.left -= n;
            Ok(n)
        }
    }

    /// A read error reaches the model side after the bytes that were read.
    #[test]
    fn channel_reader_propagates_a_read_error() {
        let (tx, rx) = sync_channel(2);
        let worker = spawn_reader(FailAfter { left: 3 }, tx, 2);
        let mut r = ChannelReader::new(rx);
        let mut out = Vec::new();
        let e = r.read_to_end(&mut out).unwrap_err();
        assert!(e.to_string().contains("read failed"), "{e}");
        assert_eq!(out, b"xxx");
        worker.join().unwrap();
    }

    /// The writer thread renames the temp file only after `End`, and returns the byte count.
    #[test]
    fn writer_thread_renames_only_after_end() {
        let d = test_dir("rename");
        let tmp = d.join(".s.tmp");
        let dst = d.join("s.bin");
        let f = File::create(&tmp).unwrap();
        let (mut w, save) = spawn_writer(f, tmp.clone(), dst.clone());
        w.write_all(b"abc").unwrap();
        w.write_all(b"def").unwrap();
        assert!(!dst.exists(), "renamed before the stream ended");
        w.finish().unwrap();
        assert_eq!(save.join().unwrap(), 6);
        assert_eq!(std::fs::read(&dst).unwrap(), b"abcdef");
        assert!(!tmp.exists(), "temp left after a successful save");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Dropping an unfinished save aborts it: temp removed, previous target untouched.
    #[test]
    fn writer_thread_abort_keeps_the_previous_target() {
        let d = test_dir("abort");
        let tmp = d.join(".s.tmp");
        let dst = d.join("s.bin");
        std::fs::write(&dst, b"old").unwrap();
        let f = File::create(&tmp).unwrap();
        let (mut w, save) = spawn_writer(f, tmp.clone(), dst.clone());
        w.write_all(b"partial").unwrap();
        drop(w);
        assert!(save.join().is_err(), "aborted save reported success");
        assert_eq!(std::fs::read(&dst).unwrap(), b"old");
        assert!(!tmp.exists(), "temp left after an aborted save");
        let _ = std::fs::remove_dir_all(&d);
    }

    // Segmented payload headers are pure CPU framing; these tests do not need a GPU.

    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// A `STRKVSEG` stream assembled without validation, for corrupt-header tests.
    fn kv_header_bytes(start: u64, end: u64, parts: &[Vec<u64>]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&KV_SEGMENT_MAGIC);
        v.extend_from_slice(&SEGMENT_VERSION.to_le_bytes());
        v.extend_from_slice(&start.to_le_bytes());
        v.extend_from_slice(&end.to_le_bytes());
        v.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for part in parts {
            v.extend_from_slice(&(part.len() as u32).to_le_bytes());
            for &row in part {
                v.extend_from_slice(&row.to_le_bytes());
            }
        }
        v
    }

    /// A `STRRSEG` stream assembled without validation, for corrupt-header tests.
    fn recurrent_header_bytes(ple_prev: [i64; 2], parts: &[Vec<u64>]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&RECURRENT_SEGMENT_MAGIC);
        v.extend_from_slice(&SEGMENT_VERSION.to_le_bytes());
        for value in ple_prev {
            v.extend_from_slice(&(value as u64).to_le_bytes());
        }
        v.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for part in parts {
            v.extend_from_slice(&(part.len() as u32).to_le_bytes());
            for &len in part {
                v.extend_from_slice(&len.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn kv_segment_header_round_trip() {
        let parts = vec![vec![128, 64], vec![256]];
        let mut buf = Vec::new();
        let payload_len = write_kv_segment_header(&mut buf, 10, 20, &parts).unwrap();
        assert_eq!(payload_len, (128 + 64 + 256) * 10);
        let header = read_kv_segment_header(&mut &buf[..]).unwrap();
        assert_eq!(
            header,
            KvSegmentHeader { start: 10, end: 20, parts: parts.clone(), payload_len }
        );

        // A model part with no attention layer describes zero buffers; the payload is then just the header.
        let mut buf = Vec::new();
        assert_eq!(write_kv_segment_header(&mut buf, 0, 8, &[vec![]]).unwrap(), 0);
        let header = read_kv_segment_header(&mut &buf[..]).unwrap();
        assert!(header.parts[0].is_empty());
        assert_eq!(header.payload_len, 0);
    }

    #[test]
    fn kv_segment_header_rejects_bad_magic_version_and_range() {
        let good = kv_header_bytes(0, 4, &[vec![128]]);

        let mut bad = good.clone();
        bad[0] ^= 0xff;
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("bad KV segment magic"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 8, SEGMENT_VERSION + 1);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("unsupported KV segment version"), "{err}");

        let mut bad = good.clone();
        put_u64(&mut bad, 20, 0);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("empty or reversed"), "{err}");

        let mut bad = good.clone();
        bad.truncate(bad.len() - 2);
        assert!(read_kv_segment_header(&mut &bad[..]).is_err());
    }

    #[test]
    fn kv_segment_header_rejects_bad_counts_and_lengths() {
        let good = kv_header_bytes(0, 4, &[vec![128, 256]]);

        let mut bad = good.clone();
        put_u32(&mut bad, 28, 0);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("parts"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 28, (MAX_SEGMENT_PARTS + 1) as u32);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("parts"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 32, (MAX_SEGMENT_BUFFERS + 1) as u32);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("buffers"), "{err}");

        let mut bad = good.clone();
        put_u64(&mut bad, 36, 0);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("zero row size"), "{err}");

        let mut bad = good.clone();
        put_u64(&mut bad, 36, MAX_SEGMENT_BUFFER_LEN + 1);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");

        // A payload length that does not fit u64 is rejected while reading the header.
        let bad = kv_header_bytes(0, 1 << 40, &[vec![MAX_SEGMENT_BUFFER_LEN]]);
        let err = read_kv_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    #[test]
    fn recurrent_segment_header_round_trip() {
        let header = RecurrentSegmentHeader {
            ple_prev: [-1, 0x1_0000_0002],
            parts: vec![vec![8, 16], vec![32]],
        };
        let mut buf = Vec::new();
        write_recurrent_segment_header(&mut buf, &header).unwrap();
        let got = read_recurrent_segment_header(&mut &buf[..]).unwrap();
        assert_eq!(got, header);
    }

    #[test]
    fn recurrent_segment_header_rejects_bad_magic_version_and_counts() {
        let good = recurrent_header_bytes([3, 4], &[vec![8]]);

        let mut bad = good.clone();
        bad[1] ^= 0xff;
        let err = read_recurrent_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("bad recurrent segment magic"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 7, SEGMENT_VERSION + 1);
        let err = read_recurrent_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("unsupported recurrent segment version"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 27, 0);
        let err = read_recurrent_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("parts"), "{err}");

        let mut bad = good.clone();
        put_u32(&mut bad, 27, (MAX_SEGMENT_PARTS + 1) as u32);
        assert!(read_recurrent_segment_header(&mut &bad[..]).is_err());

        let mut bad = good.clone();
        put_u32(&mut bad, 31, (MAX_SEGMENT_BUFFERS + 1) as u32);
        let err = read_recurrent_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("buffers"), "{err}");

        let mut bad = good.clone();
        put_u64(&mut bad, 35, MAX_SEGMENT_BUFFER_LEN + 1);
        let err = read_recurrent_segment_header(&mut &bad[..]).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");

        let mut bad = good.clone();
        bad.truncate(bad.len() - 1);
        assert!(read_recurrent_segment_header(&mut &bad[..]).is_err());
    }

    /// A buffer larger than one `CHUNK` becomes one copy per chunk, which is one `between` call per entry: the
    /// resumable variants cannot spend more than 64 MiB in a single uninterruptible copy.
    #[test]
    fn copy_plan_splits_a_multi_chunk_stream() {
        let len = 2 * CHUNK + 17;
        let buf = Buf::new(0, len, ());
        let mut plan = Vec::new();
        push_copy_chunks(&mut plan, 2, &buf, 3, len);

        assert_eq!(plan.len(), 3, "a {len}-byte copy is not split into one entry per chunk");
        assert!(plan.iter().all(|&(part, _, _, n)| part == 2 && n > 0 && n <= CHUNK));
        assert_eq!(plan.iter().map(|entry| entry.3).sum::<usize>(), len);
        assert_eq!(plan.iter().map(|entry| entry.2).collect::<Vec<_>>(), vec![3, 3 + CHUNK, 3 + 2 * CHUNK]);

        // An empty copy (a part with no buffers) yields no callback and no bytes.
        let mut empty = Vec::new();
        push_copy_chunks(&mut empty, 0, &buf, 0, 0);
        assert!(empty.is_empty());
    }

    /// A host-only copy target: every completed chunk is recorded with its part, buffer, offset and bytes, and
    /// every completed chunk also counts as one `between` turn, just as in the production executor.
    #[derive(Default)]
    struct RecordingTarget {
        puts: Vec<(usize, u64, usize, Vec<u8>)>,
        callbacks: usize,
    }

    impl CopyTarget for RecordingTarget {
        fn put_copy(&mut self, part: usize, buf: &Buf, offset: usize, bytes: &[u8]) -> Result<()> {
            self.puts.push((part, buf.addr(), offset, bytes.to_vec()));
            Ok(())
        }
        fn after_copy(&mut self) -> Result<()> { self.callbacks += 1; Ok(()) }
    }

    /// A synthetic v1 frame sequence, installed through the same plan helper and copy executor the production
    /// restore uses. Distinct buffer addresses identify the frames in the recorded chunk list.
    struct V1Frames {
        frames: Vec<(usize, u64, Vec<u8>)>,
        bytes: Vec<u8>,
    }

    impl V1Frames {
        fn new(frames: Vec<(usize, u64, Vec<u8>)>) -> Self {
            let bytes = frames.iter().flat_map(|(_, _, data)| data.iter().copied()).collect();
            Self { frames, bytes }
        }

        fn install<R: Read>(&self, inp: &mut R, target: &mut RecordingTarget) -> Result<()> {
            for (part, addr, data) in &self.frames {
                let b = Buf::new(*addr, data.len(), ());
                execute_copy_plan(&plan_v1_frame(*part, &b, data.len()), inp, target)?;
            }
            Ok(())
        }
    }

    fn assert_v1_round_trip(frames: &V1Frames, target: &RecordingTarget) {
        let big = &frames.frames[0].2;
        let big_buf = Buf::new(frames.frames[0].1, big.len(), ());
        let plan = plan_v1_frame(frames.frames[0].0, &big_buf, big.len());
        assert_eq!(plan.iter().map(|e| e.3).collect::<Vec<_>>(), vec![CHUNK, 17], "large frame is not bounded");
        assert_eq!(plan.iter().map(|e| e.2).collect::<Vec<_>>(), vec![0, CHUNK], "chunk offsets are wrong");
        assert!(plan.iter().all(|e| e.3 > 0 && e.3 <= CHUNK));
        assert!(target.puts.iter().all(|(_, _, _, v)| !v.is_empty() && v.len() <= CHUNK));
        // Two chunks for the large frame, one each for the small and KV frames, none for the empty frame.
        assert_eq!(target.callbacks, 4, "one yield per completed chunk, none for the empty frame");

        let mut got = Vec::new();
        for &(part, addr, ref data) in &frames.frames {
            let mut frame = Vec::new();
            let mut offset = 0usize;
            for &(p, a, off, ref v) in &target.puts {
                if a == addr {
                    assert_eq!(p, part, "chunk attributed to the wrong part");
                    assert_eq!(off, offset, "frame chunks must be contiguous from offset 0");
                    offset += v.len();
                    frame.extend_from_slice(v);
                }
            }
            assert_eq!(frame, *data, "frame bytes or order changed");
            got.extend_from_slice(&frame);
        }
        assert_eq!(got, frames.bytes, "the reassembled stream differs from the input");
    }

    /// A `CHUNK + 17` frame becomes two bounded copies with two yields; an empty frame allocates and yields
    /// nothing; the remaining frames keep their bytes and order. Both the sync `Cursor` and the async
    /// `ChannelReader` (fed by `spawn_reader` in small reads) must produce the same result.
    #[test]
    fn v1_restore_chunks_large_frames_and_preserves_frame_order() {
        let frames = V1Frames::new(vec![
            (0, 1, pattern(CHUNK + 17)),
            (0, 2, Vec::new()),
            (0, 3, pattern(9)),
            (1, 4, pattern(37)),
        ]);

        let mut target = RecordingTarget::default();
        frames.install(&mut Cursor::new(frames.bytes.clone()), &mut target).unwrap();
        assert_v1_round_trip(&frames, &target);

        let (tx, rx) = sync_channel(1);
        let worker = spawn_reader(Cursor::new(frames.bytes.clone()), tx, 997);
        let mut inp = ChannelReader::new(rx);
        let mut target = RecordingTarget::default();
        frames.install(&mut inp, &mut target).unwrap();
        drop(inp);
        worker.join().unwrap();
        assert_v1_round_trip(&frames, &target);
    }

    /// A short read or an injected error in the second chunk propagates; only the fully completed first chunk
    /// is put and yielded, and no later frame is consumed.
    #[test]
    fn v1_restore_propagates_short_reads_between_chunks() {
        let big = pattern(CHUNK + 17);
        let frames = V1Frames::new(vec![(0, 1, big.clone())]);

        let mut truncated = big;
        truncated.truncate(CHUNK + 3);
        let mut target = RecordingTarget::default();
        let e = frames.install(&mut Cursor::new(truncated), &mut target).unwrap_err();
        assert_eq!(e.downcast_ref::<io::Error>().map(|e| e.kind()), Some(io::ErrorKind::UnexpectedEof), "{e:#}");
        assert_eq!(target.puts.len(), 1, "the incomplete chunk was put");
        assert_eq!(target.puts[0].3.len(), CHUNK);
        assert_eq!(target.callbacks, 1, "the incomplete chunk yielded");

        let (tx, rx) = sync_channel(2);
        let worker = spawn_reader(FailAfter { left: CHUNK + 5 }, tx, 4096);
        let mut inp = ChannelReader::new(rx);
        let mut target = RecordingTarget::default();
        let e = frames.install(&mut inp, &mut target).unwrap_err();
        assert!(format!("{e:#}").contains("read failed"), "{e:#}");
        assert_eq!(target.puts.len(), 1, "the incomplete chunk was put");
        assert_eq!(target.callbacks, 1, "the incomplete chunk yielded");
        drop(inp);
        worker.join().unwrap();
    }

    // The preflight walker is pure framing, so these tests need no GPU.

    fn synthetic_layout() -> SlotFileLayout {
        SlotFileLayout {
            parts: vec![
                SlotPartLayout { recurrent: vec![8, 4], kv_rows: vec![10, 3] },
                SlotPartLayout { recurrent: vec![2], kv_rows: vec![15] },
            ],
        }
    }

    fn synthetic_tokens() -> Vec<u32> { vec![11, 22, 33] }

    /// Build a well-formed v1 stream for `layout`/`tokens`, with every frame and the footer exactly where the
    /// format says they are.
    fn synthetic_slot_bytes(layout: &SlotFileLayout, tokens: &[u32]) -> Vec<u8> {
        let header = SlotHeader {
            fingerprint: 7,
            n_tokens: tokens.len() as u64,
            rope_offset: 0,
            owner: 0,
            flags: 0,
            n_parts: layout.parts.len() as u32,
        };
        let mut out = Vec::new();
        slot_file::write_header(&mut out, &header, tokens).unwrap();
        for part in &layout.parts {
            slot_file::write_u64(&mut out, 0).unwrap();
            slot_file::write_u64(&mut out, 0).unwrap();
            slot_file::write_u32(&mut out, part.recurrent.len() as u32).unwrap();
            for &len in &part.recurrent {
                slot_file::write_u64(&mut out, len).unwrap();
                out.extend(std::iter::repeat(0xA5).take(len as usize));
            }
            slot_file::write_u32(&mut out, part.kv_rows.len() as u32).unwrap();
            for &row in &part.kv_rows {
                slot_file::write_u64(&mut out, row).unwrap();
                out.extend(std::iter::repeat(0x5A).take((row * tokens.len() as u64) as usize));
            }
        }
        let payload = out.len() as u64;
        slot_file::write_footer(&mut out, payload).unwrap();
        out
    }

    fn walk(layout: &SlotFileLayout, bytes: &[u8]) -> Result<()> {
        let mut cur = Cursor::new(bytes);
        let (header, tokens) = slot_file::read_header(&mut cur)?;
        validate_slot_stream(&mut cur, &header, tokens.len(), layout)
    }

    #[test]
    fn preflight_accepts_a_well_formed_slot_stream() {
        let layout = synthetic_layout();
        let bytes = synthetic_slot_bytes(&layout, &synthetic_tokens());
        walk(&layout, &bytes).unwrap();
    }

    #[test]
    fn preflight_rejects_truncated_payload_bad_footer_and_trailing_bytes() {
        let layout = synthetic_layout();
        let bytes = synthetic_slot_bytes(&layout, &synthetic_tokens());

        let mut truncated = bytes.clone();
        truncated.truncate(bytes.len() - 17);
        let err = walk(&layout, &truncated).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("reading footer magic"), "{msg}");
        assert!(msg.contains("failed to fill whole buffer"), "{msg}");

        let mut bad_magic = bytes.clone();
        let footer = bad_magic.len() - 16;
        bad_magic[footer] ^= 0xff;
        let err = walk(&layout, &bad_magic).unwrap_err();
        assert!(format!("{err:#}").contains("bad slot footer magic"), "{err:#}");

        let mut bad_len = bytes.clone();
        let len = bad_len.len() - 8;
        bad_len[len..].copy_from_slice(&u64::MAX.to_le_bytes());
        let err = walk(&layout, &bad_len).unwrap_err();
        assert!(format!("{err:#}").contains("does not match"), "{err:#}");

        let mut trailing = bytes.clone();
        trailing.extend_from_slice(b"garbage");
        let err = walk(&layout, &trailing).unwrap_err();
        assert!(format!("{err:#}").contains("trailing bytes after the footer"), "{err:#}");
    }

    #[test]
    fn preflight_rejects_a_layout_mismatch() {
        let layout = synthetic_layout();
        let tokens = synthetic_tokens();

        let mut wrong = synthetic_layout();
        wrong.parts[0].recurrent[0] += 1;
        let bytes = synthetic_slot_bytes(&wrong, &tokens);
        let err = walk(&layout, &bytes).unwrap_err();
        assert!(format!("{err:#}").contains("recurrent buffer"), "{err:#}");

        let mut wrong = synthetic_layout();
        wrong.parts[0].kv_rows[0] += 1;
        let bytes = synthetic_slot_bytes(&wrong, &tokens);
        let err = walk(&layout, &bytes).unwrap_err();
        assert!(format!("{err:#}").contains("KV row"), "{err:#}");

        let mut wrong = synthetic_layout();
        wrong.parts[1].recurrent.push(3);
        let bytes = synthetic_slot_bytes(&wrong, &tokens);
        let err = walk(&layout, &bytes).unwrap_err();
        assert!(format!("{err:#}").contains("recurrent buffers"), "{err:#}");
    }

    /// Host-only v2 serializer: a synthetic multi-part parked state goes through a test `SegmentSink` with
    /// 1024-token ranges and the exact `STRKVSEG`/`STRRSEG` payloads, with no GPU involved.
    #[test]
    fn parked_spill_serializer_writes_expected_segment_and_state_payloads() {
        use super::super::{ParkedSpillJob, PartCopy, Scope};
        use crate::gpu_model::SegmentSink;
        let n = 2050usize;
        let ids: Vec<u32> = (1000..1000 + n as u32).collect();
        let slot0 = vec![vec![0x11u8; 8], vec![0x22u8; 12]];
        let slot1 = vec![vec![0x33u8; 4]];
        let kv0 = vec![pattern(4 * n), pattern(2 * n)];
        let kv1 = vec![pattern(3 * n)];
        let parts = vec![
            PartCopy { ple_prev: [3, -4], rows: n, slot: slot0.clone(), kv: kv0.clone() },
            PartCopy { ple_prev: [3, -4], rows: n, slot: slot1.clone(), kv: kv1.clone() },
        ];
        let bytes = parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum();
        let job = ParkedSpillJob {
            ids: ids.clone(), scope: Scope::new(7, Some("conv-a")), parts,
            fingerprint: 0x5151_0000_0000_0042, rope_offset: 0, handle: Some(3), bytes,
        };
        #[derive(Default)]
        struct CollectSink {
            tokens: Vec<u32>, owner: u64, fingerprint: u64, rope_offset: i32,
            ranges: Vec<(usize, usize, Vec<u8>, Option<String>)>, state: Vec<u8>, finished: bool,
        }
        impl SegmentSink for CollectSink {
            fn begin(&mut self, tokens: &[u32], owner: u64, fingerprint: u64, rope_offset: i32) -> Result<()> {
                self.tokens = tokens.to_vec(); self.owner = owner; self.fingerprint = fingerprint; self.rope_offset = rope_offset; Ok(())
            }
            fn put(&mut self, parent: Option<&str>, tokens: &[u32], payload: &[u8]) -> Result<String> {
                let start = self.ranges.last().map_or(0, |x| x.1);
                let expected_parent = self.ranges.last().map(|x| x.3.clone().unwrap());
                assert_eq!(parent.map(str::to_string), expected_parent, "segment parent chain");
                let id = format!("seg-{:016x}", self.ranges.len());
                self.ranges.push((start, start + tokens.len(), payload.to_vec(), Some(id.clone())));
                Ok(id)
            }
            fn state(&mut self, _tokens: &[u32], payload: &[u8]) -> Result<()> { self.state = payload.to_vec(); Ok(()) }
            fn finish(&mut self) -> Result<()> { self.finished = true; Ok(()) }
        }
        let mut sink = CollectSink::default();
        write_parked_spill(&job, &mut sink, &|| false).unwrap();
        assert!(sink.finished);
        assert_eq!((sink.owner, sink.fingerprint, sink.rope_offset), (7, job.fingerprint, 0));
        assert_eq!(sink.tokens, ids);
        assert_eq!(sink.ranges.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(),
            vec![(0, 1024), (1024, 2048), (2048, 2050)], "1024-token segments in history order");
        for (start, end, payload, _) in &sink.ranges {
            let mut r = &payload[..];
            let header = read_kv_segment_header(&mut r).unwrap();
            assert_eq!((header.start, header.end), (*start as u64, *end as u64));
            assert_eq!(header.parts, vec![vec![4, 2], vec![3]]);
            let rows = end - start;
            let mut expected = Vec::new();
            expected.extend_from_slice(&kv0[0][4 * start..4 * end]);
            expected.extend_from_slice(&kv0[1][2 * start..2 * end]);
            expected.extend_from_slice(&kv1[0][3 * start..3 * end]);
            assert_eq!(r, &expected[..], "KV range payload bytes");
            assert_eq!(r.len() as u64, header.payload_len);
            let _ = rows;
        }
        let mut r = &sink.state[..];
        let header = read_recurrent_segment_header(&mut r).unwrap();
        assert_eq!(header.ple_prev, [3, -4]);
        assert_eq!(header.parts, vec![vec![8, 12], vec![4]]);
        let mut expected = Vec::new();
        for b in slot0.iter().chain(&slot1) { expected.extend_from_slice(b); }
        assert_eq!(r, &expected[..], "recurrent payload bytes");
        let bound = parked_spill_upper_bound(&job).unwrap();
        assert!(bound >= bytes as u64, "upper bound covers the payload");
    }

    /// Scoped v2 archive round-trip: the same host-only serializer commits through the existing async spill
    /// writer, lookup requires exact owner+conversation+rope and fingerprint, the entry validates on reopen, the
    /// bounded restore reader yields the same ranges/state, and the spill budget reservation is released on commit.
    #[test]
    fn parked_spill_v2_archive_round_trip_and_exact_scope() {
        use super::super::{ParkedSpillJob, PartCopy, Scope};
        use crate::gpu_model::SegmentSource;
        use crate::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES, start_async_segmented_spill_save, start_async_segmented_restore};
        let dir = test_dir("spill-archive");
        let cfg = ArchiveConfig { dir: dir.clone(), budget_bytes: RESERVE_BYTES + (64 << 20), min_tokens: 1, min_delta: 0, versions: 1 };
        let n = 2050usize;
        let ids: Vec<u32> = (2000..2000 + n as u32).collect();
        let fp = 0x5151_0000_0000_0042u64;
        let slot0 = vec![vec![0x41u8; 16], vec![0x42u8; 8]];
        let slot1 = vec![vec![0x43u8; 12]];
        let kv0 = vec![vec![0x51u8; 8 * n], vec![0x52u8; 4 * n]];
        let kv1 = vec![vec![0x53u8; 2 * n]];
        let parts = vec![
            PartCopy { ple_prev: [9, 10], rows: n, slot: slot0, kv: kv0 },
            PartCopy { ple_prev: [9, 10], rows: n, slot: slot1, kv: kv1 },
        ];
        let bytes = parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum();
        let job = ParkedSpillJob {
            ids: ids.clone(), scope: Scope::new(7, Some("conv-a")), parts,
            fingerprint: fp, rope_offset: 0, handle: Some(0), bytes,
        };
        let bound = parked_spill_upper_bound(&job).unwrap();
        let archive = Arc::new(Mutex::new(Archive::open(cfg.clone()).unwrap()));
        let (mut sink, writer) = start_async_segmented_spill_save(
            archive.clone(), 7, Some("conv-a"), "spill", &ids, fp, 0, bound,
        ).unwrap();
        write_parked_spill(&job, &mut sink, &|| false).unwrap();
        drop(sink);
        let entry = writer.join().unwrap();
        assert_eq!((entry.format, entry.n_tokens, entry.owner, entry.fingerprint), (2, n, 7, fp));
        assert_eq!(entry.conversation.as_deref(), Some("conv-a"));
        assert_eq!(entry.segments.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(),
            vec![(0, 1024), (1024, 2048), (2048, 2050)]);
        assert!(!archive.lock().unwrap().release_spill(&entry.id), "commit released the spill reservation");

        let mut a = archive.lock().unwrap();
        assert!(a.lookup_leased_conv(7, Some("conv-a"), &ids, n, fp, 4096).unwrap().is_some());
        assert!(a.lookup_leased_conv(7, None, &ids, n, fp, 4096).unwrap().is_none(), "unscoped miss");
        assert!(a.lookup_leased_conv(7, Some(""), &ids, n, fp, 4096).unwrap().is_none(), "empty conversation miss");
        assert!(a.lookup_leased_conv(7, Some("conv-b"), &ids, n, fp, 4096).unwrap().is_none(), "other conversation miss");
        assert!(a.lookup_leased_conv(8, Some("conv-a"), &ids, n, fp, 4096).unwrap().is_none(), "other owner miss");
        let plan = a.segmented_restore_plan(&entry).unwrap();
        assert_eq!((plan.tokens.as_slice(), plan.owner, plan.fingerprint, plan.rope_offset), (&ids[..], 7, fp, 0));
        assert_eq!(plan.conversation.as_deref(), Some("conv-a"));
        drop(a);

        let lease = archive.lock().unwrap().lease(&entry.id).unwrap();
        let (_plan, mut source, reader) = start_async_segmented_restore(archive.clone(), entry.clone(), Some(lease)).unwrap();
        let mut ranges = Vec::new();
        while let Some((start, end, payload)) = source.next().unwrap() {
            let mut r = &payload[..];
            let header = read_kv_segment_header(&mut r).unwrap();
            assert_eq!((header.start, header.end), (start as u64, end as u64));
            assert_eq!(header.parts, vec![vec![8, 4], vec![2]]);
            ranges.push((start, end));
        }
        assert_eq!(ranges, vec![(0, 1024), (1024, 2048), (2048, 2050)]);
        let state = source.state().unwrap();
        let mut r = &state[..];
        let header = read_recurrent_segment_header(&mut r).unwrap();
        assert_eq!(header.ple_prev, [9, 10]);
        assert_eq!(header.parts, vec![vec![16, 8], vec![12]]);
        assert_eq!(r.len(), 16 + 8 + 12);
        reader.join().unwrap();
        drop(archive);

        let mut reopened = Archive::open(cfg).unwrap();
        assert!(reopened.lookup_leased_conv(7, Some("conv-a"), &ids, n, fp, 4096).unwrap().is_some());
        assert!(reopened.lookup_leased_conv(7, Some("conv-b"), &ids, n, fp, 4096).unwrap().is_none());
        assert!(reopened.lookup_leased_conv(8, Some("conv-a"), &ids, n, fp, 4096).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
