mod common;
use rusting_strata::gguf::Gguf;
use rusting_strata::gpu_model::GpuModel;
use rusting_strata::model::Model;
use rusting_strata::slot_archive::{
    start_async_segmented_save, start_async_segmented_save_profiled, Archive, ArchiveConfig, IoDelay, SaveProfile,
};
use rusting_strata::slot_segments::SegmentStore;
use rusting_strata::tokenizer::Tokenizer;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Manual phase breakdown for the archive save. Run with:
/// `cargo test --release --test archive_phase_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn archive_phase_breakdown() {
    let _gpu = common::gpu_lock();
    let Some(path) = common::model_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let para = "A shared inference server keeps several conversations in GPU memory at once. Each slot owns its \
         attention keys and values, the recurrent state of its layers, and the token history. ";
    let mut text = String::new();
    while text.len() < 120_000 {
        text.push_str(para);
    }
    let ids = tok.encode(&text).unwrap();
    let ids = &ids[..ids.len().min(24_000)];
    eprintln!("prompt tokens: {}", ids.len());

    let Some((name, gpu)) = common::backends().into_iter().next() else { return };
    eprintln!("backend: {name}");
    let mut gm = GpuModel::load(&m, gpu, 32768, 0, 512 << 20, 0).unwrap();
    let t = Instant::now();
    gm.prefill(ids).unwrap();
    eprintln!("prefill: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let fingerprint = gm.slot_fingerprint();

    let t = Instant::now();
    let mut full = Vec::new();
    gm.save_slot_to(0, &mut full).unwrap();
    eprintln!("full stream GPU->host: {:.1} ms, {} bytes", t.elapsed().as_secs_f64() * 1e3, full.len());

    let t = Instant::now();
    let mut payloads = Vec::new();
    for start in (0..ids.len()).step_by(1024) {
        let end = (start + 1024).min(ids.len());
        let mut payload = Vec::new();
        gm.save_kv_segment(0, start, end, &mut payload).unwrap();
        payloads.push((start, end, payload));
    }
    let seg_bytes: usize = payloads.iter().map(|(_, _, p)| p.len()).sum();
    eprintln!("segments GPU->host: {:.1} ms, {} segments, {} bytes",
        t.elapsed().as_secs_f64() * 1e3, payloads.len(), seg_bytes);

    let t = Instant::now();
    let mut state = Vec::new();
    gm.save_recurrent_to(0, &mut state).unwrap();
    eprintln!("recurrent GPU->host: {:.1} ms, {} bytes", t.elapsed().as_secs_f64() * 1e3, state.len());

    let root = std::env::temp_dir().join(format!("strata-phase-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let t = Instant::now();
    let mut store = SegmentStore::open(root.join("segments")).unwrap();
    let mut parent: Option<String> = None;
    for (start, end, payload) in &payloads {
        let seg = store.put(fingerprint, parent.as_deref(), &ids[*start..*end], payload).unwrap();
        parent = Some(seg.id);
    }
    eprintln!("segment store disk: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    let state_path = root.join("state.bin");
    let mut f = std::fs::File::create(&state_path).unwrap();
    f.write_all(&state).unwrap();
    f.sync_all().unwrap();
    eprintln!("state file write+sync: {:.1} ms, {} bytes", t.elapsed().as_secs_f64() * 1e3, state.len());

    let t = Instant::now();
    let mut archive = Archive::open(ArchiveConfig {
        dir: root.join("archive"), budget_bytes: 8 << 30, min_tokens: 64, min_delta: 1, versions: 1,
    }).unwrap();
    let entry = archive.save_segmented(&mut gm, 0, 0, "phase-bench").unwrap();
    eprintln!("archive save_segmented total: {:.1} ms, entry {} bytes, {} segments",
        t.elapsed().as_secs_f64() * 1e3, entry.bytes, entry.segments.len());

    let async_archive = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
        dir: root.join("archive-async"), budget_bytes: 8 << 30, min_tokens: 64, min_delta: 1, versions: 1,
    }).unwrap()));
    let t = Instant::now();
    let (mut sink, handle) = start_async_segmented_save(async_archive.clone(), 0, "async-phase").unwrap();
    gm.save_segmented_to(0, 0, &mut sink, &mut |_| Ok(())).unwrap();
    let gpu_and_send = t.elapsed();
    let async_entry = handle.join().unwrap();
    eprintln!("archive async save: gpu+send {:.1} ms, total {:.1} ms, entry {} bytes",
        gpu_and_send.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, async_entry.bytes);
    eprintln!("summary: full={} segments={} state={} entry={}", full.len(), seg_bytes, state.len(), entry.bytes);

    drop(gm);
    let _ = std::fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------------------------------------
// Issue #53 measurement-first baseline: profile the automatic async save under a long-context q8 workload,
// with real I/O and with a deterministic slow-I/O fixture injected at the archive boundary. Measurement only:
// this test does not change the save path, the scheduler, or any production archive.
// ---------------------------------------------------------------------------------------------------------

const WARMUPS: usize = 2;
const MEASURED: usize = 5;

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() { return 0.0; }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((p * (v.len() - 1) as f64).round() as usize).min(v.len() - 1);
    v[idx]
}

fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1e3 }
fn ns(v: u64) -> f64 { v as f64 / 1e6 }

#[test]
#[ignore]
fn archive_async_phase_profile() {
    let _gpu = common::gpu_lock();
    let Some(path) = common::model_path() else { return };
    eprintln!("MODEL {}", path.display());
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    let Some((name, gpu)) = common::backends().into_iter().next() else { return };
    eprintln!("BACKEND {name}");

    let mut gm = GpuModel::load(&m, gpu, 524288, 2048, 512 << 20, 0).unwrap();
    let n_tokens: usize = std::env::var("STRATA_BENCH_TOKENS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(220_075);
    // Deterministic synthetic history: no tokenizer dependency, exactly `n_tokens` ids.
    let ids: Vec<u32> = (0..n_tokens).map(|i| (i.wrapping_mul(7919) % 32000) as u32 + 1).collect();
    eprintln!("PREFILL tokens={}", ids.len());
    let t = Instant::now();
    gm.prefill(&ids).unwrap();
    eprintln!("PREFILL ms={:.1}", ms(t.elapsed()));
    assert_eq!(gm.slot_tokens(0).len(), ids.len());

    let slow = IoDelay { segment_ms: 10, state_ms: 50, commit_ms: 50 };
    let conditions = [("real", IoDelay::ZERO), ("slow", slow)];
    // The archive filesystem is /mnt, not the 24 GB /tmp tmpfs: a 220k-token save writes hundreds of MB.
    let root = PathBuf::from("/mnt/rustingstrata/bench-53-tmp")
        .join(format!("async-phase-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    for (label, delay) in conditions {
        eprintln!("CONDITION {label} segment_ms={} state_ms={} commit_ms={}",
            delay.segment_ms, delay.state_ms, delay.commit_ms);
        let mut series: Vec<(&'static str, Vec<f64>)> = Vec::new();
        for rep in 0..(WARMUPS + MEASURED) {
            let dir = root.join(format!("{label}-{rep}"));
            std::fs::create_dir_all(&dir).unwrap();
            let archive = Arc::new(Mutex::new(Archive::open_with_io_delay(ArchiveConfig {
                dir: dir.clone(), budget_bytes: 16 << 30, min_tokens: 64, min_delta: 1, versions: 1,
            }, delay).unwrap()));

            let t_total = Instant::now();
            let (mut sink, writer, profile) =
                start_async_segmented_save_profiled(archive, 0, None, "phase-profile").unwrap();
            let t_send = Instant::now();
            gm.save_segmented_to(0, 0, &mut sink, &mut |_| Ok(())).unwrap();
            let gpu_send = t_send.elapsed();
            drop(sink);
            let t_join = Instant::now();
            let entry = writer.join().unwrap();
            let join = t_join.elapsed();
            let total = t_total.elapsed();
            let p: SaveProfile = profile.lock().unwrap().clone();
            assert_eq!(p.entry_bytes, entry.bytes);
            assert_eq!(p.entry_segments, entry.segments.len());

            eprintln!(
                "PROFILE cond={label} rep={rep} phase={} gpu_send_ms={:.3} total_ms={:.3} join_ms={:.3} \
                 entry_bytes={} segments={} begin_wait_ms={:.3} begin_hold_ms={:.3} \
                 seg_wait_ms={:.3} seg_hold_ms={:.3} seg_hold_max_ms={:.3} \
                 state_wait_ms={:.3} state_hold_ms={:.3} finish_wait_ms={:.3} finish_hold_ms={:.3} \
                 ch_seg_count={} ch_seg_full={} ch_seg_block_ms={:.3} ch_state_full={} ch_finish_full={} \
                 high_water={} finish_send_ms={:.3} ack_ms={:.3}",
                if rep < WARMUPS { "warmup" } else { "measured" },
                ms(gpu_send), ms(total), ms(join), p.entry_bytes, p.entry_segments,
                ns(p.begin.wait_ns), ns(p.begin.hold_ns),
                ns(p.segment.wait_ns), ns(p.segment.hold_ns), ns(p.segment.hold_max_ns),
                ns(p.state.wait_ns), ns(p.state.hold_ns),
                ns(p.finish.wait_ns), ns(p.finish.hold_ns),
                p.ch_segment.count, p.ch_segment.full_events, ns(p.ch_segment.blocked_ns),
                p.ch_state.full_events, p.ch_finish.full_events,
                p.high_water, ns(p.finish_send_ns), ns(p.ack_wait_ns),
            );
            if rep >= WARMUPS {
                let vals = [
                    ("total_ms", ms(total)), ("gpu_send_ms", ms(gpu_send)), ("join_ms", ms(join)),
                    ("ack_ms", ns(p.ack_wait_ns)), ("seg_hold_ms", ns(p.segment.hold_ns)),
                    ("seg_hold_max_ms", ns(p.segment.hold_max_ns)), ("finish_hold_ms", ns(p.finish.hold_ns)),
                    ("ch_seg_block_ms", ns(p.ch_segment.blocked_ns)), ("high_water", p.high_water as f64),
                    ("seg_full", p.ch_segment.full_events as f64),
                ];
                for (k, v) in vals {
                    if let Some((_, s)) = series.iter_mut().find(|(name, _)| *name == k) { s.push(v); }
                    else { series.push((k, vec![v])); }
                }
            }
        }
        for (k, v) in &series {
            eprintln!("AGG cond={label} metric={k} p50={:.3} p95={:.3} max={:.3}",
                percentile(v, 0.5), percentile(v, 0.95), percentile(v, 1.0));
        }
        assert!(series.iter().all(|(_, v)| v.len() == MEASURED));
    }
    drop(gm);
    let _ = std::fs::remove_dir_all(&root);
}
