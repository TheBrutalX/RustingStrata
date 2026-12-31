mod common;
use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, ops, tokenizer::Tokenizer};

/// GPU forward matches the CPU reference per position, with all routed experts on the CPU and with the default placement.
#[test]
fn gpu_forward_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    // The bound is set for the default model. The 30B with its Q2_K experts on the CPU lands 12% of the logit range
    // off at the first token (3% with the experts on the GPU); the argmax still agrees.
    let tol = if common::is_default_model(&p) { 0.05 } else { 0.15 };

    for (margin, (bk, gpu)) in [usize::MAX / 2, 512 << 20].into_iter().flat_map(|mg| common::backends().into_iter().map(move |b| (mg, b))) {
        eprintln!("backend {bk}, margin {margin}");
        let explicit = gpu.moe_explicit_handoff() && m.cfg.is_moe();
        let mut gm = GpuModel::load(&m, gpu, 256, 0, margin, 0).unwrap();
        let fast = gm.expert_fast_path();
        let t0 = std::time::Instant::now();
        for (i, (&t, w)) in ids.iter().zip(&want).enumerate() {
            let got = gm.step(t).unwrap();
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("pos {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(w));
            // A different argmax is allowed only where the CPU scores the GPU's choice within its own error of the
            // CPU's: Qwen4's first token is a near-tie (CPU gap 0.0004) that HIP and Vulkan resolve differently.
            let (ga, wa) = (ops::argmax(&got), ops::argmax(w));
            assert!(ga == wa || w[ga] >= w[wa] - 2.0 * diff, "pos {i}: argmax {ga} vs CPU {wa} too far in CPU logits");
            assert!(diff <= tol * range, "pos {i}: {diff} vs range {range}");
        }
        if explicit {
            assert_eq!(gm.mailbox_writes.get() == 0, fast, "resident experts bypass the mailbox");
            assert_eq!(gm.mailbox_reads.get() == 0, fast, "partial placement consumes the routes");
            if fast { assert_eq!(gm.misses, 0); }
        }
        eprintln!("{} tokens in {:?} (CPU {:?}), expert hits {} misses {}", ids.len(), t0.elapsed(), gm.cpu_time, gm.hits, gm.misses);
    }
    assert_eq!(tok.decode(&[ops::argmax(want.last().unwrap()) as u32]).unwrap().trim(), "Paris");
}

/// Chunked prefill (several chunks, tail chunk shorter) matches the CPU f32 reference at the last prompt token and at
/// the decode step after it. Token-by-token GPU decode is the yardstick for the error it may have: its int8
/// activations drift further from f32 over a long prompt than the f16 prefill GEMMs do.
#[test]
fn prefill_matches_reference() {
    let _gpu = common::gpu_lock();
    // Place experts in layer order, not from the routing profile that every earlier run rewrites (with it the
    // decode yardstick, and so this test's outcome, depended on what ran before).
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let text = "Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type safety, \
                and concurrency. It enforces memory safety, meaning that all references point to valid memory, without \
                a garbage collector. To simultaneously enforce memory safety and prevent data races, its borrow checker \
                tracks the object lifetime of all references in a program during compilation. Rust was influenced by";
    let ids = tok.encode(text).unwrap();
    assert!(ids.len() > 64, "{} tokens", ids.len());
    let mut st = State::new(&m.cfg);
    let mut cpu = Vec::new();
    for &t in &ids { cpu = m.step(&mut st, t); }
    let next = ops::argmax(&cpu) as u32;
    let cpu2 = m.step(&mut st, next);
    let chunk = std::env::var("CHUNK").map_or(48, |v| v.parse().unwrap());
    // The default model's int8 prefill GEMMs stay within 1.5x its decode error; low-bit models add their own noise.
    let slack = if common::is_default_model(&p) { 1.5 } else { 3.0 };
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        // TU11x's dp4a path also takes IQ2_XS to the int8 GEMM, which int8 tensor cores keep on f16: on a GTX 1660 SUPER
        // the next step's prefill error is 1.64x its decode error (2.20 against 1.34), 1.45x with IQ2_XS on f16 and 1.12x
        // with no int8 GEMM, with the experts in layer order.
        let slack = if gpu.mmq(rusting_strata::quant::GgmlType::IQ2XS) { f32::max(slack, 2.0) } else { slack };
        let mut gm = GpuModel::load(&m, gpu, 512, chunk, 512 << 20, 0).unwrap();
        // Fixed expert placement: adaptive moves change the decode yardstick from run to run (it differed inside the
        // full suite and failed once).
        gm.adapt_every = 0;
        let t0 = std::time::Instant::now();
        let pre = gm.prefill(&ids).unwrap();
        eprintln!("prefill {} tokens in {:?}", ids.len(), t0.elapsed());
        let pre2 = gm.step(next).unwrap();
        gm.reset().unwrap();
        let mut dec = Vec::new();
        for &t in &ids { dec = gm.step(t).unwrap(); }
        let dec2 = gm.step(next).unwrap();
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        for (name, pf, dc, want) in [("last prompt token", &pre, &dec, &cpu), ("next step", &pre2, &dec2, &cpu2)] {
            let (dp, dd) = (diff(pf, want), diff(dc, want));
            eprintln!("{name}: argmax prefill {} decode {} CPU {}, max |dlogit| prefill {dp:.4} decode {dd:.4}",
                      ops::argmax(pf), ops::argmax(dc), ops::argmax(want));
            // A different argmax is allowed only where the CPU scores the GPU's choice within its own error of
            // the CPU's: low-bit models leave near-ties (seen on IQ1 Flint's next-step logits).
            let best = ops::argmax(want);
            for (g, d) in [(pf, dp), (dc, dd)] {
                if ops::argmax(g) != best {
                    assert!(want[ops::argmax(g)] >= want[best] - 2.0 * d,
                            "{name}: argmax {} vs CPU {best} too far in CPU logits", ops::argmax(g));
                }
            }
            // int8 MMQ prefill GEMMs (3754e65) quantize activations, decode does not: allow 1.5x (seen 1.17x).
            assert!(dp <= (slack * dd).max(0.5), "{name}: prefill error {dp} above {slack}x decode error {dd}");
        }
    }
}

/// GPU MTP draft head matches `Model::mtp_step` per position (prompt plus a few greedy tokens). Both get the GPU's
/// hidden state, so the check covers the head alone, not the main model's drift. One position may miss: a near-tie in
/// the head's expert routing sometimes picks a different expert on the two sides (|dlogit| ~1.1, seen on 0991789 too).
/// No experts resident: with a VRAM margin, which experts run on the GPU depends on free VRAM (the second backend sees
/// less while the first one's context lives), so the hidden states and the near-ties moved between backends and runs.
#[test]
fn mtp_draft_matches_reference() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    draft_matches_reference(&m, &Tokenizer::from_gguf(&g).unwrap());
}

fn draft_matches_reference(m: &Model, tok: &Tokenizer) {
    use rusting_strata::model::Mtp;
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(m, gpu, 256, 0, usize::MAX / 2, 1).unwrap();
        let mut ids = tok.encode("The capital of France is").unwrap();
        let (mut st, mut mtp) = (State::new(&m.cfg), Mtp::default());
        let mut bad = 0;
        for i in 0..ids.len() + 4 {
            let logits = m.step(&mut st, ids[i]);
            gm.step(ids[i]).unwrap();
            if i + 1 == ids.len() { ids.push(ops::argmax(&logits) as u32); }
            let want = m.mtp_step(&mut mtp, &gm.hidden().unwrap(), ids[i + 1]).0;
            let got = gm.mtp_draft(ids[i + 1], 0).unwrap();
            let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("pos {i}: draft {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(&want));
            if ops::argmax(&got) != ops::argmax(&want) || diff > 0.05 * range { bad += 1; }
        }
        assert!(bad <= 1, "{bad} positions differ");
    }
}

/// The draft after a batched prefill matches `Model::mtp_step` stepped over the same prompt: the prefill fills the
/// draft block's K/V itself (plain in a rotated dense file, see `config::Hadamard`). The CPU side pairs each prompt
/// token with its own hidden state before it, and the final draft gets the GPU's last hidden state.
#[test]
fn mtp_draft_after_prefill_matches_reference() {
    use rusting_strata::model::Mtp;
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let ids = Tokenizer::from_gguf(&g).unwrap().encode("The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 64, usize::MAX / 2, 1).unwrap();
        gm.short = 0; // the chunked prefill, not `step_all`
        let next = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let hid = gm.hidden().unwrap();
        let got = gm.mtp_draft(next, 0).unwrap();
        let (mut st, mut mtp, mut prev) = (State::new(&m.cfg), Mtp::default(), None);
        for &t in &ids {
            let (_, x) = m.step_h(&mut st, t);
            if let Some(h) = prev.replace(x) { m.mtp_step(&mut mtp, &h, t); }
        }
        let want = m.mtp_step(&mut mtp, &hid, next).0;
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("{bk}: {} prompt tokens, draft {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ids.len(), ops::argmax(&got), ops::argmax(&want));
        assert!(ops::argmax(&got) == ops::argmax(&want) && diff <= 0.05 * range, "{bk}: the draft after prefill differs");
    }
}

/// `verify` on several tokens matches the same tokens stepped one by one after `restore_state`, and the restored
/// state replays bit for bit (rollback for rejected drafts).
#[test]
fn verify_matches_steps() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        let (pre, rest) = ids.split_at(ids.len() - 4);
        for &t in pre { gm.step(t).unwrap(); }
        gm.save_state().unwrap();
        let mut seq = vec![];
        for &t in rest { seq.push(gm.step(t).unwrap()); }
        gm.restore_state().unwrap();
        assert_eq!(gm.step(rest[0]).unwrap(), seq[0], "replay after restore");
        for nt in [4, 2] {
            gm.restore_state().unwrap();
            let got = gm.verify(&rest[..nt]).unwrap();
            for (t, (g, w)) in got.iter().zip(&seq).enumerate() {
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("nt {nt} token {t}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
                assert_eq!(ops::argmax(g), ops::argmax(w), "nt {nt} token {t}");
                assert!(diff <= 0.01 * range, "nt {nt} token {t}: {diff} vs range {range}");
            }
            assert_eq!(gm.pos, pre.len() + nt);
            // State after verify continues like the stepped one.
            let next = gm.step(rest.get(nt).copied().unwrap_or(rest[0])).unwrap();
            if nt < rest.len() {
                let diff = next.iter().zip(&seq[nt]).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("nt {nt} next step max |dlogit| {diff:.4}");
                assert_eq!(ops::argmax(&next), ops::argmax(&seq[nt]));
            }
        }
    }
}

/// `verify` rows are bit for bit the same however the tokens are cut into forwards (one at a time, 4 at a time, all
/// at once), so prefill and drafts may use any row count without changing greedy output.
#[test]
fn verify_rows_any_chunking() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris, the capital of Spain is Madrid, and the capital of Italy is Rome.").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        let ids = &ids[..ids.len().min(2 * gm.tmax())];
        let mut runs = vec![];
        for n in [1, 4, gm.tmax()] {
            gm.reset().unwrap();
            runs.push(ids.chunks(n).flat_map(|ch| gm.verify(ch).unwrap()).collect::<Vec<_>>());
        }
        eprintln!("{bk}: {} tokens, tmax {}", ids.len(), gm.tmax());
        assert!(runs[1] == runs[0] && runs[2] == runs[0], "{bk}: verify rows depend on the chunking");
    }
}

/// Greedy decoding with MTP speculation (`spec_step`, k = 1 to 3) gives the same tokens as plain steps. Same instance and fixed
/// expert placement, so both runs see the same numerics.
#[test]
fn mtp_spec_matches_greedy() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    spec_matches_greedy(&m, &Tokenizer::from_gguf(&g).unwrap());
}

/// Flash-Next (hyper-connections, PLE, QSA with top_k lowered so that it selects) with its companion draft head: the
/// GPU draft matches the CPU one, and drafted decode gives the plain greedy tokens (rollback of the PLE context and
/// the QSA key ring after rejected drafts).
#[test]
fn qwen4exp_mtp_matches() {
    let _gpu = common::gpu_lock();
    let d = std::path::Path::new("/mnt/ollama/qwen4exp");
    let (p, a) = (d.join("Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), d.join("mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"));
    if !p.exists() || !a.exists() { return }
    let (g, ag) = (Gguf::open(&p).unwrap(), Gguf::open(&a).unwrap());
    let mut m = Model::load_with_aux(&g, Some(&ag), &[]).unwrap();
    m.cfg.idx_top_k = 8;
    let tok = Tokenizer::from_gguf(&g).unwrap();
    draft_matches_reference(&m, &tok);
    spec_matches_greedy(&m, &tok);
}

/// Released Qwen4-35B-A3B with its in-file MTP block: GPU logits match the CPU reference (steps, verify, chunked
/// prefill), and drafted decode gives the plain greedy tokens.
#[test]
fn qwen4_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris. The capital of").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
        gm.reset().unwrap();
        let n = ids.len().min(gm.tmax());
        got.extend(gm.verify(&ids[..n]).unwrap());
        gm.reset().unwrap();
        gm.short = 0;
        got.push(gm.prefill(&ids).unwrap());
        for (i, (g, w)) in got.iter().zip(want.iter().chain(&want[..n]).chain(want.last())).enumerate() {
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk} row {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
            assert!(w[ops::argmax(g)] >= w[ops::argmax(w)] - 2.0 * diff, "row {i}");
            assert!(diff <= 0.1 * range, "row {i}: {diff} vs range {range}");
        }
    }
    spec_matches_greedy(&m, &tok);
}

/// An image prompt drops the MTP head. The states the prompt cache kept with it (a parked system prompt, the stash)
/// hold the head's buffers, so they must not come back after that: a prompt that starts with such a system prompt
/// failed with "saved state does not fit". The image prompt (here without images) gets the logits of a fresh prefill.
#[test]
fn qwen4_image_prompt_after_cached_system_prompts() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let (a, b) = (enc("<|im_start|>system\nYou are a tutor.<|im_end|>\n"), enc("<|im_start|>system\nYou are a pirate.<|im_end|>\n"));
    let user = enc("<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n");
    let qa = [&a[..], &user].concat();
    let prompt = rusting_strata::vision::Prompt { ids: qa.clone(), positions: (0..qa.len() as i32).map(|i| [i; 4]).collect(),
        images: vec![], next_position: qa.len() as i32 };
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        for s in [&a, &b] { gm.prefill_cached(&[&s[..], &user].concat(), s.len(), s.len()).unwrap(); }
        let (got, _) = gm.prefill_image_with(&prompt, &[], &[], a.len(), &mut |_| Ok(())).unwrap();
        gm.reset().unwrap();
        let want = gm.prefill_image(&prompt, &[]).unwrap();
        let diff = got.iter().zip(&want).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
        eprintln!("{bk}: max |dlogit| {diff}");
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "{bk}");
        assert!(diff < 1e-2, "{bk}: {diff}");
        gm.prefill_cached(&[&b[..], &user].concat(), b.len(), b.len()).unwrap();
    }
}

/// An image prompt sets the MTP head aside while its rows run. That drops the states whose buffers the head's
/// absence changes, but it used to drop **every parked state in the process**, so one conversation sending an image
/// emptied the prefix cache of every other conversation on the server. A state whose buffers no longer fit is now
/// skipped rather than chosen and restored, and stays parked for the text prompt whose shape does fit: the prompt
/// that follows an image reuses the prefix its own conversation parked before it.
#[test]
fn qwen4_an_image_prompt_keeps_another_conversations_parked_state() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let sys = enc("<|im_start|>system\nYou are a tutor.<|im_end|>\n");
    let ask_a = enc("<|im_start|>user\nTell me about rivers.<|im_end|>\n<|im_start|>assistant\n");
    let ask_b = enc("<|im_start|>user\nTell me about mountains.<|im_end|>\n<|im_start|>assistant\n");
    let more = enc("<|im_start|>user\nAnd one line more.<|im_end|>\n<|im_start|>assistant\n");
    // Conversation A's parked prefix, and the turn that parks it.
    let a_keep = [&sys[..], &ask_a[..]].concat();
    let a_tokens = [&a_keep[..], &more[..]].concat();
    let b_keep = [&sys[..], &ask_b[..]].concat();
    let b_tokens = [&b_keep[..], &more[..]].concat();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        // A saves its prefix, then a different prompt parks it (`cache_begin` parks the state it does not continue).
        gm.prefill_cached(&a_tokens, sys.len(), a_keep.len()).unwrap();
        gm.prefill_cached(&b_tokens, sys.len(), b_keep.len()).unwrap();
        // Another conversation sends an image: the head goes aside for its rows.
        let prompt = rusting_strata::vision::Prompt { ids: b_tokens.clone(), positions: (0..b_tokens.len() as i32).map(|i| [i; 4]).collect(),
            images: vec![], next_position: b_tokens.len() as i32 };
        gm.prefill_image_with(&prompt, &[], &[], b_keep.len(), &mut |_| Ok(())).unwrap();
        // A's next turn takes the head back and reuses A's prefix: the image dropped nothing of A's.
        let (_, reused) = gm.prefill_cached(&a_tokens, sys.len(), a_keep.len()).unwrap();
        eprintln!("{bk}: reused {reused} of {} after another conversation's image prompt", a_keep.len());
        assert_eq!(reused, a_keep.len(), "{bk}: the parked prefix survived another conversation's image prompt");
    }
}

/// Qwen4 (hyper-connections, PLE, QSA) in `--parallel` slots: `step_rows` over three slots gives each slot the tokens
/// and logits it gets alone in one slot. Slot 2's prompt passes 2052 positions, where QSA starts selecting blocks, so
/// each row's PLE ring, QSA ring and pooled keys must be its own slot's. Also with the layers split in two parts.
#[test]
fn qwen4_slots_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let long = "The river bends twice before the old mill, where the miller keeps a ledger of every sack of grain. ".repeat(110);
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", long.as_str()].iter().map(|s| tok.encode(s).unwrap()).collect();
    assert!(prompts[2].len() > 2100, "long prompt: {} tokens", prompts[2].len());
    let plan: [&[usize]; 5] = [&[0, 1, 2], &[0, 1, 2], &[0, 2], &[1, 2], &[0, 1, 2]];
    // One device, then the layers split in two parts on the same GPU: each part hands the next every row's
    // hyper-connection streams and PLE input.
    for (split, (bk, gpu)) in [false, true].into_iter().flat_map(|sp| common::backends().into_iter().map(move |b| (sp, b))) {
        let mut gm = if split {
            let second = common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
            // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
            unsafe { std::env::set_var("STRATA_EXPERT_MB", "1024") };
            let gm = GpuModel::load_split(&m, vec![gpu, second], 4096, 512, 512 << 20, 0, 3);
            unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
            gm.unwrap()
        } else {
            GpuModel::load_slots(&m, gpu, 4096, 512, 512 << 20, 3).unwrap()
        };
        let bk = if split { format!("{bk} split {:?}", gm.part_layers()) } else { bk.to_string() };
        assert_eq!(gm.slots(), 3, "{bk}: slots that fit");
        gm.adapt_every = 0;
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        let mut toks: Vec<Vec<u32>> = vec![];
        for (s, ids) in prompts.iter().enumerate() {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            let mut t = vec![];
            for _ in plan.iter().filter(|r| r.contains(&s)) {
                t.push(ops::argmax(l.last().unwrap()) as u32);
                l.push(gm.step(*t.last().unwrap()).unwrap());
            }
            want.push(l);
            toks.push(t);
        }
        let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            got[s].push(gm.prefill(ids).unwrap());
        }
        for rows in plan {
            let rl: Vec<(usize, u32, bool)> = rows.iter().map(|&s| (s, toks[s][got[s].len() - 1], true)).collect();
            for (&(s, ..), (t, l)) in rl.iter().zip(gm.step_rows(&rl).unwrap()) {
                let w = &want[s][got[s].len()];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = l.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} slot {s} step {}: token {t}, max |dlogit| {diff:.4} (range {range:.2})", got[s].len());
                assert_eq!(t, ops::argmax(w) as u32, "{bk} slot {s}: greedy token");
                assert!(diff <= 0.02 * range, "{bk} slot {s}: {diff} vs range {range}");
                got[s].push(l);
            }
        }
    }
}

/// `step_rows` with as many rows as it takes (`step_rows_max`, more than the three above): each row's tokens and
/// logits are those of its prompt alone in one slot.
#[test]
fn qwen4_max_rows_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let n = rusting_strata::gpu_model::step_rows_max();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village", "2 + 2 =",
                                  "The quick brown fox", "import numpy as np\n", "Water boils at", "My favourite colour is"]
        .iter().cycle().take(n).enumerate().map(|(i, s)| tok.encode(&format!("{i}. {s}")).unwrap()).collect();
    const STEPS: usize = 4;
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 512, 512, 512 << 20, n).unwrap();
        assert_eq!(gm.slots(), n, "{bk}: slots that fit");
        gm.adapt_every = 0;
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        for ids in &prompts {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            for _ in 0..STEPS { let t = ops::argmax(l.last().unwrap()) as u32; l.push(gm.step(t).unwrap()); }
            want.push(l);
        }
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            gm.prefill(ids).unwrap();
        }
        for i in 0..STEPS {
            let rl: Vec<(usize, u32, bool)> = (0..n).map(|s| (s, ops::argmax(&want[s][i]) as u32, true)).collect();
            for (&(s, ..), (t, l)) in rl.iter().zip(gm.step_rows(&rl).unwrap()) {
                let w = &want[s][i + 1];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = l.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} {n} rows, slot {s} step {i}: token {t}, max |dlogit| {diff:.4} (range {range:.2})");
                assert_eq!(t, ops::argmax(w) as u32, "{bk} slot {s} step {i}: greedy token");
                assert!(diff <= 0.02 * range, "{bk} slot {s} step {i}: {diff} vs range {range}");
            }
        }
    }
}

fn spec_matches_greedy(m: &Model, tok: &Tokenizer) {
    // One device, then the layers split in two parts (on the same GPU): the draft head is on the last part.
    for (split, (bk, gpu)) in [false, true].into_iter().flat_map(|sp| common::backends().into_iter().map(move |b| (sp, b))) {
        eprintln!("backend {bk}, split {split}");
        let mut gm = if split {
            let second = common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
            // Both parts are on one GPU here: the first must not fill it with experts.
            // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
            unsafe { std::env::set_var("STRATA_EXPERT_MB", "1024") };
            let gm = GpuModel::load_split(m, vec![gpu, second], 512, 16, 512 << 20, 3, 1);
            unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
            gm.unwrap()
        } else {
            GpuModel::load(m, gpu, 512, 16, 512 << 20, 3).unwrap()
        };
        assert_eq!((gm.k, gm.parts().count()), (3, 1 + split as usize));
        gm.adapt_every = 0;
        let ids = tok.encode("Write a short story about a dragon.").unwrap();
        let n = 64;
        let short = gm.short;
        let mut run = |k: usize, short: usize| -> (Vec<u32>, (usize, usize)) {
            (gm.k, gm.drafts, gm.short) = (k.max(1), (0, 0), short);
            gm.reset().unwrap();
            let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
            let (mut out, mut row) = (vec![], 0);
            while out.len() < n {
                if k > 0 {
                    let (toks, nx, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                    (t, row) = (nx, r);
                    out.extend(toks);
                } else {
                    out.push(t);
                    t = ops::argmax(&gm.step(t).unwrap()) as u32;
                }
            }
            out.truncate(n);
            (out, gm.drafts)
        };
        // The prompt through `step`, then through the chunked prefill (short = 1).
        for short in [short, 1] {
            let plain = run(0, short).0;
            for k in [1, 2, 3] {
                let (spec, (made, ok)) = run(k, short);
                eprintln!("short {short} k {k}: drafts accepted {ok}/{made}");
                assert_eq!(spec, plain, "short {short} k {k}");
                // A broken head drafts near 0%. A weak one lands near 50%, where near-tie drafts move it between
                // backends (a Qwen4-35B finetune: 37/64 drafts right on the CPU reference, 12/25 accepted on Vulkan).
                if k == 1 && short > 1 { assert!(3 * ok >= made, "acceptance {ok}/{made}"); }
            }
        }
    }
}

/// Issue #58: a real `GpuModel::spec_step` carries the sampler's reasoning-boundary tracker through its
/// accept/pick loop. Every accepted token and the sampled-ahead token must feed it before the next pick, so a
/// boundary crossed inside the batch is visible to the very next candidate. Gated on a model with an MTP head.
#[test]
fn spec_step_feeds_the_reasoning_boundary() {
    let _gpu = common::gpu_lock();
    let p = std::path::PathBuf::from(std::env::var("STRATA_MODEL").unwrap_or_else(|_|
        "/mnt/models/gbuzhf/Ornith-1.5-35B-A3B-Huihui-Sangreal-MTP-ICE-GGUF/Ornith-1.5-35B-A3B-Huihui-Sangreal-MTP-19G-ICEv2.gguf".into()));
    if !p.exists() { eprintln!("SKIP: no model at {}", p.display()); return; }
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: model has no MTP head"); return; }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let (_, gpu) = common::backends().into_iter().next().expect("no GPU backend available");
    let mut gm = GpuModel::load(&m, gpu, 512, 16, 512 << 20, 2).unwrap();
    gm.adapt_every = 0;
    let ids = tok.encode("A short question about rivers. ").unwrap();
    let logits = gm.prefill(&ids).unwrap();
    let mut s = ops::Sampler {
        temp: 0.6, rng: 7, presence: 1.0, in_think: true,
        boundary: Some(ops::ThinkBoundary::new(true).with_texts(tok.token_texts())),
        ..ops::Sampler::greedy()
    };
    let t = ops::argmax(&logits) as u32;
    let before = s.boundary.as_ref().unwrap().fed;
    let (toks, next, row) = gm.spec_step(t, 0, &mut s).unwrap();
    let b = s.boundary.as_ref().unwrap();
    assert_eq!(b.fed - before, toks.len(), "spec_step did not feed every accepted/ahead token");
    assert_eq!(s.in_think, b.in_think, "sampler phase diverged from the boundary tracker");
    let _ = (next, row);
}

/// Hybrid speculative decoding (`hybrid_spec_step`, combining N-gram bursts and MTP/EAGLE3 drafting)
/// matches plain greedy token sequences bit-for-bit across both N-gram hits and MTP fallbacks.
#[test]
fn hybrid_spec_matches_greedy() {
    use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 0, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        let ids = tok.encode(
            "Repeat verbatim: fn alpha(x: i32) -> i32 { x + 1 }\nRepeat verbatim: fn alpha(x: i32) -> i32 {"
        ).unwrap();
        let n = 64;
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut plain = vec![];
        while plain.len() < n {
            plain.push(t);
            t = ops::argmax(&gm.step(t).unwrap()) as u32;
        }
        plain.truncate(n);

        gm.ngram = Some(NgramDrafter::new(
            NgramConfig {
                types: vec![SpecType::NgramSimple],
                draft_max: 8,
                size_n: 4,
                size_m: 16,
                n_vocab: m.cfg.n_vocab,
                ..NgramConfig::default()
            },
            Some(&tok),
        ).unwrap());
        gm.drafts = (0, 0);
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let (mut hybrid, mut row) = (vec![], 0);
        while hybrid.len() < n {
            let (toks, nx, r) = gm.hybrid_spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
            (t, row) = (nx, r);
            hybrid.extend(toks);
        }
        hybrid.truncate(n);
        assert_eq!(hybrid, plain, "hybrid_spec_step greedy parity ({bk})");
    }
}

/// Issue #55: parallel MTP-only and MTP + K4v hybrid slots. Three slots are prefilled with distinct prompts, then
/// spec steps run round-robin so every other slot's forward overwrites the shared hidden rows. Each stream must still
/// produce the fresh no-spec greedy tokens, propose drafts, and match that prompt's same-mode single-slot run.
fn parallel_spec_interleaving(hybrid: bool) {
    let mode = if hybrid { "hybrid" } else { "MTP-only" };
    // Fixed experts and no MTP adaptation keep the pass/fail independent of earlier tests' expert profiles.
    unsafe {
        std::env::set_var("STRATA_FIXED_EXPERTS", "1");
        std::env::set_var("STRATA_MTP_ADAPT", "0");
    }
    let Some(p) = common::model_path() else {
        eprintln!("SKIP: parallel {mode}: MTP fixture unavailable (set STRATA_MODEL to an MTP-capable GGUF)");
        unsafe { std::env::remove_var("STRATA_FIXED_EXPERTS"); std::env::remove_var("STRATA_MTP_ADAPT") };
        return;
    };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 {
        eprintln!("SKIP: parallel {mode}: {} has no MTP head", p.display());
        unsafe { std::env::remove_var("STRATA_FIXED_EXPERTS"); std::env::remove_var("STRATA_MTP_ADAPT") };
        return;
    }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let Some((bk, gpu)) = common::backends().into_iter().next() else {
        eprintln!("SKIP: parallel {mode}: no GPU backend available");
        unsafe { std::env::remove_var("STRATA_FIXED_EXPERTS"); std::env::remove_var("STRATA_MTP_ADAPT") };
        return;
    };
    eprintln!("parallel {mode} on {bk} with {}", p.display());

    let (k, n, steps, ctx) = (2usize, 3usize, 16usize, 512usize);
    let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, ctx, 16, 512 << 20, k, n, false).unwrap();
    gm.adapt_every = 0;
    assert!(!gm.kv_unified(), "parallel MTP needs separate slots, not unified KV");
    assert!(gm.mtp_active(), "{mode}: no MTP head loaded");
    let texts = [
        "Repeat exactly: alpha beta gamma delta epsilon zeta eta theta. ".repeat(2),
        "fn add(a: i32, b: i32) -> i32 { let sum = a + b; sum } ".repeat(2),
        "The old lighthouse kept a ledger of ships on every winter morning. ".repeat(2),
    ];
    let prompts: Vec<Vec<u32>> = texts.iter().map(|s| tok.encode(s).unwrap()).collect();
    for (i, ids) in prompts.iter().enumerate() { assert!(ids.len() >= 16, "prompt {i} is only {} tokens", ids.len()); }

    // Shared dispatch: both functions take (token, MTP row, sampler) and return (tokens, next token, row).
    let step_slot = |g: &mut GpuModel<'_>, t: u32, row: usize, s: &mut ops::Sampler| {
        if hybrid { g.hybrid_spec_step(t, row, s).unwrap() } else { g.spec_step(t, row, s).unwrap() }
    };

    // On this fixture the first prefill of a freshly loaded model can differ from every later one; warm up once
    // with a throwaway run so the oracle and the spec runs see the same one-time setup state.
    gm.use_slot(0);
    gm.prefill(&prompts[0]).unwrap();
    for _ in 0..4 { let t = ops::argmax(&gm.step(1).unwrap()) as u32; let _ = gm.step(t).unwrap(); }
    gm.reset().unwrap();

    // Fresh no-spec greedy oracle for each prompt, in the same model instance (one slot at a time).
    let mut oracle = Vec::new();
    for ids in &prompts {
        gm.use_slot(0);
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(ids).unwrap()) as u32;
        let mut out = Vec::new();
        for _ in 0..steps { out.push(t); t = ops::argmax(&gm.step(t).unwrap()) as u32; }
        oracle.push(out);
    }

    if hybrid {
        // Each slot's K4v drafter starts with that slot's own prompt: prefill's ngram.begin seeds the current slot.
        let cfg = rusting_strata::ngram::NgramConfig {
            types: vec![rusting_strata::ngram::SpecType::NgramMapK4v],
            draft_max: 2, size_n: 16, size_m: 24, min_hits: 1,
            n_vocab: m.cfg.n_vocab, ..rusting_strata::ngram::NgramConfig::default()
        };
        for s in 0..n {
            gm.set_slot_ngram(s, Some(rusting_strata::ngram::NgramDrafter::new(cfg.clone(), Some(&tok)).unwrap()));
        }
    }

    // Prefill the three slots with their own prompts; MTP disables batched prefill, so this is serial.
    let mut next = Vec::new();
    let mut row = vec![0usize; n];
    for (s, ids) in prompts.iter().enumerate() {
        gm.use_slot(s);
        gm.reset().unwrap();
        let logits = gm.prefill(ids).unwrap();
        if hybrid {
            assert_eq!(gm.slot_ngram(s).unwrap().history, *ids, "slot {s} drafter did not start with its own prompt");
        }
        next.push(ops::argmax(&logits) as u32);
    }

    let mut outs = vec![Vec::new(); n];
    let mut counts = vec![(0usize, 0usize); n];
    for _ in 0..steps {
        // Round-robin: between two steps of slot s, both other slots run a forward on the shared buffers.
        for s in 0..n {
            gm.use_slot(s);
            let before = gm.drafts;
            let (toks, nx, rw) = step_slot(&mut gm, next[s], row[s], &mut ops::Sampler::greedy());
            (next[s], row[s]) = (nx, rw);
            counts[s].0 += gm.drafts.0 - before.0;
            counts[s].1 += gm.drafts.1 - before.1;
            outs[s].extend(toks);
        }
    }

    for s in 0..n {
        outs[s].truncate(steps);
        assert_eq!(outs[s], oracle[s], "{mode} slot {s} interleaved tokens differ from fresh no-spec greedy");
        assert!(counts[s].0 > 0, "{mode} slot {s} made no drafts");
        eprintln!("{mode} slot {s}: drafts accepted {}/{}", counts[s].1, counts[s].0);

        // The same mode, alone in one slot with the same prompt and step count: identical tokens and draft counts.
        gm.use_slot(s);
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(&prompts[s]).unwrap()) as u32;
        let mut solo_row = 0;
        let before = gm.drafts;
        let mut solo = Vec::new();
        for _ in 0..steps {
            let (toks, nx, rw) = step_slot(&mut gm, t, solo_row, &mut ops::Sampler::greedy());
            (t, solo_row) = (nx, rw);
            solo.extend(toks);
        }
        solo.truncate(steps);
        let solo_counts = (gm.drafts.0 - before.0, gm.drafts.1 - before.1);
        assert_eq!(solo, oracle[s], "{mode} single-slot run disagrees with the no-spec oracle on slot {s}");
        // Proposals are exactly k per step in both runs. Acceptance can shift by a few near a tie: a rejected draft
        // whose token the next plain step picks still yields the same output tokens, so bound that difference.
        assert_eq!(counts[s].0, solo_counts.0, "{mode} slot {s} proposal count differs from its single-slot run");
        assert!(counts[s].1 > 0 && solo_counts.1 > 0, "{mode} slot {s} accepted no drafts");
        assert!(counts[s].1.abs_diff(solo_counts.1) <= steps / 2,
            "{mode} slot {s} accepted {} drafts interleaved vs {} alone", counts[s].1, solo_counts.1);
    }

    unsafe { std::env::remove_var("STRATA_FIXED_EXPERTS"); std::env::remove_var("STRATA_MTP_ADAPT") };
    eprintln!("PASS: parallel {mode}: {n} slots x {steps} interleaved steps, drafts {:?}", counts);
}

/// Issue #55: MTP-only speculation in three slots with interleaved forwards, independent of any n-gram drafter.
#[test]
fn parallel_mtp_only_interleaving_matches_fresh_greedy() {
    let _gpu = common::gpu_lock();
    parallel_spec_interleaving(false);
}

/// Issue #55: hybrid (MTP + K4v n-gram) speculation in three slots with interleaved forwards; each drafter starts
/// with its own slot's prompt.
#[test]
fn parallel_hybrid_interleaving_matches_fresh_greedy() {
    let _gpu = common::gpu_lock();
    parallel_spec_interleaving(true);
}

/// `rollback` to the first token of a 2-token verify leaves the same state as stepping that token alone.
#[test]
fn rollback_matches_step() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        let (pre, rest) = ids.split_at(ids.len() - 3);
        for &t in pre { gm.step(t).unwrap(); }
        gm.save_state().unwrap();
        gm.step(rest[0]).unwrap();
        let want = gm.step(rest[2]).unwrap();
        gm.restore_state().unwrap();
        let start = gm.pos;
        gm.verify(&rest[..2]).unwrap();
        gm.rollback(start, 1).unwrap();
        assert_eq!(gm.pos, start + 1);
        assert_eq!(gm.step(rest[2]).unwrap(), want, "step after rollback");
    }
}

/// `prefill_cached` restarts from the saved history state: the logits equal a fresh run split at the same points,
/// with decode steps in between that must not leak into the next prompt.
#[test]
fn prefill_cached_reuses_history() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 128, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 0;
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        let h2 = [h1.clone(), enc("<|im_start|>assistant\nRivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let tail = enc("<|im_start|>assistant\n");
        let fresh = |gm: &mut GpuModel, parts: &[&[u32]]| {
            gm.reset().unwrap();
            parts.iter().map(|p| gm.prefill(p).unwrap()).last().unwrap()
        };

        let p1 = [&h1[..], &tail].concat();
        let want1 = fresh(&mut gm, &[&h1, &tail]);
        let (got1, r1) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r1, &got1), (0, &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); } // a reply that the next prompt does not contain

        let p2 = [&h2[..], &tail].concat();
        let (got2, r2) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r2, h1.len());
        // A prompt that does not extend the saved history (now h2) starts over.
        let (got3, r3) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r3, &got3), (0, &want1));
        let want3 = want1.clone();
        let want2 = fresh(&mut gm, &[&h1, &h2[h1.len()..], &tail]);
        assert_eq!(got2, want2, "reused prefix");
        let want_h2 = want2;

        // With a system prompt: a request whose history rewrites the earlier one (a compacted conversation) restarts
        // from the state after the system prompt, also after decode steps and a history hit in between.
        let sys = enc("<|im_start|>system\nYou are a geography tutor. Answer in two sentences.<|im_end|>\n");
        let s1 = [&sys[..], &h1].concat();
        let s2 = [&sys[..], &enc("<|im_start|>user\nSummary: we talked about rivers.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let q1 = [&s1[..], &tail].concat();
        let q2 = [&s2[..], &tail].concat();
        let want1 = fresh(&mut gm, &[&sys, &h1, &tail]);
        let want2 = fresh(&mut gm, &[&sys, &s2[sys.len()..], &tail]);
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want2), "restart after the system prompt");
        let (got, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!((r, &got), (s2.len(), &want2), "history hit");
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want1), "back to the first history");
        // Another system prompt starts over and replaces the stash.
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want3));
        let (_, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!(r, 0, "stash dropped once its KV was rewritten");

        // With host memory for replaced states, a side request with another prompt in between costs nothing.
        // Room for a few states: a Qwen4-35B one is just over 64 MB.
        gm.cache_ram = 256 << 20;
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want3), "side request");
        let live = gm.slot_tokens(0).to_vec();
        let common = live.iter().zip(&p2).take_while(|(a, b)| a == b).count();
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r, common, "side request continued");
        assert_eq!(&got, &want_h2, "side request continued");
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (s1.len(), &want1), "parked conversation");
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h2.len(), &want_h2), "parked side request");

        // Another owner (API key) reuses nothing of owner 0, not even the system prompt; owner 0 still finds its own.
        gm.owner = 7;
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1), "other owner");
        let (_, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!(r, s1.len(), "other owner, its own history");
        gm.owner = 0;
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h2.len(), &want_h2), "owner 0 parked");

        // Two system prompts in turn (issue #213): a new conversation restarts after its own system prompt, though the
        // slot's stash holds the other one.
        let (c, d) = (enc("<|im_start|>system\nYou are a history tutor. Answer in one sentence.<|im_end|>\n"),
                      enc("<|im_start|>system\nYou are a chemistry tutor. Answer in three sentences.<|im_end|>\n"));
        let lakes = enc("<|im_start|>user\nAnd lakes?<|im_end|>\n");
        gm.cache_ram = 512 << 20; // room for both system prompts next to the conversations parked above
        let turn = |s: &[u32], h: &[u32]| ([s, h].concat(), [s, h, &tail[..]].concat());
        let ((c1, qc1), (d1, qd1), (c2, qc2), (d2, qd2)) = (turn(&c, &h1), turn(&d, &h1), turn(&c, &lakes), turn(&d, &lakes));
        let (want_c, want_d) = (fresh(&mut gm, &[&c, &lakes, &tail]), fresh(&mut gm, &[&d, &lakes, &tail]));
        assert_eq!(gm.prefill_cached(&qc1, c.len(), c1.len()).unwrap().1, 0);
        assert_eq!(gm.prefill_cached(&qd1, d.len(), d1.len()).unwrap().1, 0);
        let (got, r) = gm.prefill_cached(&qc2, c.len(), c2.len()).unwrap();
        assert_eq!((r, &got), (c.len(), &want_c), "first system prompt again");
        let (got, r) = gm.prefill_cached(&qd2, d.len(), d2.len()).unwrap();
        assert_eq!((r, &got), (d.len(), &want_d), "second system prompt again");
    }
}

/// `keep_reply` keeps the state after a reply: the next turn, whose history holds the reply, prefills only the new
/// message, with the logits of feeding it right after the reply (the reply's rows come from decode, not from a
/// prefill: as close to the CPU reference, measured, but a near-tie can go the other way). A history that renders
/// the reply differently restarts from the end of the earlier history, with the logits of a fresh run split there.
#[test]
fn reply_kept_for_next_turn() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 1024, 128, 512 << 20, 3).unwrap();
        (gm.adapt_every, gm.cache_ram) = (0, 0);
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        let tail = enc("<|im_start|>assistant\n");
        let next = enc("<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n");
        let p1 = [&h1[..], &tail].concat();
        // Greedy decode as `decode` runs it: the tokens fed and the hidden row of the last one.
        // `n` < 0: at least -n tokens, then on to a step whose verify kept a draft (`row` > 0), if one comes soon.
        let reply = |gm: &mut GpuModel, logits: &[f32], n: isize| {
            let (mut t, mut row, mut fed) = (ops::argmax(logits) as u32, 0, vec![]);
            while fed.len() < n.unsigned_abs() || n < 0 && row == 0 && fed.len() < 96 {
                let (toks, nx, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                (t, row) = (nx, r);
                fed.extend(toks);
            }
            (fed, row)
        };

        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.keep_reply(&fed, row, 0).unwrap();
        let h2 = [&p1[..], &fed, &next].concat();
        let p2 = [&h2[..], &tail].concat();
        let (l2, r2) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r2, p1.len() + fed.len(), "{bk}: the reply is reused");
        let got = reply(&mut gm, &l2, 32).0;
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!(reply(&mut gm, &l1, 24).0, fed);
        gm.prefill(&next).unwrap();
        let want = gm.prefill(&tail).unwrap();
        assert_eq!(l2, want, "{bk}: turn 2 after the kept reply");
        assert_eq!(got[..32], reply(&mut gm, &want, 32).0[..32], "{bk}: its reply");

        // The next history drops the reply (as templates drop past reasoning): back to the end of h1.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.keep_reply(&fed, row, 0).unwrap();
        let h3 = [&h1[..], &enc("<|im_start|>assistant\nRivers carve valleys."), &next].concat();
        let (l3, r3) = gm.prefill_cached(&[&h3[..], &tail].concat(), 0, h3.len()).unwrap();
        assert_eq!(r3, h1.len(), "{bk}: restart after the earlier history");
        gm.reset().unwrap();
        gm.prefill(&h1).unwrap();
        gm.prefill(&h3[h1.len()..]).unwrap();
        assert_eq!(l3, gm.prefill(&tail).unwrap(), "{bk}: restart logits");

        // The next history trims the reply's last token (trailing whitespace): with MTP the state goes back before it
        // (`rollback`), and turn 2 has the logits of a run that rolls back the same way and prefills the rest.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, -24);
        gm.keep_reply(&fed, row, 1).unwrap();
        let h4 = [&p1[..], &fed[..fed.len() - 1], &next].concat();
        let (l4, r4) = gm.prefill_cached(&[&h4[..], &tail].concat(), 0, h4.len()).unwrap();
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!(reply(&mut gm, &l1, -24), (fed.clone(), row));
        eprintln!("{bk}: trimmed reply, row {row}, reused {r4}");
        if row > 0 {
            assert_eq!(r4, p1.len() + fed.len() - 1, "{bk}: the trimmed reply is reused");
            gm.rollback(gm.pos - row - 1, row).unwrap();
            gm.prefill(&next).unwrap();
        } else {
            // A last plain step (no MTP) leaves no snapshot: the whole reply was kept, so back to the end of h1.
            assert_eq!(r4, h1.len(), "{bk}: restart after the earlier history");
            gm.reset().unwrap();
            gm.prefill(&h1).unwrap();
            gm.prefill(&h4[h1.len()..]).unwrap();
        }
        assert_eq!(l4, gm.prefill(&tail).unwrap(), "{bk}: turn 2 after the trimmed reply");

        // The trailing whitespace began before the last step (decode fed it first, with no draft kept after it):
        // the state `mark_reply` saved before it is kept, and turn 2 has the logits of the first case.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.mark_reply(fed.len(), row).unwrap();
        let ws = enc("\n\n");
        let k = std::mem::replace(&mut gm.k, 0);
        let (mut fed5, mut row5) = (fed.clone(), row);
        for &w in &ws {
            let (toks, _, r) = gm.spec_step(w, row5, &mut ops::Sampler::greedy()).unwrap();
            fed5.extend(toks);
            row5 = r;
        }
        gm.k = k;
        gm.keep_reply(&fed5, row5, ws.len()).unwrap();
        let (l5, r5) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r5, p1.len() + fed.len(), "{bk}: the reply before its whitespace is reused");
        assert_eq!(l5, l2, "{bk}: turn 2 after the reply before its whitespace");
    }
}

/// `--prompt-cache FILE` (issue #98): the conversations one model cached come back in a new model that reads the
/// file, the parked one and the last one, with the logits of a run without the file. With a draft head loaded, its own
/// cache comes back too: the drafted reply is the plain greedy one, with the drafts a fresh prefill gets.
#[test]
fn prompt_cache_file_survives_a_reload() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let a = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
    let a2 = enc("<|im_start|>assistant\nRivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n");
    let b = enc("<|im_start|>user\nGive this chat a title of four words.<|im_end|>\n");
    let tail = enc("<|im_start|>assistant\n");
    let (qa, qb, qa2) = ([&a[..], &tail].concat(), [&b[..], &tail].concat(), [&a[..], &a2, &tail].concat());
    let file = |bk: &str| std::env::temp_dir().join(format!("strata-prompt-cache-{}-{bk}.bin", std::process::id()));
    let load = |gpu, bk: &str, k: usize| {
        let mut gm = GpuModel::load(&m, gpu, 512, 128, 512 << 20, k).unwrap();
        (gm.adapt_every, gm.cache_ram) = (0, 1 << 30);
        gm.load_prompt_cache(&file(bk)).unwrap();
        gm
    };
    // 32 greedy tokens after `logits`, drafted or plain, and the drafts made and accepted.
    let reply = |gm: &mut GpuModel, logits: &[f32], drafted: bool| {
        let (mut t, mut row, mut out) = (ops::argmax(logits) as u32, 0, vec![]);
        gm.drafts = (0, 0);
        while out.len() < 32 {
            if drafted {
                let (toks, next, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                (t, row) = (next, r);
                out.extend(toks);
            } else {
                out.push(t);
                t = ops::argmax(&gm.step(t).unwrap()) as u32;
            }
        }
        out.truncate(32);
        (out, gm.drafts)
    };
    for k in 0..=m.cfg.n_nextn.min(1) {
        // The first model: conversation A, then a side request B that parks A. Both are in the file then.
        for (bk, gpu) in common::backends() {
            let _ = std::fs::remove_file(file(bk));
            let mut gm = load(gpu, bk, k);
            gm.prefill_cached(&qa, 0, a.len()).unwrap();
            gm.prefill_cached(&qb, 0, b.len()).unwrap();
            assert!(file(bk).exists(), "{bk}: no prompt cache file");
        }
        // A new model takes both back from the file.
        for (bk, gpu) in common::backends() {
            let mut gm = load(gpu, bk, k);
            let (got_a, ra) = gm.prefill_cached(&qa2, 0, a.len() + a2.len()).unwrap();
            let reply_a = reply(&mut gm, &got_a, k > 0);
            let (got_b, rb) = gm.prefill_cached(&qb, 0, b.len()).unwrap();
            let _ = std::fs::remove_file(file(bk));
            assert_eq!((ra, rb), (a.len(), b.len()), "{bk} k {k}: tokens reused from the file");
            (gm.prompt_cache_path, gm.cache_ram) = (None, 0);
            let fresh = |gm: &mut GpuModel, parts: &[&[u32]]| {
                gm.reset().unwrap();
                parts.iter().map(|p| gm.prefill(p).unwrap()).last().unwrap()
            };
            assert_eq!(got_a, fresh(&mut gm, &[&a, &a2, &tail]), "{bk} k {k}: conversation A from the file");
            eprintln!("{bk} k {k}: drafts accepted after the file {}/{}", reply_a.1.1, reply_a.1.0);
            assert_eq!(reply_a, reply(&mut gm, &got_a, k > 0), "{bk} k {k}: the reply to A from the file");
            fresh(&mut gm, &[&a, &a2, &tail]);
            assert_eq!(reply_a.0, reply(&mut gm, &got_a, false).0, "{bk} k {k}: the plain greedy reply");
            assert_eq!(got_b, fresh(&mut gm, &[&b, &tail]), "{bk} k {k}: conversation B from the file");
        }
    }
}

/// A live or saved prefix is reused only by the owner *and* the conversation that installed it. Same owner with
/// another conversation id, and another owner with the same prefix, must prefill from zero; omitting the id keeps the
/// legacy same-owner token-prefix reuse. The logits always match a fresh prefill.
#[test]
fn prefill_cached_scopes_owner_and_conversation() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 128, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        // Host memory for replaced states: a foreign scope must not take a parked state back either.
        gm.cache_ram = 512 << 20;
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        // A continuation whose text does not start with the assistant header: the next prompt shares only `h1` with the
        // first one, so the expected reuse is exactly that prefix.
        let h2 = [h1.clone(), enc("Rivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let tail = enc("<|im_start|>assistant\n");
        let p1 = [&h1[..], &tail].concat();
        let p2 = [&h2[..], &tail].concat();
        // A continuation that includes the whole installed live history: `p1` plus one token, with `keep` at the end
        // of `p1`. This is the only shape that exercises `reuse_live` on a model whose recurrent snapshots cannot
        // rewind a diverging tail.
        let pi = [&p1[..], &[42u32]].concat();
        // Same prefill split as the calls below (keep, then the assistant header): recurrent models round differently
        // when the split moves, so compare like with like.
        let fresh_cached = |gm: &mut GpuModel, prompt: &[u32], keep: usize| {
            gm.reset().unwrap();
            gm.owner = 99;
            gm.conversation = Some("fresh".into());
            gm.prefill_cached(prompt, 0, keep).unwrap().0
        };
        let want1 = fresh_cached(&mut gm, &p1, h1.len());
        let want2_full = fresh_cached(&mut gm, &p2, h2.len());
        gm.reset().unwrap();
        let want2 = {
            let mut logits = vec![];
            for part in [&h1[..], &h2[h1.len()..], &tail[..]] { logits = gm.prefill(part).unwrap(); }
            logits
        };
        let want_pi = fresh_cached(&mut gm, &pi, p1.len());

        // Full-live continuation probes, before any parking: the live sequence is exactly `p1`, so a prompt that
        // extends all of it takes the live path and must still respect the owner and conversation.
        gm.cache_ram = 0;
        let install = |gm: &mut GpuModel, owner: u64, conversation: Option<&str>| {
            gm.reset().unwrap();
            gm.owner = owner;
            gm.conversation = conversation.map(str::to_string);
            assert_eq!(gm.prefill_cached(&p1, 0, h1.len()).unwrap().1, 0, "{bk}: install p1");
        };
        install(&mut gm, 1, Some("a"));
        let (got, r) = gm.prefill_cached(&pi, 0, p1.len()).unwrap();
        assert_eq!((r, &got), (p1.len(), &want_pi), "{bk}: same-scope full live continuation");
        install(&mut gm, 1, Some("a"));
        gm.owner = 2;
        gm.conversation = None;
        let (_, r) = gm.prefill_cached(&pi, 0, p1.len()).unwrap();
        assert_eq!(r, 0, "{bk}: another owner reused the full live prefix");
        install(&mut gm, 1, Some("a"));
        gm.conversation = Some("b".into());
        let (_, r) = gm.prefill_cached(&pi, 0, p1.len()).unwrap();
        assert_eq!(r, 0, "{bk}: another conversation reused the full live prefix");
        install(&mut gm, 1, None);
        let (got, r) = gm.prefill_cached(&pi, 0, p1.len()).unwrap();
        assert_eq!((r, &got), (p1.len(), &want_pi), "{bk}: legacy full live continuation");
        gm.cache_ram = 512 << 20;
        gm.reset().unwrap();

        gm.owner = 1;
        gm.conversation = Some("a".into());
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1), "{bk}: first scope");
        assert_eq!(gm.slot_live_scope(0).conversation.as_deref(), Some("a"), "{bk}: live scope a");
        assert_eq!(gm.slot_saved_scope(0).conversation.as_deref(), Some("a"), "{bk}: saved scope a");

        // Same owner, another conversation: the shared prefix must not be reused.
        gm.conversation = Some("b".into());
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1), "{bk}: another conversation reused the live prefix");
        assert_eq!(gm.slot_live_scope(0).conversation.as_deref(), Some("b"), "{bk}: live scope b");

        // The first conversation continues: its parked state comes back.
        gm.conversation = Some("a".into());
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h1.len(), &want2), "{bk}: conversation a continuation");

        // Another owner with the same token prefix, even without a conversation id.
        gm.owner = 2;
        gm.conversation = None;
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (0, &want2_full), "{bk}: another owner reused the live prefix");

        // Legacy: same owner, no conversation id anywhere, still reuses by token prefix.
        gm.owner = 1;
        gm.conversation = None;
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1), "{bk}: legacy first request");
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h1.len(), &want2), "{bk}: legacy no-conversation reuse");
        assert_eq!(gm.slot_live_scope(0), &rusting_strata::gpu_model::Scope { owner: 1, conversation: None, cvec: false }, "{bk}: legacy scope");
    }
}

/// The batched `prefill_slots` path enforces the same owner/conversation scope as `prefill_cached`; a zero-scoring
/// slot may be chosen for the new request but its installed state is not reused.
#[test]
fn prefill_slots_scopes_owner_and_conversation() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots(&m, gpu, 512, 128, 512 << 20, 6).unwrap();
        if gm.batch_cap() == 0 { eprintln!("prefill_slots_scopes_owner_and_conversation {bk}: no batched prefill for this model, skipped"); continue; }
        gm.adapt_every = 0;
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        let h2 = [h1.clone(), enc("Rivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let tail = enc("<|im_start|>assistant\n");
        let p1 = [&h1[..], &tail].concat();
        let p2 = [&h2[..], &tail].concat();
        let pi = [&p1[..], &[42u32]].concat();
        let run = |gm: &mut GpuModel, owner: u64, conversation: Option<&str>, prompt: &[u32], keep: usize| -> usize {
            let jobs: Vec<(usize, u64, Option<&str>, &[u32], usize, usize)> = vec![(0, owner, conversation, prompt, 0, keep)];
            gm.prefill_slots(&jobs, &mut |_| Ok(())).unwrap().remove(0).unwrap().1
        };
        let install = |gm: &mut GpuModel, owner: u64, conversation: Option<&str>| -> usize {
            gm.reset().unwrap();
            run(gm, owner, conversation, &p1, h1.len())
        };

        // The full installed live history, before any parking: it exercises the live-reuse guard, not the saved one.
        assert_eq!(install(&mut gm, 1, Some("a")), 0, "{bk}: install p1");
        assert_eq!(run(&mut gm, 1, Some("a"), &pi, p1.len()), p1.len(), "{bk}: same-scope full live continuation");
        assert_eq!(install(&mut gm, 1, Some("a")), 0, "{bk}: reinstall p1");
        assert_eq!(run(&mut gm, 2, None, &pi, p1.len()), 0, "{bk}: another owner reused the full live prefix");
        assert_eq!(install(&mut gm, 1, Some("a")), 0, "{bk}: reinstall p1");
        assert_eq!(run(&mut gm, 1, Some("b"), &pi, p1.len()), 0, "{bk}: another conversation reused the full live prefix");
        assert_eq!(install(&mut gm, 1, None), 0, "{bk}: install legacy p1");
        assert_eq!(run(&mut gm, 1, None, &pi, p1.len()), p1.len(), "{bk}: legacy full live continuation");

        gm.cache_ram = 512 << 20;
        gm.reset().unwrap();

        assert_eq!(run(&mut gm, 1, Some("a"), &p1, h1.len()), 0, "{bk}: first scope");
        assert_eq!(run(&mut gm, 1, Some("b"), &p1, h1.len()), 0, "{bk}: another conversation reused the live prefix");
        assert_eq!(run(&mut gm, 1, Some("a"), &p2, h2.len()), h1.len(), "{bk}: conversation a continuation");
        assert_eq!(run(&mut gm, 2, None, &p2, h2.len()), 0, "{bk}: another owner reused the live prefix");
        assert_eq!(run(&mut gm, 1, None, &p1, h1.len()), 0, "{bk}: legacy first request");
        assert_eq!(run(&mut gm, 1, None, &p2, h2.len()), h1.len(), "{bk}: legacy no-conversation reuse");
    }
}

/// qwen4exp (hyper-connections, PLE) on the GPU against the CPU reference: token by token, then the same prompt as one
/// batched forward after `reset`, then as a chunked prefill (last logits only).
#[test]
fn qwen4exp_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let p = std::path::Path::new("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf");
    if !p.exists() { return }
    let g = Gguf::open(p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris. The capital of").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    for (bk, gpu) in common::backends() {
        // Prefill chunks of 4 tokens: several chunks carry the recurrent, KV and PLE state between them.
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
        gm.reset().unwrap();
        let n = ids.len().min(gm.tmax());
        got.extend(gm.verify(&ids[..n]).unwrap());
        gm.reset().unwrap();
        gm.short = 0;
        got.push(gm.prefill(&ids).unwrap());
        for (i, (g, w)) in got.iter().zip(want.iter().chain(&want[..n]).chain(want.last())).enumerate() {
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk} row {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
            // A different argmax only on a near tie (the first token's logits are flat).
            assert!(w[ops::argmax(g)] >= w[ops::argmax(w)] - 2.0 * diff, "row {i}");
            assert!(diff <= 0.1 * range, "row {i}: {diff} vs range {range}");
        }
    }
}

/// A model split over two devices (here the same GPU opened twice) gives the same logits as one device: steps, a
/// batched verify and a chunked prefill. No expert slots, so both runs compute every expert on the CPU.
#[test]
fn split_matches_single() {
    let _gpu = common::gpu_lock();
    let models = [
        common::model_path(),
        Some("/home/vasylt/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf".into()),
        Some("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf".into()),
    ];
    // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
    unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
    for p in models.into_iter().flatten().filter(|p: &std::path::PathBuf| p.exists()) {
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        for bk in ["cuda", "vulkan"] {
            let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
                Some(match bk { "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?), _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?) })
            };
            let Some(one) = open() else { continue };
            let run = |gm: &mut GpuModel| -> Vec<Vec<f32>> {
                gm.adapt_every = 0;
                let n = ids.len().min(gm.tmax());
                let mut out: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
                gm.reset().unwrap();
                out.extend(gm.verify(&ids[..n]).unwrap());
                gm.reset().unwrap();
                gm.short = 0;
                out.push(gm.prefill(&ids).unwrap());
                // prefill_cached: a fresh prompt with a system prefix, decode steps, then the same prompt again, which
                // restores the stashed history on every part.
                gm.reset().unwrap();
                let h = ids.len() - 2;
                for _ in 0..2 {
                    out.push(gm.prefill_cached(&ids, 3, h).unwrap().0);
                    for t in [11u32, 22] { out.push(gm.step(t).unwrap()); }
                }
                // Parked states: prompt A, an unrelated prompt B, then A again must come back from host memory.
                gm.reset().unwrap();
                gm.cache_ram = 2 << 30;
                let b: Vec<u32> = ids.iter().rev().copied().collect();
                let mut last = 0;
                for q in [&ids, &b, &ids] {
                    let (l, reused) = gm.prefill_cached(q, 0, q.len() - 2).unwrap();
                    out.push(l);
                    for t in [11u32, 22] { out.push(gm.step(t).unwrap()); }
                    eprintln!("parked run: reused {reused}");
                    last = reused;
                }
                assert_eq!(last, ids.len() - 2, "prompt A did not come back from the parked state");
                gm.cache_ram = 0;
                out
            };
            let want = run(&mut GpuModel::load(&m, one, 256, 4, 512 << 20, 0).unwrap());
            let mut gm = GpuModel::load_split(&m, vec![open().unwrap(), open().unwrap()], 256, 4, 512 << 20, 0, 1).unwrap();
            assert_eq!(gm.parts().count(), 2);
            let got = run(&mut gm);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{} {bk} row {i}: argmax {} vs {}, max |dlogit| {diff}", p.display(), ops::argmax(g), ops::argmax(w));
                assert_eq!(g, w, "row {i}");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// QSA sparse attention on the GPU (top_k lowered to 8 cells so a short prompt runs sparse) against the CPU reference:
/// token by token, a prefill in chunks of 4 (the incomplete block crosses chunks) and in one chunk, each followed by
/// a 4-row verify. Near-tied block scores can pick differently, so the bound is on the mean error: 0.037 of the logit
/// range on CUDA, against 0.039 for dense attention (top_k 0) on the same prompt.
#[test]
fn qwen4exp_qsa_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let p = std::path::Path::new("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf");
    if !p.exists() { return }
    let g = Gguf::open(p).unwrap();
    let mut m = Model::load(&g).unwrap();
    m.cfg.idx_top_k = 8;
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. \
        Once upon a time, in a small village").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    let (k, n) = (ids.len() - 4, ids.len());
    for chunk in [4, 64] {
        for (bk, gpu) in common::backends() {
            let mut gm = GpuModel::load(&m, gpu, 256, chunk, 512 << 20, 0).unwrap();
            let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
            let mut rows: Vec<usize> = (0..n).collect();
            gm.reset().unwrap();
            gm.short = 0;
            got.push(gm.prefill(&ids[..k]).unwrap());
            got.extend(gm.verify(&ids[k..]).unwrap());
            rows.extend(k - 1..n);
            let mut err = 0f32;
            for (i, (g, &r)) in got.iter().zip(&rows).enumerate() {
                let w = &want[r];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} chunk {chunk} row {i} (pos {r}): argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})",
                          ops::argmax(g), ops::argmax(w));
                assert!(diff <= 0.2 * range, "row {i}: {diff} vs range {range}");
                err += diff / range / got.len() as f32;
            }
            assert!(err < 0.05, "{bk} chunk {chunk}: mean relative error {err}");
        }
    }
}

/// `step_rows` over several slots matches each sequence run alone in one slot: prefill per slot, then decode steps with
/// all slots in one forward, with a subset of the slots, and with one slot through `step`. Each row of the batched
/// forward does the same arithmetic as a single token, so the logits match bit for bit.
#[test]
fn slots_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there"]
        .iter().map(|s| tok.encode(s).unwrap()).collect();
    // Which slots decode at each step; the last one decodes slot 1 alone through `step`.
    let plan: [&[usize]; 6] = [&[0, 1, 2], &[0, 1, 2], &[0, 2], &[1, 2], &[0, 1, 2], &[1]];
    let open = |bk: &str| -> Option<Box<dyn rusting_strata::backend::Backend>> {
        match bk {
            "cuda" => rusting_strata::cuda::Gpu::new(0).ok().map(|g| Box::new(g) as _),
            _ => rusting_strata::vulkan::Vk::new(0).ok().map(|g| Box::new(g) as _),
        }
    };
    // All experts on the CPU, then the default placement, then the layers split in two parts (on the same GPU).
    for (cpu, bk, split) in [(true, false), (false, false), (false, true)].into_iter().flat_map(|(c, sp)| ["cuda", "vulkan"].map(move |b| (c, b, sp))) {
        // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
        if cpu { unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") } } else { unsafe { std::env::remove_var("STRATA_EXPERT_MB") } }
        let Some(gpu) = open(bk) else { continue };
        let mut gm = if split {
            // Two parts on one card: a big file (BF16) leaves the second part too little VRAM for the slots.
            match GpuModel::load_split(&m, vec![gpu, open(bk).unwrap()], 256, 4, 512 << 20, 0, 3) {
                Ok(g) => g,
                Err(e) => { eprintln!("slots_match_single {bk} split: skipped ({e})"); continue; }
            }
        } else {
            GpuModel::load_slots(&m, gpu, 256, 4, 512 << 20, 3).unwrap()
        };
        gm.adapt_every = 0;
        // Reference: each prompt alone in slot 0, greedy, as many steps as the plan gives its slot. The placement is
        // fixed (no adaptation), so only the batching differs.
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        let mut toks: Vec<Vec<u32>> = vec![];
        for (s, ids) in prompts.iter().enumerate() {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            let mut t = vec![];
            for _ in plan.iter().filter(|r| r.contains(&s)) {
                t.push(ops::argmax(l.last().unwrap()) as u32);
                l.push(gm.step(*t.last().unwrap()).unwrap());
            }
            want.push(l);
            toks.push(t);
        }
        let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            got[s].push(gm.prefill(ids).unwrap());
        }
        for (i, rows) in plan.iter().enumerate() {
            let rt: Vec<(usize, u32)> = rows.iter().map(|&s| (s, toks[s][got[s].len() - 1])).collect();
            if i == plan.len() - 1 {
                gm.use_slot(rows[0]);
                got[rows[0]].push(gm.step(rt[0].1).unwrap());
            } else {
                // Every other row asks for its logits; all rows return their argmax.
                let rl: Vec<(usize, u32, bool)> = rt.iter().enumerate().map(|(i, &(s, t))| (s, t, i % 2 == 0)).collect();
                let out = gm.step_rows(&rl).unwrap();
                for (&(s, _, wl), (t, l)) in rl.iter().zip(out) {
                    let w = &want[s][got[s].len()];
                    assert_eq!(t, ops::argmax(w) as u32, "{bk} cpu experts {cpu} split {split} slot {s}: greedy token");
                    got[s].push(if wl { l } else { assert!(l.is_empty()); w.clone() });
                }
            }
        }
        // Decode steps of slot 0 between the prefill chunks of slot 1 (`serve --parallel`) change neither.
        gm.short = 1;
        let run = |gm: &mut GpuModel, inter: bool| {
            gm.use_slot(0);
            gm.reset().unwrap();
            let mut t = ops::argmax(&gm.prefill(&prompts[0]).unwrap()) as u32;
            gm.use_slot(1);
            gm.reset().unwrap();
            let mut l0 = vec![];
            let mut dec = |g: &mut GpuModel| -> anyhow::Result<()> {
                // As `serve` does before a batched step: the decoding slot becomes current (issue #195).
                g.use_slot(0);
                let l = g.step_rows(&[(0, t, true)])?.pop().unwrap().1;
                t = ops::argmax(&l) as u32;
                l0.push(l);
                Ok(())
            };
            let l1 = if inter { gm.prefill_with(&prompts[2], &mut dec).unwrap() } else {
                for _ in 0..prompts[2].len().div_ceil(4) - 1 { dec(gm).unwrap(); }
                gm.use_slot(1);
                gm.prefill(&prompts[2]).unwrap()
            };
            (l0, l1)
        };
        let (want0, want1) = run(&mut gm, false);
        let (got0, got1) = run(&mut gm, true);
        assert!(want0.len() >= 2, "{bk}: prompt fits one chunk");
        assert!(got0 == want0 && got1 == want1, "{bk} cpu experts {cpu} split {split}: decode between prefill chunks");
        gm.short = 32;
        // A conversation parked in slot 0 continues in slot 2, which never saved a state (split models do not park).
        if !split {
            gm.cache_ram = 1 << 30;
            gm.use_slot(0);
            let (a, b) = (&prompts[2], &prompts[1]);
            let long: Vec<u32> = a.iter().chain(b).copied().collect();
            gm.prefill_cached(a, 0, a.len() - 1).unwrap();
            gm.prefill_cached(b, 0, b.len() - 1).unwrap();
            gm.use_slot(2);
            let (l, reused) = gm.prefill_cached(&long, 0, long.len() - 1).unwrap();
            assert_eq!(reused, a.len() - 1, "{bk}: parked state not taken back");
            gm.reset().unwrap();
            assert_eq!(l, gm.prefill(&long).unwrap(), "{bk}: unparked state");
        }
        for s in 0..3 {
            assert_eq!(got[s].len(), want[s].len());
            for (i, (g, w)) in got[s].iter().zip(&want[s]).enumerate() {
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} cpu experts {cpu} split {split} slot {s} row {i}: argmax {} vs {}, max |dlogit| {diff}", ops::argmax(g), ops::argmax(w));
                assert_eq!(g, w, "{bk} cpu experts {cpu} split {split} slot {s} row {i}");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// An image prompt prefilled on the CPU, uploaded into the GPU, and decoded there: the logits match the CPU prefill,
/// the RoPE position after the image is decoupled from the KV row, and greedy decoding names the image color.
#[test]
fn gpu_image_prefill_matches_cpu() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let Some(mm) = common::mmproj_path() else { return };
    // Place experts in layer order, as prefill_matches_reference does: from the routing profile that earlier runs
    // write, this test's error depended on what ran before (on a card that holds part of the experts, one commit
    // measured 4.9% or 7.25% of the range). Put back when the test ends, so later tests keep their own placement.
    let _fixed = common::EnvVar::set(&_gpu, "STRATA_FIXED_EXPERTS", "1");
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let proj = rusting_strata::vision::VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_pixel(128, 128, image::Rgb([200, 0, 0]));
    let pre = proj.preprocess(&img).unwrap();
    let (nx, ny) = proj.count_tokens(pre.width, pre.height).unwrap();
    let feats = proj.encode(&pre).unwrap();
    let prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\nWhat is the main color of this image? Answer with one word.<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok.encode(prompt).unwrap();
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>").unwrap(),
        tok.token_id("<|vision_end|>").unwrap(),
        tok.token_id("<|image_pad|>").unwrap(),
    );
    let p = rusting_strata::vision::expand_images(&ids, start, end, pad, &[(nx, ny)]).unwrap();
    let mut st = State::new(&m.cfg);
    let want = rusting_strata::vision::feed_prompt(&m, &mut st, &p, &[feats.clone()]).unwrap();
    assert_eq!(st.pos, p.ids.len());
    assert_eq!(st.rope_pos, [p.next_position; 4]);

    // Chunk 0: one token per forward; 16: text runs and image rows in batched forwards.
    for ((bk, gpu), chunk) in [0, 16].into_iter().flat_map(|c| common::backends().into_iter().map(move |b| (b, c))) {
        let bk = format!("{bk} chunk {chunk}");
        eprintln!("backend {bk}");
        let lax = gpu.volta();
        let mut gm = GpuModel::load(&m, gpu, 256, chunk, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        let got = gm.prefill_image(&p, &[feats.clone()]).unwrap();
        assert_eq!(gm.pos, p.ids.len(), "backend {bk}: KV rows");
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("backend {bk}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(&want));
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "backend {bk}");
        // qwen4exp (hyper-connections, PLE) drifts further from the CPU; qwen4exp_gpu_matches_cpu allows 10% too. So do
        // GPUs below sm_80 (`volta`): with the experts in layer order the default model is off by 5.5% of the range at
        // one token a forward and 6.4% batched on a GTX 1660 SUPER, and by 8.0% and 7.0% on a T4.
        let tol = if m.cfg.hc_n > 0 || lax { 0.1 } else { 0.05 };
        assert!(diff <= tol * range, "backend {bk}: {diff} vs range {range}");

        let mut next = ops::argmax(&got) as u32;
        let mut text = String::new();
        for _ in 0..64 {
            text.push_str(&tok.decode(&[next]).unwrap());
            if text.to_ascii_lowercase().contains("red") { break; }
            // The image prompt dropped the draft head: drafted decode must fall back to plain steps.
            next = gm.spec_step(next, 0, &mut ops::Sampler::greedy()).unwrap().1;
        }
        eprintln!("backend {bk}: generated {text:?}");
        assert!(text.to_ascii_lowercase().contains("red"), "backend {bk}: {text:?}");
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) }

/// CPU reference logits of `ids` at its last token, then after each of `toks`.
fn cpu_logits(m: &Model, ids: &[u32], toks: &[u32]) -> Vec<Vec<f32>> {
    let mut st = State::new(&m.cfg);
    let mut l = vec![ids.iter().map(|&t| m.step(&mut st, t)).last().unwrap()];
    for &t in toks { l.push(m.step(&mut st, t)); }
    l
}

/// Checks the logits of a batched path against single decode. A dense model must stay within 0.5 of it. A MoE model's
/// two paths each lie 1 to 2 off the CPU reference (a routing near-tie sends a token to other experts), so there the
/// batched path's mean distance to the CPU must stay near single decode's: `gaps` holds (batched - CPU, single - CPU,
/// batched - single) a row. Returns the largest batched - single difference.
fn check_gaps(what: &str, moe: bool, gaps: &[(f32, f32, f32)]) -> f32 {
    let mean = |f: fn(&(f32, f32, f32)) -> f32| gaps.iter().map(f).sum::<f32>() / gaps.len() as f32;
    let worst = gaps.iter().map(|g| g.2).fold(0f32, f32::max);
    let (b, s) = (mean(|g| g.0), mean(|g| g.1));
    eprintln!("{what}: largest logit difference {worst}, mean distance to the CPU {b} (single {s})");
    if moe { assert!(b <= 1.5 * s + 0.1, "{what}: batched rows {b} from the CPU on average, single decode {s}"); }
    else { assert!(worst < 0.5, "{what}: logits differ by {worst}"); }
    worst
}

/// `step_batch` (decode of more than `STEP_ROWS` slots on the GEMM kernels) against each prompt decoded alone through
/// `step`, teacher-forced with the tokens of the single run. The two paths round differently, so the logits are
/// compared as `check_gaps` does and the greedy token only where the single run's top two are further apart than that.
#[test]
fn batch_matches_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there",
                                  "2 + 2 =", "The quick brown fox", "import numpy as np\n"].iter().map(|s| tok.encode(s).unwrap()).collect();
    // 64 slots: a step of 64 rows takes gemmd's full-tile path, the last step (63 rows) its other wide one.
    let prompts: Vec<Vec<u32>> = prompts.iter().cycle().take(64).cloned().collect();
    for (bk, gpu) in common::backends() {
    let mut gm = GpuModel::load_slots(&m, gpu, 256, 64, 512 << 20, prompts.len()).unwrap();
    if gm.batch_cap() == 0 { eprintln!("batch_matches_single {bk}: no step_batch for this model, skipped"); continue; }
    let prompts = prompts[..gm.slots()].to_vec();  // fewer when the state of all does not fit in VRAM
    const STEPS: usize = 6;
    let mut want: Vec<Vec<Vec<f32>>> = vec![];
    for ids in &prompts {
        gm.reset().unwrap();
        let mut l = vec![gm.prefill(ids).unwrap()];
        for _ in 0..STEPS { let t = ops::argmax(l.last().unwrap()) as u32; l.push(gm.step(t).unwrap()); }
        want.push(l);
    }
    // The CPU reference of each distinct prompt, teacher-forced with the single run's tokens.
    let cpu: Vec<Vec<Vec<f32>>> = (0..6).map(|p| {
        let toks: Vec<u32> = want[p][..STEPS].iter().map(|l| ops::argmax(l) as u32).collect();
        cpu_logits(&m, &prompts[p], &toks)
    }).collect();
    for (s, ids) in prompts.iter().enumerate() {
        gm.use_slot(s);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
    }
    let (mut gaps, mut flips) = (vec![], vec![]);
    for i in 0..STEPS {
        // The last step leaves slot 2 out: rows need not be all the slots.
        let rows: Vec<(usize, u32, bool)> = (0..prompts.len()).filter(|&s| i + 1 < STEPS || s != 2)
            .map(|s| (s, ops::argmax(&want[s][i]) as u32, s % 2 == 0)).collect();
        let got = gm.step_batch(&rows).unwrap();
        for (&(s, _, logits), (t, l)) in rows.iter().zip(&got) {
            let w = &want[s][i + 1];
            let top = ops::argmax(w);
            let second = w.iter().enumerate().filter(|&(j, _)| j != top).map(|(_, &v)| v).fold(f32::MIN, f32::max);
            if *t as usize != top { flips.push((s, i, w[top] - second)); }
            assert_eq!(l.is_empty(), !logits);
            if logits { let c = &cpu[s % 6][i + 1]; gaps.push((max_diff(l, c), max_diff(w, c), max_diff(l, w))); }
        }
    }
    let worst = check_gaps(&format!("batch_matches_single {bk}"), gm.is_moe(), &gaps);
    // Logits that far apart can swap two tokens closer than twice that.
    for (s, i, margin) in flips { assert!(margin < 2.0 * worst.max(0.25), "{bk} slot {s} step {i}: other token at margin {margin}"); }
    }
}

/// Time of one `step_batch` forward at 16 to 128 rows (no logits read back). A speed check, not a test:
/// `cargo test --release --test gpu_model batch_speed -- --ignored --nocapture`.
#[test]
#[ignore]
fn batch_speed() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 128, 512 << 20, 128).unwrap();
        if gm.batch_cap() == 0 { continue; }
        for s in 0..gm.slots() { gm.use_slot(s); gm.reset().unwrap(); gm.prefill(&[1, 2, 3, 4]).unwrap(); }
        let most = gm.batch_cap().min(gm.slots());
        for n in std::env::var("STRATA_BATCH_N").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect::<Vec<usize>>()).unwrap_or(vec![16, 32, 48, 64, 128]).into_iter().filter(|&n| n <= most) {
            // Distinct tokens: a MoE routes them to different experts, as in real serving.
            let rows: Vec<(usize, u32, bool)> = (0..n).map(|s| (s, 1000 + 131 * s as u32, false)).collect();
            gm.step_batch(&rows).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 { gm.step_batch(&rows).unwrap(); }
            let ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;
            eprintln!("batch_speed {bk}: {n} rows {ms:.2} ms a step, {:.0} tok/s", n as f64 * 1e3 / ms);
            if n <= rusting_strata::gpu_model::STEP_ROWS {
                gm.step_rows(&rows).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..20 { gm.step_rows(&rows).unwrap(); }
                let ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;
                eprintln!("batch_speed {bk}: {n} rows step_rows {ms:.2} ms a step");
            }
        }
    }
}

/// Slots of a model without experts start with a small KV cache and grow it on demand: a prompt past the start size
/// and decode steps across a doubling give the logits of a model whose cache holds the whole context, and a reset
/// slot (whose cache shrinks back) does too.
#[test]
fn slot_kv_grows() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.is_moe() { return eprintln!("SKIP: MoE slots keep the whole context"); }
    // Slot 0 grows to 1024 in its prefill and to 2048 while decoding; slot 1 grows to 1024 while decoding.
    let ids = |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + k) % 20000).collect() };
    let prompts = [ids(1000, 0), ids(500, 3)];
    let steps = 40;
    for (bk, _) in common::backends() {
        let run = |gm: &mut GpuModel, s: usize, ids: &[u32]| -> Vec<Vec<f32>> {
            gm.use_slot(s);
            gm.reset().unwrap();
            vec![gm.prefill(ids).unwrap()]
        };
        let open = || common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
        let mut one = GpuModel::load(&m, open(), 2048, 256, 512 << 20, 0).unwrap();
        let mut want = vec![];
        for p in &prompts {
            let mut l = run(&mut one, 0, p);
            for _ in 0..steps { let t = ops::argmax(l.last().unwrap()) as u32; l.push(one.step(t).unwrap()); }
            want.push(l);
        }
        drop(one);
        let mut gm = GpuModel::load_slots(&m, open(), 2048, 256, 512 << 20, 2).unwrap();
        let mut got: Vec<Vec<Vec<f32>>> = prompts.iter().enumerate().map(|(s, p)| run(&mut gm, s, p)).collect();
        for _ in 0..steps {
            let rows: Vec<(usize, u32, bool)> = (0..2).map(|s| (s, ops::argmax(got[s].last().unwrap()) as u32, true)).collect();
            for (s, (_, l)) in gm.step_rows(&rows).unwrap().into_iter().enumerate() { got[s].push(l); }
        }
        for s in 0..2 { assert_eq!(got[s], want[s], "{bk} slot {s}"); }
        assert_eq!(run(&mut gm, 0, &prompts[1])[0], want[1][0], "{bk}: slot 0 after its reset");
    }
}

/// `step_batch` on a model split over two devices (the same GPU opened twice) gives the bits of one device, and one
/// device gives the same bits twice (two CUDA streams raced in the batched DeltaNet GEMMs). No expert slots and a fixed
/// CPU share: half the missed experts run on the CPU, half are staged.
#[test]
fn split_batch_matches_one_part() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open_with_moe_options(&p, rusting_strata::gguf::MoeOptions { cpu_frac: Some(0.5), ..Default::default() }).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there",
                                  "2 + 2 =", "The quick brown fox", "import numpy as np\n"].iter().map(|s| tok.encode(s).unwrap()).collect();
    // SAFETY: the GPU lock serializes every test that loads a model, the only readers of these variables.
    unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
    for bk in ["cuda", "vulkan"] {
        let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
            Some(match bk { "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?), _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?) })
        };
        let Some(one) = open() else { continue };
        let run = |gm: &mut GpuModel| -> Vec<(u32, Vec<f32>)> {
            gm.adapt_every = 0;
            let mut out = vec![];
            // The prompts one at a time, then all in shared forwards (`prefill_slots`, as serve does), each followed
            // by batched steps.
            for shared in [false, true] {
                for s in 0..prompts.len() { gm.use_slot(s); gm.reset().unwrap(); }
                if shared {
                    let jobs: Vec<_> = prompts.iter().enumerate().map(|(s, ids)| (s, 0u64, None, &ids[..], 0, ids.len() - 1)).collect();
                    out.extend(gm.prefill_slots(&jobs, &mut |_| Ok(())).unwrap().into_iter().map(|r| (0, r.unwrap().0)));
                } else {
                    for (s, ids) in prompts.iter().enumerate() { gm.use_slot(s); out.push((0, gm.prefill(ids).unwrap())); }
                }
                let mut toks: Vec<u32> = vec![11; prompts.len()];
                for _ in 0..4 {
                    let rows: Vec<(usize, u32, bool)> = toks.iter().enumerate().map(|(s, &t)| (s, t, true)).collect();
                    let got = gm.step_batch(&rows).unwrap();
                    toks = got.iter().map(|r| r.0).collect();
                    out.extend(got);
                }
            }
            out
        };
        let mut gm = GpuModel::load_slots(&m, one, 256, 16, 512 << 20, prompts.len()).unwrap();
        if gm.batch_cap() == 0 { eprintln!("split_batch_matches_one_part {bk}: no step_batch for this model, skipped"); continue; }
        if !gm.is_moe() { eprintln!("split_batch_matches_one_part {bk}: a dense model batches in one part only, skipped"); continue; }
        let want = run(&mut gm);
        assert!(run(&mut gm) == want, "{bk}: two runs of step_batch on one part differ");
        drop(gm);
        let mut sp = GpuModel::load_split(&m, vec![open().unwrap(), open().unwrap()], 256, 16, 512 << 20, 0, prompts.len()).unwrap();
        assert!(sp.batch_cap() > 0, "{bk}: no step_batch on the split model");
        let got = run(&mut sp);
        assert!(got == want, "{bk}: split step_batch differs from one part");
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// `prefill_slots` (several prompts in shared forwards, one of them continuing a saved state) against `prefill_cached`
/// of each prompt alone, compared as `check_gaps` does.
#[test]
fn prefill_slots_matches_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there lived",
                                  "2 + 2 ="].iter().map(|s| tok.encode(s).unwrap()).collect();
    for (bk, gpu) in common::backends() {
    // Chunk 16: the 4 prompts take more than one forward (and more rows than the 6 slots of attention partials).
    let mut gm = GpuModel::load_slots(&m, gpu, 256, 16, 512 << 20, 6).unwrap();
    if gm.batch_cap() == 0 { eprintln!("prefill_slots_matches_single {bk}: no step_batch for this model, skipped"); continue; }
    let want: Vec<Vec<f32>> = prompts.iter().map(|ids| { gm.reset().unwrap(); gm.prefill(ids).unwrap() }).collect();
    gm.reset().unwrap();
    // Slot 1 holds the first 3 tokens of prompt 2 as its saved state, with the fourth token still prefetched
    // into its live sequence.
    gm.use_slot(1);
    gm.prefill_cached(&prompts[2][..4], 0, 3).unwrap();
    let jobs: Vec<(usize, u64, Option<&str>, &[u32], usize, usize)> = prompts.iter().enumerate()
        .map(|(i, ids)| ([3, 0, 1, 5][i], 0, None, &ids[..], if i == 0 { 2 } else { 0 }, ids.len() - 1)).collect();
    let mut calls = 0;
    let got = gm.prefill_slots(&jobs, &mut |_| { calls += 1; Ok(()) }).unwrap().into_iter().map(|r| r.unwrap()).collect::<Vec<_>>();
    assert!(calls > 0, "one forward took every row");
    let cpu: Vec<Vec<Vec<f32>>> = prompts.iter().zip(&want).map(|(ids, w)| cpu_logits(&m, ids, &[ops::argmax(w) as u32])).collect();
    let mut gaps = vec![];
    for (i, ((l, reused), w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(*reused, if i == 2 { 4 } else { 0 }, "{bk} prompt {i}");
        gaps.push((max_diff(l, &cpu[i][0]), max_diff(w, &cpu[i][0]), max_diff(l, w)));
    }
    // Decode goes on from the prefilled slots.
    let rows: Vec<(usize, u32, bool)> = jobs.iter().zip(&want).map(|(j, w)| (j.0, ops::argmax(w) as u32, true)).collect();
    let next = gm.step_batch(&rows).unwrap();
    for (i, ids) in prompts.iter().enumerate() {
        gm.use_slot(2);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
        let w = gm.step(ops::argmax(&want[i]) as u32).unwrap();
        gaps.push((max_diff(&next[i].1, &cpu[i][1]), max_diff(&w, &cpu[i][1]), max_diff(&next[i].1, &w)));
    }
    check_gaps(&format!("prefill_slots_matches_single {bk}"), gm.is_moe(), &gaps);
    }
}

/// `--kv-unified`: a small total budget, one slot growing past its base share and taking the KV of the idle ones.
#[test]
fn unified_kv_budget_grows_one_slot() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    assert!(ids.len() >= 300, "{} tokens for the 300-token prompt", ids.len());
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 4, true).unwrap();
        assert_eq!(gm.kv_caps(), &[256, 256, 256, 256], "{bk}: base share");
        gm.use_slot(0);
        gm.prefill(&ids[..300]).unwrap();
        let caps = gm.kv_caps();
        assert!(caps[0] >= 300, "{bk}: slot 0 holds {} positions", caps[0]);
        assert!(caps.iter().sum::<usize>() <= 1024, "{bk}: capacities {caps:?} over the 1024 budget");
        eprintln!("caps {caps:?}");
        gm.reset().unwrap();
    }
}

/// An infeasible unified growth is rejected before any mutation: with one large active slot outside the target, the
/// target cannot fit even after every idle slot is at its one-token floor. Capacities, histories and the active set
/// must all be unchanged and no victim reclaimed.
#[test]
fn unified_kv_infeasible_growth_is_non_destructive() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    assert!(ids.len() >= 300, "{} tokens for the 300-token prompt", ids.len());
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 4, true).unwrap();
        // Keep slot 1 active while it takes the budget; slots 0, 2 and 3 fall to one row each.
        gm.set_active(&[false, true, false, false]);
        gm.use_slot(1);
        gm.prefill(&ids[..300]).unwrap();
        let caps = gm.kv_caps().to_vec();
        let active = gm.kv_active().to_vec();
        let target = gm.slot_tokens(0).to_vec();
        let victim = gm.slot_tokens(1).to_vec();
        assert_eq!(caps[0], 1, "{bk}: fixture caps {caps:?}");
        assert!(caps[1] >= 300, "{bk}: fixture caps {caps:?}");

        let err = gm.prepare_segmented_restore(0, 300, false).unwrap_err();
        let msg = format!("{err:#}");
        eprintln!("{bk} infeasible growth: {msg}");
        assert!(msg.contains("budget exhausted"), "{bk}: {msg}");
        assert_eq!(gm.kv_caps(), &caps[..], "{bk}: infeasible plan changed the capacities");
        assert_eq!(gm.kv_active(), &active[..], "{bk}: infeasible plan changed the active slots");
        assert_eq!(gm.slot_tokens(0), &target[..], "{bk}: infeasible plan changed the target history");
        assert_eq!(gm.slot_tokens(1), &victim[..], "{bk}: infeasible plan changed the victim history");
    }
}

/// `--kv-unified` growth must resize the nextn MTP head with the main layers: prefill past the base share writes the
/// draft head's KV too, and the first draft afterwards must match a model whose caches were full size from the start.
#[test]
fn unified_kv_mtp_grows_and_matches_fresh() {
    let _gpu = common::gpu_lock();
    // Deterministic expert placement, as in the other MoE tests.
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(80)).unwrap();
    if ids.len() < 700 { eprintln!("SKIP: {} tokens, need 700", ids.len()); return }
    let prompt = &ids[..700];
    let draft_token = ids[650];
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, 2, 2, true).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        let base = gm.kv_caps()[0];
        assert!(prompt.len() > base, "{bk}: {} tokens do not cross the {base}-token base share", prompt.len());
        gm.prefill(prompt).unwrap();
        let caps = gm.kv_caps().to_vec();
        assert!(caps[0] >= prompt.len(), "{bk}: slot 0 holds {caps:?} after {} tokens", prompt.len());
        // The capacity the slot advertises must be backed by every slot-capacity buffer, the MTP head included.
        let rows = gm.kv_slot_rows(0);
        assert!(!rows.is_empty(), "{bk}: no slot-capacity KV rows");
        let mut saw_mtp = false;
        for (is_mtp, k_rows, v_rows) in rows {
            let what = if is_mtp { "MTP" } else { "main" };
            assert_eq!(k_rows, caps[0], "{bk}: {what} K rows {k_rows} vs kv_caps {}", caps[0]);
            assert_eq!(v_rows, caps[0], "{bk}: {what} V rows {v_rows} vs kv_caps {}", caps[0]);
            saw_mtp |= is_mtp;
        }
        assert!(saw_mtp, "{bk}: the MTP head is not in the slot-capacity rows");
        let got = gm.mtp_draft(draft_token, 0).unwrap();
        drop(gm);
        // Same model without the shared budget: every cache (the MTP head's too) was full size from the start, and
        // growth, if any, goes through the non-staged path.
        let Some(ref_gpu) = common::backend(bk) else { continue };
        let mut want = GpuModel::load_slots_kv_mtp(&m, ref_gpu, 1024, 64, 512 << 20, 2, 2, false).unwrap();
        want.adapt_every = 0;
        want.use_slot(0);
        want.prefill(prompt).unwrap();
        let reference = want.mtp_draft(draft_token, 0).unwrap();
        let range = reference.iter().fold(f32::MIN, |a, &b| a.max(b)) - reference.iter().fold(f32::MAX, |a, &b| a.min(b));
        let diff = max_diff(&got, &reference);
        eprintln!("{bk}: caps {caps:?}, draft argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})",
                  ops::argmax(&got), ops::argmax(&reference));
        assert_eq!(ops::argmax(&got), ops::argmax(&reference), "{bk}: draft after unified growth");
        assert!(diff <= 0.05 * range, "{bk}: draft after unified growth differs by {diff} (range {range})");
    }
}

/// #72: crossing 90% of the base share grows once by the proactive plan (2% step / 10% headroom), keeps the MTP head
/// at the new capacity, and the next few tokens reuse the prefix without another whole-KV copy.
#[test]
fn unified_kv_proactive_growth_amortizes_and_keeps_mtp() {
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(240)).unwrap();
    if ids.len() < 1910 { eprintln!("SKIP: {} tokens, need 1910", ids.len()); return }
    let prompt = &ids[..1900];
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 4096, 64, 512 << 20, 2, 2, true).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        let base = gm.kv_caps()[0];
        assert_eq!(base, 2048, "{bk}: base share");
        // The archive preview / prefill planner before the growth must name the capacity the prefill applies.
        let plan = gm.kv_plan(0, prompt.len()).unwrap();
        gm.prefill(prompt).unwrap();
        let cap = gm.kv_caps()[0];
        eprintln!("{bk}: base {base}, proactive cap {cap}, plan {plan:?}");
        assert!(cap > base, "{bk}: the proactive step did not grow past the base share");
        assert_eq!(plan.target, cap, "{bk}: the plan and the applied capacity disagree");
        assert_eq!(cap, 4095, "{bk}: 2% of 4096 is the 2048 floor; the clamped target is 4095");
        let rows = gm.kv_slot_rows(0);
        assert!(!rows.is_empty(), "{bk}: no slot-capacity rows");
        let mut saw_mtp = false;
        for (is_mtp, k, v) in rows {
            assert_eq!((k, v), (cap, cap), "{bk}: {} rows do not track {cap}", if is_mtp { "MTP" } else { "main" });
            saw_mtp |= is_mtp;
        }
        assert!(saw_mtp, "{bk}: the MTP head is not in the slot-capacity rows");
        // A continuation inside the new capacity reuses the live prefix and must not copy the KV again.
        let mut cont = prompt.to_vec();
        cont.extend_from_slice(&ids[1900..1910]);
        let (_, reused) = gm.prefill_cached(&cont, 0, prompt.len()).unwrap();
        assert!(reused >= prompt.len(), "{bk}: continuation reused {reused} of {}", prompt.len());
        assert_eq!(gm.kv_caps()[0], cap, "{bk}: the short continuation triggered another growth");
    }
}

/// #54: a KV reclaim drops the slot's draft tables but keeps the configured drafter; readmission reseeds it and
/// speculation still drafts, while another slot's drafter is untouched.
#[test]
fn reclaim_keeps_the_configured_drafter_and_reseeds_it() {
    use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let cfg = || NgramConfig { types: vec![SpecType::NgramSimple], draft_max: 8, size_n: 4, size_m: 16, n_vocab: m.cfg.n_vocab, ..Default::default() };
    let text = "Repeat verbatim: fn alpha(x: i32) -> i32 { x + 1 }\nRepeat verbatim: fn alpha(x: i32) -> i32 {";
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, 2, 2, true).unwrap();
        gm.adapt_every = 0;
        // S5b: a non-empty victim is reclaimed only after its exact-scope state is saved in the L2 RAM pool, so
        // both trades save a reusable boundary (prefill_cached) under a host cache before the other slot grows.
        gm.cache_ram = 512 << 20;
        for s in 0..2 { gm.set_slot_ngram(s, Some(NgramDrafter::new(cfg(), Some(&tok)).unwrap())); }
        let p = tok.encode(text).unwrap();
        gm.use_slot(0);
        gm.prefill_cached(&p, 0, p.len() - 1).unwrap();
        gm.ngram.as_mut().unwrap().begin(&p);
        assert_eq!(gm.slot_ngram(0).unwrap().history, p);
        // Slot 1 grows and reclaims slot 0's inactive KV.
        // SAFETY: the GPU lock serializes the tests that set this variable.
        unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
        gm.set_active(&[false, true]);
        gm.use_slot(1);
        let long = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(80)).unwrap();
        gm.prefill_cached(&long, 0, long.len() - 1).unwrap();
        gm.ngram.as_mut().unwrap().begin(&long);
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: slot 0 was not reclaimed");
        assert!(gm.slot_ngram_any(0), "{bk}: the reclaim removed the configured drafter");
        assert!(gm.slot_ngram(0).unwrap().history.is_empty(), "{bk}: the reclaimed drafter kept its old history");
        assert_eq!(gm.slot_ngram(1).unwrap().history, long, "{bk}: another slot's drafter was touched");
        // Readmission reseeds the same drafter and speculation still drafts. Slot 0 is the request now, so it may
        // reclaim the inactive slot 1 (whose drafter stays configured, reset).
        gm.set_active(&[true, false]);
        gm.use_slot(0);
        gm.owner = 0;
        gm.conversation = None;
        let (logits, _) = gm.prefill_cached(&p, 0, p.len() - 1).unwrap();
        assert_eq!(gm.slot_ngram(0).unwrap().history, p, "{bk}: readmission did not reseed the drafter");
        let t = ops::argmax(&logits) as u32;
        gm.drafts = (0, 0);
        let (toks, _, _) = gm.hybrid_spec_step(t, 0, &mut ops::Sampler::greedy()).unwrap();
        assert!(gm.drafts.0 > 0, "{bk}: the readmitted slot proposed no drafts");
        assert!(!toks.is_empty());
    }
}

/// A failure in the staged unified resize must leave the slot usable: either the old caches are restored or the slot
/// is reset to its base capacity. The next prefill/draft must not read a half-installed set.
#[test]
fn unified_kv_resize_failure_is_coherent() {
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(80)).unwrap();
    if ids.len() < 700 { eprintln!("SKIP: {} tokens, need 700", ids.len()); return }
    // `rollback` and `rebuild` only fail together with an install failure (`alloc`).
    for stages in ["graph", "stage", "placeholder", "alloc", "copy", "alloc,rollback", "alloc,rollback,rebuild"] {
        for (bk, gpu) in common::backends() {
            eprintln!("backend {bk}, failpoint {stages}");
            let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, 2, 2, true).unwrap();
            gm.adapt_every = 0;
            gm.use_slot(0);
            let base = gm.kv_caps()[0];
            gm.prefill(&ids[..64]).unwrap();
            unsafe { std::env::set_var("STRATA_KV_RESIZE_FAIL", stages) };
            let r = gm.prefill(&ids[64..700]);
            unsafe { std::env::remove_var("STRATA_KV_RESIZE_FAIL") };
            assert!(r.is_err(), "{bk}: {stages} did not fail the growth");
            let caps = gm.kv_caps().to_vec();
            if stages.ends_with("rebuild") {
                assert_eq!(caps[0], 1, "{bk}: an unrecoverable slot advertises {caps:?}");
                assert!(gm.prefill(&ids[..100]).is_err(), "{bk}: an invalid slot accepted a prefill");
                // `reset` repairs the poisoned slot at the base capacity.
                gm.reset().unwrap();
                assert_eq!(gm.kv_caps()[0], base, "{bk}: reset base capacity");
            } else {
                assert_eq!(caps[0], base, "{bk}: {stages} left {caps:?}");
                gm.reset().unwrap();
            }
            let logits = gm.prefill(&ids[..100]).unwrap();
            assert!(logits.iter().all(|x| x.is_finite()), "{bk}: {stages} left non-finite logits");
            let draft = gm.mtp_draft(ids[100], 0).unwrap();
            assert!(draft.iter().all(|x| x.is_finite()), "{bk}: {stages} left a non-finite MTP draft");
        }
    }
}

/// The new per-slot token history follows prefill, decode, verify and rollback, and reset clears it.
#[test]
fn slot_history_tracks_prefill_step_verify_and_rollback() {
    let _gpu = common::gpu_lock();
    // A verify/rollback with no draft length still needs the DeltaNet snapshots.
    unsafe { std::env::set_var("STRATA_SPEC_SNAP", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris and the capital of Italy is").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 48, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: prefill history");
        gm.step_rows(&[(0, 42, true)]).unwrap();
        let mut want = ids.clone();
        want.push(42);
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: step_rows history");
        let start = want.len();
        gm.verify(&[1, 2, 3]).unwrap();
        want.extend_from_slice(&[1, 2, 3]);
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: verify history");
        gm.rollback(start, 1).unwrap();
        want.truncate(start + 1);
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: rollback history");
        gm.reset().unwrap();
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: reset clears history");
    }
}

/// `--kv-unified` reuses the prefix saved by a previous request and updates the saved prefix for the next one.
#[test]
fn unified_cache_reuses_the_saved_prefix() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    if ids.len() < 340 { eprintln!("SKIP: {} tokens, need 340", ids.len()); return }
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 4, true).unwrap();
        gm.owner = 7;
        gm.use_slot(0);
        let first = &ids[..320];
        gm.prefill_cached(first, 0, 300).unwrap();
        assert_eq!(gm.slot_tokens(0), first, "{bk}: first history");
        let mut second = first.to_vec();
        second.extend_from_slice(&ids[320..340]);
        let (_, reused) = gm.prefill_cached(&second, 0, 320).unwrap();
        // The live sequence is the whole previous prompt (320 tokens), longer than the saved boundary (300): the
        // cache reuses it without a rewind, as llama.cpp's slot cache does.
        assert_eq!(reused, 320, "{bk}: reused prefix");
        assert_eq!(gm.slot_tokens(0), &second[..], "{bk}: second history");
        gm.reset().unwrap();
    }
}

/// `--kv-unified` A→B→A: two same-owner, unscoped agentic prefixes alternate through a slot that must diverge. The
/// outgoing A prefix is parked in the bounded host-RAM pool, and returning to A reuses it instead of re-prefilling,
/// with the same logits and greedy continuation as the fresh state (issue #189). A different owner is isolated.
#[test]
fn unified_park_reuses_a_diverged_prefix() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(60)).unwrap();
    let b_ids = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(60)).unwrap();
    if a_ids.len() < 400 || b_ids.len() < 400 { eprintln!("SKIP: {} / {} tokens", a_ids.len(), b_ids.len()); return }
    let (a, b) = (&a_ids[..400], &b_ids[..400]);
    let (ka, kb) = (300usize, 300usize);
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 4, true).unwrap();
        gm.cache_ram = 4 << 30;
        gm.owner = 7;
        gm.conversation = None;
        gm.use_slot(0);
        // Fresh A: save its prefix and record the first greedy tokens from that state.
        let (l0, r0) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r0, 0, "{bk}: A starts from scratch");
        let mut want = Vec::new();
        let mut logits = l0.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            want.push(t);
            logits = gm.step(t).unwrap();
        }
        // Divergence to B parks A's saved prefix into RAM.
        let (_, rb) = gm.prefill_cached(b, 0, kb).unwrap();
        assert!(rb < ka, "{bk}: B must diverge from A");
        assert_eq!(gm.best_parked_prefix(7, None, a, ka), Some((ka, 0)), "{bk}: A must be parked in RAM");
        // Returning to A restores the parked prefix, not a re-prefill.
        let (l1, r1) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r1, ka, "{bk}: the parked A prefix must be reused");
        let mut got = Vec::new();
        let mut logits = l1.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            got.push(t);
            logits = gm.step(t).unwrap();
        }
        assert_eq!(got, want, "{bk}: the restored state must produce the same greedy tokens");
        let diff = max_diff(&l0, &l1);
        let range = l0.iter().copied().fold(f32::MIN, f32::max) - l0.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{bk} A/B/A: max |dlogit| {diff} (range {range})");
        assert!(diff <= 0.02 * range, "{bk}: restored logits differ from the fresh state by {diff}");
        // A different owner cannot use the unscoped parked state.
        gm.owner = 8;
        gm.conversation = None;
        let (_, rx) = gm.prefill_cached(a, 0, ka).unwrap();
        assert!(rx < ka, "{bk}: a foreign owner must not reuse the parked prefix");
        gm.reset().unwrap();
    }
}

/// S5c GPU round-trip: a parked A prefix evicted from the bounded RAM pool is spilled asynchronously into the
/// slot archive through the host-only v2 serializer, restored from L3 through the existing bounded async
/// segmented reader, and produces the same next-token logits and greedy continuation as fresh A. Foreign-scope
/// lookups (other owner, other/empty conversation) miss.
#[test]
fn unified_park_archive_spill_round_trip() {
    use rusting_strata::gpu_model::{ParkedSpillJob, ParkedSpillSink, SpillCompletion, write_parked_spill};
    use rusting_strata::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES, start_async_segmented_restore, start_async_segmented_spill_save};
    use std::sync::{Arc, Condvar, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(60)).unwrap();
    let b_ids = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(60)).unwrap();
    if a_ids.len() < 400 || b_ids.len() < 400 { eprintln!("SKIP: {} / {} tokens", a_ids.len(), b_ids.len()); return }
    let (a, b) = (&a_ids[..400], &b_ids[..400]);
    let (ka, kb, owner) = (300usize, 300usize, 7u64);
    let base = std::env::temp_dir().join(format!("strata-spill-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    struct TestSpillSink {
        archive: Arc<Mutex<Archive>>,
        next: AtomicU64,
        shared: Arc<(Mutex<Vec<SpillCompletion>>, Condvar)>,
    }
    impl ParkedSpillSink for TestSpillSink {
        fn accepting(&self) -> bool { true }
        fn reserve(&self, _bytes: usize) -> Option<u64> {
            Some(self.next.fetch_add(1, Ordering::Relaxed) + 1)
        }
        fn release(&self, _reservation: u64) {}
        fn try_submit(&self, job: ParkedSpillJob, reservation: u64) -> bool {
            let archive = self.archive.clone();
            let shared = self.shared.clone();
            let handle = job.handle();
            std::thread::spawn(move || {
                let outcome = (|| -> anyhow::Result<()> {
                    let bound = job.archive_upper_bound()?;
                    let (mut sink, writer) = start_async_segmented_spill_save(
                        archive.clone(), job.owner(), job.conversation(), "spill",
                        job.tokens(), job.fingerprint(), job.rope_offset(), bound,
                    )?;
                    let written = write_parked_spill(&job, &mut sink, &|| false);
                    drop(sink);
                    let joined = writer.join();
                    match (written, joined) {
                        (Ok(()), Ok(_)) => Ok(()),
                        (Err(e), _) => Err(e),
                        (Ok(()), Err(e)) => Err(e),
                    }
                })();
                let (lock, cv) = &*shared;
                lock.lock().unwrap().push(SpillCompletion {
                    job_id: reservation, handle, ok: outcome.is_ok(),
                    error: outcome.err().map(|e| format!("{e:#}")),
                });
                cv.notify_all();
            });
            true
        }
        fn poll_completions(&self) -> Vec<SpillCompletion> {
            std::mem::take(&mut self.shared.0.lock().unwrap())
        }
    }
    impl TestSpillSink {
        fn wait_results(&self) -> Vec<SpillCompletion> {
            let (lock, cv) = &*self.shared;
            let mut results = lock.lock().unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
            while results.is_empty() {
                let left = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!left.is_zero(), "timed out waiting for the spilled A archive commit");
                let (next, timeout) = cv.wait_timeout(results, left).unwrap();
                results = next;
                assert!(!timeout.timed_out(), "timed out waiting for the spilled A archive commit");
            }
            results.clone()
        }
    }

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(bk);
        let archive = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
            dir, budget_bytes: RESERVE_BYTES + (64 << 30), min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        // Two slots at 2048 unified tokens: slot 0 runs A/B, an empty slot 1 accepts the L3 restore.
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 2048, 64, 512 << 20, 2, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 4 << 30;
        gm.owner = owner;
        gm.conversation = None;
        gm.use_slot(0);
        // Fresh A: save its keep prefix and record the first 8 greedy tokens from the returned logits.
        let (l0, r0) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r0, 0, "{bk}: A starts from scratch");
        let mut want = Vec::new();
        let mut logits = l0.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            want.push(t);
            logits = gm.step(t).unwrap();
        }
        // Divergence to B parks A's saved prefix in L1.
        let (_, rb) = gm.prefill_cached(b, 0, kb).unwrap();
        assert!(rb < ka, "{bk}: B must diverge from A");
        let parked = gm.parked_cache_snapshot();
        assert_eq!(parked.entries, 1, "{bk}: A must be parked in RAM");
        let a_bytes = parked.bytes as usize;
        assert!(a_bytes > 0);
        // Force the LRU spill on the next insertion: only one entry fits in cache_ram.
        gm.cache_ram = a_bytes;
        let sink = Arc::new(TestSpillSink { archive: archive.clone(), next: AtomicU64::new(0), shared: Arc::new((Mutex::new(Vec::new()), Condvar::new())) });
        gm.set_parked_spill_sink(Some(sink.clone() as Arc<dyn ParkedSpillSink>));
        let before = gm.parked_cache_snapshot();
        assert!(gm.park_slot_ram(0).unwrap(), "{bk}: parking B inserts it and offers evicted A");
        let results = sink.wait_results();
        assert_eq!(results.len(), 1, "{bk}: one spilled job");
        assert!(results[0].ok, "{bk}: spill commit failed: {:?}", results[0].error);
        assert_eq!(results[0].handle, Some(0), "{bk}: spilled from L1 handle");
        gm.poll_spill_completions();
        let after = gm.parked_cache_snapshot();
        assert_eq!(gm.parked_cache_snapshot().entries, 1, "{bk}: only B stays in L1");
        assert_eq!((after.hits, after.restores), (before.hits, before.restores),
            "{bk}: spill commit and L3 restore are not RAM hit/restore counters");

        // Exact archive scope/fingerprint lookup; foreign scopes miss.
        let fp = gm.slot_fingerprint();
        let ctx = gm.ctx();
        let (entry, lease) = {
            let mut ar = archive.lock().unwrap();
            assert!(ar.lookup_leased_conv(owner + 1, None, a, ka, fp, ctx).unwrap().is_none(),
                "{bk}: another owner must miss the spilled A");
            assert!(ar.lookup_leased_conv(owner, Some(""), a, ka, fp, ctx).unwrap().is_none(),
                "{bk}: an empty conversation must miss unscoped A");
            assert!(ar.lookup_leased_conv(owner, Some("other"), a, ka, fp, ctx).unwrap().is_none(),
                "{bk}: another conversation must miss unscoped A");
            ar.lookup_leased_conv(owner, None, a, ka, fp, ctx).unwrap()
                .expect("the spilled A must be visible in the archive after commit")
        };
        assert_eq!(entry.n_tokens, ka);
        assert_eq!(entry.conversation, None);
        assert_eq!(entry.owner, owner);
        assert_eq!(entry.fingerprint, fp);

        // Restore A from L3 through the existing bounded async segmented reader into slot 1.
        let (plan, mut source, reader) = start_async_segmented_restore(archive.clone(), entry.clone(), Some(lease)).unwrap();
        assert_eq!(plan.tokens, a[..ka]);
        assert_eq!(plan.owner, owner);
        assert_eq!(plan.conversation, None);
        let mut between = |_g: &mut GpuModel| Ok(());
        gm.restore_segmented_from(1, &plan.tokens, plan.owner, plan.conversation.as_deref(),
            plan.rope_offset, &mut source, &mut between).unwrap();
        drop(source);
        reader.join().unwrap();
        assert_eq!(gm.slot_tokens(1), &a[..ka], "{bk}: restored L3 history");

        // Returning to A continues from the restored 300-token prefix; compare logits/greedy with fresh A.
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = None;
        let (l1, r1) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r1, ka, "{bk}: the archive-restored A prefix must be reused");
        let mut got = Vec::new();
        let mut logits = l1.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            got.push(t);
            logits = gm.step(t).unwrap();
        }
        assert_eq!(got, want, "{bk}: restored state must produce the same greedy tokens as fresh A");
        let diff = max_diff(&l0, &l1);
        let range = l0.iter().copied().fold(f32::MIN, f32::max) - l0.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{bk} A spill/L3 restore: max |dlogit| {diff} (range {range})");
        assert!(diff <= 0.02 * range, "{bk}: restored logits differ from fresh A by {diff}");
        let counters = gm.parked_cache_snapshot();
        assert_eq!((counters.hits, counters.restores), (before.hits, before.restores),
            "{bk}: L3 restore must not increment RAM hit/restore counters");
        gm.reset().unwrap();
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// Rule 15 / issue #235 GPU parity (written now, pending an authorised GPU/model window): same-owner, unscoped
/// (`conversation_id` absent) two-context A→B→A under unified slot pressure (3 slots at 768 tokens, base share 256;
/// 400-token prompts force growth past the base share and reclaim another slot to its one-row floor). CUDA must
/// report guaranteed driver-free bytes no larger than aggregate `mem_info`; returning A must reuse its parked prefix
/// with fresh-prefill logits/greedy parity, all slots coherent/valid, no leaked request claim or in-flight quota
/// transaction, and exact reset recovery. Written and compile-checked only while the GPU is reserved; no performance
/// claim is made before an authorised run.
#[test]
fn unified_headroom_guard_preserves_unscoped_aba_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(60)).unwrap();
    let b_ids = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(60)).unwrap();
    if a_ids.len() < 400 || b_ids.len() < 400 { eprintln!("SKIP: {} / {} tokens", a_ids.len(), b_ids.len()); return }
    let (a, b) = (&a_ids[..400], &b_ids[..400]);
    let (ka, kb, owner) = (300usize, 300usize, 7u64);
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        if bk == "cuda" {
            let driver = gpu.growth_driver_free().unwrap().expect("CUDA must report guaranteed driver-free bytes");
            let aggregate = gpu.mem_info().unwrap().0;
            assert!(driver <= aggregate, "CUDA driver-free {driver} must not exceed aggregate free {aggregate}");
        }
        // 3 slots at 768 unified tokens (base share 256): a 400-token prompt forces growth past the base share and
        // reclaims another slot to its one-row floor (slot/pool pressure).
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 768, 64, 512 << 20, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 4 << 30;
        gm.owner = owner;
        gm.conversation = None;
        gm.use_slot(0);
        let (l0, r0) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r0, 0, "{bk}: A starts from scratch");
        assert!(gm.kv_caps()[0] > 256, "{bk}: A must grow past the base share: {:?}", gm.kv_caps());
        let mut want = Vec::new();
        let mut logits = l0.clone();
        for _ in 0..8 { let t = ops::argmax(&logits) as u32; want.push(t); logits = gm.step(t).unwrap(); }
        // Divergence to B parks A's saved prefix into the bounded RAM pool; returning A restores it.
        let (_, rb) = gm.prefill_cached(b, 0, kb).unwrap();
        assert!(rb < ka, "{bk}: B must diverge from A");
        assert!(gm.best_parked_prefix(owner, None, a, ka).is_some_and(|(n, _)| n == ka),
            "{bk}: A must be parked in RAM");
        let (l1, r1) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r1, ka, "{bk}: the parked A prefix must be reused");
        let mut got = Vec::new();
        let mut logits = l1.clone();
        for _ in 0..8 { let t = ops::argmax(&logits) as u32; got.push(t); logits = gm.step(t).unwrap(); }
        assert_eq!(got, want, "{bk}: restored state must produce the same greedy tokens");
        let diff = max_diff(&l0, &l1);
        let range = l0.iter().copied().fold(f32::MIN, f32::max) - l0.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{bk} A/B/A headroom guard parity: caps {:?}, max |dlogit| {diff} (range {range})", gm.kv_caps());
        assert!(diff <= 0.02 * range, "{bk}: restored logits differ from fresh A by {diff}");
        for s in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(s), "{bk}: slot {s} buffers disagree with its capacity");
            assert!(!gm.kv_slot_invalid_flag(s), "{bk}: slot {s} is poisoned");
            assert!(!gm.kv_slot_has_pending_request(s), "{bk}: slot {s} leaked a request claim");
        }
        let diag = gm.kv_quota_diagnostics().expect("unified quota diagnostics");
        assert_eq!(diag["reserved_bytes"], 0, "{bk}: {diag}");
        assert_eq!(diag["inflight_bytes"], 0, "{bk}: {diag}");
        assert!(diag["live_bytes"].as_u64().unwrap() <= diag["quota_bytes"].as_u64().unwrap(), "{bk}: {diag}");
        gm.reset().unwrap();
    }
}

/// Rule 15 / issue #286 GPU parity: on real CUDA the creation residual pool slack is not credited, while a temporary
/// allocation dropped without syncing raises `growth_pool_reclaimable` by the probe size and `trim_pool` returns the
/// credited bytes to the driver (driver-free rises by at least the credit) down to the residual baseline. Then the
/// same-owner, unscoped two-context A→B→A sequence under unified
/// 3-slot pressure (A 400 tokens grows slot 0 past the 256-token base share; short B 200 tokens diverges, parks A
/// and shrinks slot 0 back to base; returning A grows 256→766 with a pre-allocation trim and restores A's parked
/// prefix) must match the fresh A prefill's greedy continuation and logits, with coherent valid slots and clean
/// quota/request state. Prints measured reused/cached counts, decode throughput, turn latencies, and driver-free/pool
/// bytes. Written and compile-checked only while the GPU is reserved; no performance claim before an authorised run.
#[test]
fn unified_headroom_pool_credit_preserves_unscoped_aba_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(60)).unwrap();
    let b_ids = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(30)).unwrap();
    if a_ids.len() < 400 || b_ids.len() < 200 {
        eprintln!("SKIP: {} / {} tokens", a_ids.len(), b_ids.len()); return
    }
    let (a, b) = (&a_ids[..400], &b_ids[..200]);
    let (ka, kb, owner) = (300usize, 150usize, 7u64);
    for (bk, gpu) in common::backends() {
        if bk != "cuda" {
            eprintln!("SKIP: {bk}: pool-credit parity is CUDA-only");
            continue;
        }
        eprintln!("backend {bk}");
        assert!(gpu.growth_can_trim(), "CUDA must prove pool trimming");
        // Real CUDA pool accounting (issue #286): the unused slack of the creation buffers is a non-trimmable
        // residual baseline and must not be credited. A temporary allocation dropped WITHOUT syncing adds
        // probe-sized unused pool bytes that trim_pool returns to the driver; credit, reserve and driver-free are
        // measured relative to that baseline.
        let baseline_credit = gpu.growth_pool_reclaimable();
        let driver_start = gpu.growth_driver_free().unwrap().expect("CUDA must report guaranteed driver-free bytes");
        let aggregate_start = gpu.mem_info().unwrap().0;
        assert!(driver_start <= aggregate_start,
            "CUDA driver-free {driver_start} must not exceed aggregate free {aggregate_start}");
        assert_eq!(baseline_credit, 0, "creation residual pool slack must not be credited");
        let probe = gpu.alloc(64 << 20).unwrap();
        drop(probe);
        // No sync_freed here: the async free stays in the stream-ordered pool until trim_pool drains it.
        let credited = gpu.growth_pool_reclaimable();
        let driver_pending = gpu.growth_driver_free().unwrap().expect("CUDA must report guaranteed driver-free bytes");
        assert!(credited >= 64 << 20,
            "a dropped 64 MiB temporary allocation without sync must be credited as reclaimable pool, got {credited}");
        gpu.trim_pool().unwrap();
        let credit_after = gpu.growth_pool_reclaimable();
        let driver_after = gpu.growth_driver_free().unwrap().expect("CUDA must report guaranteed driver-free bytes");
        assert!(credit_after < credited, "trim_pool must consume the pool credit: {credited} -> {credit_after}");
        assert_eq!(credit_after, 0, "credit must return to the residual baseline after trim");
        assert!(driver_after > driver_pending,
            "trim_pool must return credited pool bytes to the driver: free {driver_pending} -> {driver_after}");
        assert!(driver_after >= driver_start,
            "trim_pool must restore driver-free to its pre-probe value: {driver_start} -> {driver_after}");
        assert!(driver_after.saturating_sub(driver_pending) >= credited,
            "trim_pool released {} B to the driver, less than credited {credited} B", driver_after - driver_pending);
        eprintln!("{bk} pool probe: baseline credit {baseline_credit} B, dropped 64 MiB no-sync credited {credited} B, \
                   trim -> credit {credit_after} B, driver-free {driver_start} -> {driver_pending} (pending) -> {driver_after} B after trim");

        // 3 slots at 768 unified tokens (base share 256): A (400 tokens) grows slot 0 to 766 and reclaims the other
        // slots to one row; short B (200 tokens) fits the base share, parks A, resets slot 0 to base (releasing rows
        // into the pool) and does not regrow it, so returning A must grow 256->766 through the trimming staged path.
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 768, 64, 512 << 20, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 4 << 30;
        gm.owner = owner;
        gm.conversation = None;
        gm.use_slot(0);
        let t_a0 = std::time::Instant::now();
        let (l0, r0) = gm.prefill_cached(a, 0, ka).unwrap();
        let a0_ms = t_a0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(r0, 0, "{bk}: A starts from scratch");
        assert!(gm.kv_caps()[0] >= 400, "{bk}: A must grow past the base share: {:?}", gm.kv_caps());
        let cap_a = gm.kv_caps()[0];
        let t_dec = std::time::Instant::now();
        let mut want = Vec::new();
        let mut logits = l0.clone();
        for _ in 0..8 { let t = ops::argmax(&logits) as u32; want.push(t); logits = gm.step(t).unwrap(); }
        let decode_tok_s = 8.0 / t_dec.elapsed().as_secs_f64();

        // Divergence to short B parks A's saved prefix in the bounded RAM pool; reset shrinks slot 0 to 256.
        let t_b = std::time::Instant::now();
        let (_, rb) = gm.prefill_cached(b, 0, kb).unwrap();
        let b_ms = t_b.elapsed().as_secs_f64() * 1e3;
        assert!(rb < ka, "{bk}: B must diverge from A");
        assert_eq!(gm.kv_caps()[0], 256, "{bk}: B fits the base share without regrowing slot 0: {:?}", gm.kv_caps());
        assert!(gm.best_parked_prefix(owner, None, a, ka).is_some_and(|(n, _)| n == ka),
            "{bk}: A must be parked in RAM");

        // Returning A grows slot 0 back to its old capacity (trims the pool before fresh alloc) and restores A.
        let t_a1 = std::time::Instant::now();
        let (l1, r1) = gm.prefill_cached(a, 0, ka).unwrap();
        let a1_ms = t_a1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(r1, ka, "{bk}: the parked A prefix must be reused");
        assert_eq!(gm.kv_caps()[0], cap_a, "{bk}: returning A must regrow slot 0: {:?}", gm.kv_caps());
        let t_got = std::time::Instant::now();
        let mut got = Vec::new();
        let mut logits = l1.clone();
        for _ in 0..8 { let t = ops::argmax(&logits) as u32; got.push(t); logits = gm.step(t).unwrap(); }
        let got_tok_s = 8.0 / t_got.elapsed().as_secs_f64();
        assert_eq!(got, want, "{bk}: restored state must produce the same greedy tokens");
        let diff = max_diff(&l0, &l1);
        let range = l0.iter().copied().fold(f32::MIN, f32::max) - l0.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{bk} A/B/A pool-credit parity: caps {:?} reused {r1}/{ka} cached {r1} tokens, \
                   max |dlogit| {diff} (range {range}), turns A0 {a0_ms:.1} ms B(park) {b_ms:.1} ms \
                   A1(restore) {a1_ms:.1} ms, decode {decode_tok_s:.1}/{got_tok_s:.1} tok/s", gm.kv_caps());
        assert!(diff <= 0.02 * range, "{bk}: restored logits differ from fresh A by {diff}");
        for s in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(s), "{bk}: slot {s} buffers disagree with its capacity");
            assert!(!gm.kv_slot_invalid_flag(s), "{bk}: slot {s} is poisoned");
            assert!(!gm.kv_slot_has_pending_request(s), "{bk}: slot {s} leaked a request claim");
        }
        let diag = gm.kv_quota_diagnostics().expect("unified quota diagnostics");
        assert_eq!(diag["reserved_bytes"], 0, "{bk}: {diag}");
        assert_eq!(diag["inflight_bytes"], 0, "{bk}: {diag}");
        assert!(diag["live_bytes"].as_u64().unwrap() <= diag["quota_bytes"].as_u64().unwrap(), "{bk}: {diag}");
        gm.reset().unwrap();
    }
}

/// Issue #229 GPU parity (written, pending an authorised GPU window): two same-owner unscoped contexts A/B
/// alternate A→B→A under unified slot pressure with no L2 copy (`cache_ram=0`). Returning A must reclaim the
/// non-empty idle B slot through an exact committed format-2 L3 lease, restore A's exact L3 prefix, and continue
/// with fresh-prefill logits/greedy parity, exact scope isolation and zero leaked archive leases/quota claims.
#[test]
fn unified_l3_backup_preserves_victim_and_restores_aba_parity() {
    use rusting_strata::gpu_model::SavedStateProof;
    use rusting_strata::slot_archive::{Archive, ArchiveConfig, RESERVE_BYTES, start_async_segmented_restore};
    use std::sync::{Arc, Mutex};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(60)).unwrap();
    let b_ids = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(60)).unwrap();
    if a_ids.len() < 400 || b_ids.len() < 400 { eprintln!("SKIP: {} / {} tokens", a_ids.len(), b_ids.len()); return }
    let (a, b) = (&a_ids[..400], &b_ids[..400]);
    let (ka, kb, owner) = (300usize, 300usize, 7u64);
    let base = std::env::temp_dir().join(format!("strata-l3-aba-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(bk);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = Arc::new(Mutex::new(Archive::open(ArchiveConfig {
            dir, budget_bytes: RESERVE_BYTES + (64 << 30), min_tokens: 1, min_delta: 0, versions: 1,
        }).unwrap()));
        // Three slots at 768 unified tokens (base share 256): a 300-token prefix needs 766 rows and forces
        // another slot to its one-row floor, exercising both slot and pool pressure.
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 768, 64, 512 << 20, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 0; // no L2 copy: only committed exact L3 entries can preserve non-empty slots
        gm.owner = owner;
        gm.conversation = None;
        // Commit the exact saved boundaries as real format-2 archive entries (the S5c spill shape).
        gm.use_slot(0);
        gm.prefill(&a[..ka]).unwrap();
        let a_entry = archive.lock().unwrap().save_segmented_conv(&mut gm, 0, owner, None, "spill").unwrap();
        gm.use_slot(0);
        gm.reset().unwrap();
        gm.prefill(&b[..kb]).unwrap();
        let b_entry = archive.lock().unwrap().save_segmented_conv(&mut gm, 0, owner, None, "spill").unwrap();
        gm.use_slot(0);
        gm.reset().unwrap();
        assert_ne!(a_entry.id, b_entry.id);

        // Fresh A baseline: save its keep prefix, prefill the suffix and record its greedy continuation.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (l0, r0) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r0, 0, "{bk}: A starts from scratch");
        let mut want = Vec::new();
        let mut logits = l0.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            want.push(t);
            logits = gm.step(t).unwrap();
        }
        // L1/pool eviction: A only exists in its committed L3 entry; B fills slot 1 and grows past the base share.
        gm.use_slot(0);
        gm.reset().unwrap();
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = None;
        let (_, rb) = gm.prefill_cached(b, 0, kb).unwrap();
        assert_eq!(rb, 0, "{bk}: B starts from scratch");
        assert_eq!(gm.kv_caps()[1], 766, "{bk}: B grows slot 1: {:?}", gm.kv_caps());
        assert_eq!(gm.kv_caps()[0], 1, "{bk}: the empty slot 0 is at its floor");

        // Returning A: exact committed L3 lease of idle non-empty B authorizes reclaiming slot 1 while target 0
        // grows; the lease stays live through the seam, then the async reader restores A's prefix into slot 0.
        let b_tokens = gm.slot_saved(1).0.to_vec();
        let b_scope = gm.slot_saved_scope(1).clone();
        let fp = gm.slot_fingerprint();
        let (b_hit, b_lease) = archive.lock().unwrap()
            .lookup_exact_leased_conv(owner, None, &b[..kb], fp).unwrap()
            .expect("B's committed exact L3 entry");
        assert_eq!(b_hit.id, b_entry.id);
        assert_eq!(b_tokens, b[..kb]);
        let plan = gm.kv_admit_request(0, a.len()).unwrap();
        assert_eq!(plan.target, 766, "{bk}: restore plan target");
        assert_eq!(plan.victims, vec![1], "{bk}: restore plan victim");
        let proof = [SavedStateProof::L3 {
            slot: 1, lease: &b_lease, scope: &b_scope, tokens: &b_tokens, fingerprint: fp,
        }];
        gm.set_active(&[false, false, false]);
        gm.kv_apply_archive_restore_plan(0, &plan, &proof).unwrap();
        assert_eq!(gm.kv_caps(), &[766, 1, 1], "{bk}: target grew and victim reclaimed");
        assert!(gm.slot_tokens(1).is_empty() && gm.slot_saved(1).0.is_empty());
        assert!(b_lease.is_live(), "{bk}: caller L3 lease stays alive through shrink");
        let (a_hit, a_lease) = archive.lock().unwrap()
            .lookup_leased_conv(owner, None, a, ka, fp, gm.ctx()).unwrap()
            .expect("A's committed archive prefix");
        assert_eq!(a_hit.id, a_entry.id);
        let (rplan, mut source, reader) =
            start_async_segmented_restore(archive.clone(), a_hit.clone(), Some(a_lease)).unwrap();
        let mut between = |_g: &mut GpuModel| Ok(());
        gm.restore_segmented_from(0, &rplan.tokens, rplan.owner, rplan.conversation.as_deref(),
            rplan.rope_offset, &mut source, &mut between).unwrap();
        drop(source);
        reader.join().unwrap();
        drop(b_lease);
        assert_eq!(gm.slot_tokens(0), &a[..ka], "{bk}: restored A history");
        {
            let mut ar = archive.lock().unwrap();
            assert_eq!((ar.leases(&a_entry.id), ar.leases(&b_entry.id)), (0, 0), "{bk}: no leaked archive leases");
            assert!(ar.lookup_exact_leased_conv(owner + 1, None, &b[..kb], fp).unwrap().is_none(),
                "{bk}: another owner must not get B's exact L3 backup");
            assert!(ar.lookup_exact_leased_conv(owner, Some("other"), &b[..kb], fp).unwrap().is_none(),
                "{bk}: another conversation must not get B's exact L3 backup");
            assert!(ar.lookup_exact_leased_conv(owner, Some(""), &b[..kb], fp).unwrap().is_none(),
                "{bk}: an empty conversation is not the unscoped bucket");
        }
        // Continuation from the restored prefix reports cached=ka and matches fresh-prefill logits/greedy tokens.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (l1, r1) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(r1, ka, "{bk}: restored A prefix must be reused");
        let mut got = Vec::new();
        let mut logits = l1.clone();
        for _ in 0..8 {
            let t = ops::argmax(&logits) as u32;
            got.push(t);
            logits = gm.step(t).unwrap();
        }
        assert_eq!(got, want, "{bk}: restored continuation greedy tokens differ from fresh A");
        let diff = max_diff(&l0, &l1);
        let range = l0.iter().copied().fold(f32::MIN, f32::max) - l0.iter().copied().fold(f32::MAX, f32::min);
        eprintln!("{bk} L3 A/B/A restore: max |dlogit| {diff} (range {range})");
        assert!(diff <= 0.02 * range, "{bk}: restored logits differ from fresh A by {diff}");
        // B's saved state was not dropped: its exact L3 entry remains restorable and no quota claim leaked.
        let (hit_b, lease_b) = archive.lock().unwrap()
            .lookup_exact_leased_conv(owner, None, &b[..kb], fp).unwrap()
            .expect("B's saved state must survive the reclaim");
        assert_eq!(hit_b.id, b_entry.id);
        drop(lease_b);
        if let Some(d) = gm.kv_quota_diagnostics() {
            assert_eq!(d["reserved_bytes"].as_u64(), Some(0), "{bk}: leaked KV quota reservation: {d}");
            assert_eq!(d["inflight_bytes"].as_u64(), Some(0), "{bk}: leaked KV resize transaction: {d}");
        }
        gm.reset().unwrap();
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// Issue #234 GPU parity (written now; pending an authorised GPU/model window): Qwen4-35B-A3B with its MTP head
/// and a real mmproj runs two long same-owner unscoped contexts A/B, an image turn on A, then returns to A and B
/// under `--kv-unified` slot pressure with a bounded L2 pool. Both restored states, logits and greedy continuations
/// must match fresh-prefill oracles, with coherent capacities, valid slots and no leaked reservation.
#[test]
fn qwen4_image_turn_preserves_saved_prefix_parity_aba() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let mm = std::env::var_os("STRATA_QWEN4_MMPROJ").map(std::path::PathBuf::from)
        .filter(|m| m.exists())
        .or_else(|| rusting_strata::vision::find_sibling(&p));
    let Some(mm) = mm else {
        eprintln!("SKIP: no Qwen4 mmproj next to {} or in STRATA_QWEN4_MMPROJ", p.display());
        return
    };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_full = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(600)).unwrap();
    let b_full = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(600)).unwrap();
    if a_full.len() < 1801 || b_full.len() < 1801 {
        eprintln!("SKIP: Qwen4 tokenizer produced {} / {} tokens, need 1801", a_full.len(), b_full.len());
        return
    }
    let a = &a_full[..1800];
    let b = &b_full[..1801];
    let (ka, kb, owner) = (1799usize, 1800usize, 7u64);
    let proj = rusting_strata::vision::VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 0, 0]));
    let pre = proj.preprocess(&img).unwrap();
    let (nx, ny) = proj.count_tokens(pre.width, pre.height).unwrap();
    let feats = proj.encode(&pre).unwrap();
    let (vs, ve, vp) = (
        tok.token_id("<|vision_start|>").expect("vision_start token"),
        tok.token_id("<|vision_end|>").expect("vision_end token"),
        tok.token_id("<|image_pad|>").expect("image_pad token"),
    );
    let mut base = tok.encode("<|im_start|>user\nContext A: ").unwrap();
    base.extend_from_slice(&[vs, vp, ve]);
    base.extend(tok.encode("\nWhat is the main color of this image?<|im_end|>\n<|im_start|>assistant\n").unwrap());
    let image_prompt = rusting_strata::vision::expand_images(&base, vs, ve, vp, &[(nx, ny)]).unwrap();
    assert_eq!(image_prompt.images.len(), 1);
    let embs = vec![feats];
    let hashes = [0x234_u64];
    let mut saw_gpu = false;
    for (bk, gpu) in common::backends() {
        saw_gpu = true;
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 5000, 64, 512 << 20, 1, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        gm.owner = owner;
        gm.conversation = None;
        assert!(gm.kv_unified());
        assert!(gm.mtp_active(), "{bk}: Qwen4 fixture must load the MTP head onto the slots");
        // Fresh A on slot 0 and fresh B on slot 2: both grow to 2048 past the 1666 base share, the first growth
        // reclaiming only idle slot 1, the second fitting without touching A.
        gm.use_slot(0);
        gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        gm.use_slot(2);
        gm.prefill_cached(b, 0, kb).unwrap();
        assert_eq!(gm.slot_saved(2).0, &b[..kb]);
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048]);
        // Image turn on A's slot with the real projector; the MTP head is set aside.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (_, image_reused) = gm.prefill_image_cached_with(&image_prompt, &embs, &hashes, 0, 0, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: Qwen4+mmproj image turn failed: {e:#}"));
        assert_eq!(image_reused, 0);
        assert!(!gm.mtp_active(), "{bk}: fixture must enter the MTP head / drafts_off image branch");
        // Returning A restores its pre-image saved prefix.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits_a, reused_a) = gm.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(reused_a, ka, "{bk}: returning A must reuse its preserved prefix");
        assert_eq!(gm.slot_tokens(0), a);
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);
        assert_eq!(gm.slot_saved_scope(0).owner, owner);
        let state_a = (gm.slot_tokens(0).to_vec(), gm.slot_saved(0).0.to_vec(), gm.slot_saved_scope(0).clone());
        let mut greedy_a = Vec::new();
        let mut la = logits_a.clone();
        for _ in 0..4 {
            let t = ops::argmax(&la) as u32;
            greedy_a.push(t);
            la = gm.step(t).unwrap();
        }
        // Returning B reuses B's saved prefix too.
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let (logits_b, reused_b) = gm.prefill_cached(b, 0, kb).unwrap();
        assert_eq!(reused_b, kb, "{bk}: returning B must reuse its saved prefix");
        assert_eq!(gm.slot_tokens(2), b);
        assert_eq!(gm.slot_saved(2).0, &b[..kb]);
        assert_eq!(gm.slot_saved_scope(2).owner, owner);
        let state_b = (gm.slot_tokens(2).to_vec(), gm.slot_saved(2).0.to_vec(), gm.slot_saved_scope(2).clone());
        let mut greedy_b = Vec::new();
        let mut lb = logits_b.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lb) as u32;
            greedy_b.push(t);
            lb = gm.step(t).unwrap();
        }
        for slot in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(slot), "{bk}: slot {slot} incoherent");
            assert!(!gm.kv_slot_invalid_flag(slot), "{bk}: slot {slot} invalid");
            assert!(!gm.kv_slot_has_pending_request(slot), "{bk}: slot {slot} leaked reservation");
        }
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);
        drop(gm);
        // Fresh-prefill oracle for both sequences: compare exact state, logits and greedy output.
        let gpu2 = common::backend(bk).expect("oracle backend");
        let mut oracle = GpuModel::load_slots_kv_mtp(&m, gpu2, 5000, 64, 512 << 20, 1, 3, true).unwrap();
        oracle.adapt_every = 0;
        oracle.cache_ram = 1 << 30;
        oracle.owner = owner;
        oracle.conversation = None;
        oracle.use_slot(0);
        let (fresh_a, _) = oracle.prefill_cached(a, 0, ka).unwrap();
        assert_eq!(oracle.slot_tokens(0), state_a.0, "{bk}: restored A token history differs from fresh A");
        assert_eq!(oracle.slot_saved(0).0, state_a.1, "{bk}: restored A saved boundary differs from fresh A");
        assert_eq!(oracle.slot_saved_scope(0), &state_a.2, "{bk}: restored A saved scope differs from fresh A");
        let mut fresh_greedy_a = Vec::new();
        let mut lfa = fresh_a.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lfa) as u32;
            fresh_greedy_a.push(t);
            lfa = oracle.step(t).unwrap();
        }
        assert_eq!(greedy_a, fresh_greedy_a, "{bk}: restored A greedy tokens differ from fresh A");
        let diff_a = max_diff(&logits_a, &fresh_a);
        let range_a = fresh_a.iter().copied().fold(f32::MIN, f32::max) - fresh_a.iter().copied().fold(f32::MAX, f32::min);
        assert!(diff_a <= 0.05 * range_a, "{bk}: restored A logits differ from fresh by {diff_a} (range {range_a})");
        oracle.use_slot(0);
        oracle.reset().unwrap();
        oracle.owner = owner;
        oracle.conversation = None;
        let (fresh_b, _) = oracle.prefill_cached(b, 0, kb).unwrap();
        assert_eq!(oracle.slot_tokens(0), state_b.0, "{bk}: restored B token history differs from fresh B");
        assert_eq!(oracle.slot_saved(0).0, state_b.1, "{bk}: restored B saved boundary differs from fresh B");
        assert_eq!(oracle.slot_saved_scope(0), &state_b.2, "{bk}: restored B saved scope differs from fresh B");
        let mut fresh_greedy_b = Vec::new();
        let mut lfb = fresh_b.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lfb) as u32;
            fresh_greedy_b.push(t);
            lfb = oracle.step(t).unwrap();
        }
        assert_eq!(greedy_b, fresh_greedy_b, "{bk}: restored B greedy tokens differ from fresh B");
        let diff_b = max_diff(&logits_b, &fresh_b);
        let range_b = fresh_b.iter().copied().fold(f32::MIN, f32::max) - fresh_b.iter().copied().fold(f32::MAX, f32::min);
        assert!(diff_b <= 0.05 * range_b, "{bk}: restored B logits differ from fresh by {diff_b} (range {range_b})");
        eprintln!("{bk} image-turn A/B parity: dA={diff_a}/{range_a} dB={diff_b}/{range_b} greedyA={greedy_a:?} greedyB={greedy_b:?}");
    }
    if !saw_gpu { eprintln!("SKIP: no GPU backend opened"); }
}

/// Issue #256 GPU parity: Qwen4-35B-A3B with its real projector under three unified-KV slots (loaded without
/// the MTP head so both text and image prefills use the same main-forward batch path for bit-fair parity; the
/// MTP-head-aside path is covered by the `--mtp 1` E2E and the adjacent image-preservation parity tests).
/// One owner (`conversation=None`): A's long text prefix grows slot 0, B's long image context grows slot 2 and
/// leaves its saved image prefix image-shifted, then A's image turn (extending A's exact cache-key prefix) forces
/// growth to 3072 while B is idle and shifted. Releasing only non-target idle shifted B before planning preserves
/// B's image prefix in bounded L2; A's target is untouched, its image turn reuses A's prefix, and repeating B's
/// image turn restores B's prefix from L2. Restored/reused states, logits and greedy continuations must match
/// fresh-prefill oracles; capacities are coherent, slots valid, parked bytes bounded, no request remains pending.
/// Reports B's park/reset and L2 restore latency.
#[test]
fn qwen4_image_admission_releases_non_target_shifted_slot_parity_aba() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let mm = std::env::var_os("STRATA_QWEN4_MMPROJ").map(std::path::PathBuf::from)
        .filter(|m| m.exists())
        .or_else(|| rusting_strata::vision::find_sibling(&p));
    let Some(mm) = mm else {
        eprintln!("SKIP: no Qwen4 mmproj next to {} or in STRATA_QWEN4_MMPROJ", p.display());
        return
    };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let a_full = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(600)).unwrap();
    if a_full.len() < 1794 {
        eprintln!("SKIP: Qwen4 tokenizer produced {} tokens for A, need 1794", a_full.len());
        return
    }
    // keep=1792 (= 28 * 64) keeps the saved text prefix on a chunk boundary; the image prompt extends only that
    // saved prefix, so the reused prefill uses the same chunk splits as a fresh image-prompt prefill.
    let a = a_full[..1793].to_vec();
    let ka = a.len() - 1;
    let proj = rusting_strata::vision::VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 0, 0]));
    let pre = proj.preprocess(&img).unwrap();
    let (nx, ny) = proj.count_tokens(pre.width, pre.height).unwrap();
    let feats = proj.encode(&pre).unwrap();
    let (vs, ve, vp) = (
        tok.token_id("<|vision_start|>").expect("vision_start token"),
        tok.token_id("<|vision_end|>").expect("vision_end token"),
        tok.token_id("<|image_pad|>").expect("image_pad token"),
    );
    let b_text_full = tok.encode(&"Rivers and mountains shape the weather of a valley. ".repeat(600)).unwrap();
    if b_text_full.len() < 1780 {
        eprintln!("SKIP: Qwen4 tokenizer produced only {} tokens for B text, need 1780", b_text_full.len());
        return
    }
    let mut b_base = b_text_full[..1780].to_vec();
    b_base.extend_from_slice(&[vs, vp, ve]);
    b_base.extend(tok.encode("\nWhat is the main color of this image? Reply with one word.<|im_end|>\n<|im_start|>assistant\n").unwrap());
    let b_p = rusting_strata::vision::expand_images(&b_base, vs, ve, vp, &[(nx, ny)]).unwrap();
    assert!(b_p.ids.len() > 1666 && b_p.ids.len() <= 2048, "B image prompt {} rows", b_p.ids.len());
    // A's image prompt extends the saved text prefix with a new text tail before the image. The saved prefix is
    // a multiple of the 64-token prefill chunk, and the post-prefix text slice is longer than the short-prompt
    // decode fallback, so a reused prefill uses the same chunk splits as a fresh image-prompt prefill.
    let mut a_base = a[..ka].to_vec();
    a_base.extend(tok.encode(&"A quiet valley with rivers and mountains. ".repeat(35)).unwrap());
    a_base.extend_from_slice(&[vs, vp, ve]);
    let a_p = rusting_strata::vision::expand_images(&a_base, vs, ve, vp, &[(nx, ny)]).unwrap();
    assert!(a_p.ids.len() > 2048 && a_p.ids.len() <= 3072, "A image prompt {} rows", a_p.ids.len());
    let a_embs = vec![feats.clone()];
    let b_embs = vec![feats];
    let a_hashes = [0xA256_u64];
    let b_hashes = [0xB256_u64];
    let (a_keep, b_keep) = (a_p.ids.len() - 1, b_p.ids.len() - 1);
    let (a_keys, b_keys) = (a_p.cache_keys(&a_hashes), b_p.cache_keys(&b_hashes));
    let owner = 7u64;
    let mut saw_gpu = false;
    for (bk, gpu) in common::backends() {
        saw_gpu = true;
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 5000, 64, 512 << 20, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 256 << 20;
        gm.owner = owner;
        gm.conversation = None;
        assert!(gm.kv_unified());

        // A's long text prefix grows slot 0 to 2048 and reclaims only idle slot 1.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (_, ra) = gm.prefill_cached(&a, 0, ka).unwrap();
        assert_eq!(ra, 0);
        assert_eq!(gm.kv_caps(), &[2048, 1, 1666], "{bk}: A text must grow slot 0 and reclaim slot 1");
        assert_eq!(gm.slot_saved(0).0, &a[..ka]);

        // B's now-long image context grows slot 2 to 2048 and leaves its saved image state shifted.
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let (_, rb) = gm.prefill_image_cached_with(&b_p, &b_embs, &b_hashes, 0, b_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: B image prompt failed: {e:#}"));
        assert_eq!(rb, 0);
        assert_eq!(gm.kv_caps(), &[2048, 1, 2048], "{bk}: B must grow slot 2 without touching A");
        assert_ne!(gm.slot_rope_offset(2), 0, "{bk}: B must be image-shifted");
        assert_eq!(gm.slot_saved(2).0, &b_keys[..b_keep]);

        // A remains the affinity-selected target (its saved text prefix matches A's image cache keys).
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        assert!(a_keys[..a_keep].starts_with(gm.slot_saved(0).0), "{bk}: A saved prefix must match its image keys");
        let before_tokens = gm.slot_tokens(0).to_vec();
        let before_saved = gm.slot_saved(0).0.to_vec();

        // Release the non-target idle shifted B slot before A's image plan: B's image prefix is parked in L2 and
        // its slot is reset to the base share. Time the park/reset.
        let t_park = std::time::Instant::now();
        assert!(gm.reset_idle_image_slot(2).unwrap(), "{bk}: idle shifted B must be released");
        let park_ms = t_park.elapsed().as_secs_f64() * 1e3;
        assert_eq!(gm.kv_caps(), &[2048, 1, 1666], "{bk}: released B must return to the base share");
        assert!(gm.slot_tokens(2).is_empty() && gm.slot_rope_offset(2) == 0);

        // A's image admission plans growth to 3072 with no shifted victim, leaving A's target state untouched.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        gm.set_active(&[false, false, false]);
        let plan = gm.kv_admit_request(0, a_p.ids.len()).unwrap();
        assert_eq!(plan.target, 3072, "{bk}: A image plan target");
        assert!(plan.victims.is_empty(), "{bk}: released B must leave no victim in A's plan: {plan:?}");
        gm.preserve_image_source(0).unwrap();
        gm.kv_apply_request(0, true).unwrap();
        assert_eq!(gm.kv_caps(), &[3072, 1, 1666]);
        assert_eq!(gm.slot_tokens(0), &before_tokens[..], "{bk}: A target must not be reset");
        assert_eq!(gm.slot_saved(0).0, &before_saved[..], "{bk}: A saved prefix must stay resident");
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits_a, reused_a) = gm.prefill_image_cached_with(&a_p, &a_embs, &a_hashes, 0, a_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: A image turn failed: {e:#}"));
        assert!(logits_a.iter().all(|x| x.is_finite()), "{bk}: A image logits must be finite");
        assert!(reused_a >= ka, "{bk}: A image turn must reuse its prefix, got {reused_a}");
        assert_ne!(gm.slot_rope_offset(0), 0, "{bk}: A image turn must leave slot 0 shifted");
        assert_eq!(gm.slot_tokens(0), &a_p.ids[..]);
        assert_eq!(gm.slot_saved(0).0, &a_keys[..a_keep]);
        let state_a = (gm.slot_tokens(0).to_vec(), gm.slot_saved(0).0.to_vec(), gm.slot_saved_scope(0).clone());
        let mut greedy_a = Vec::new();
        let mut la = logits_a.clone();
        for _ in 0..4 {
            let t = ops::argmax(&la) as u32;
            greedy_a.push(t);
            la = gm.step(t).unwrap();
        }

        // Repeating B's image turn: release idle shifted A, admit B on the freed slot, and time the L2 restore
        // turn (the full repeated image prefill reusing B's parked prefix).
        assert!(gm.reset_idle_image_slot(0).unwrap(), "{bk}: idle shifted A must be released");
        assert_eq!(gm.kv_caps(), &[1666, 1, 1666]);
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        gm.set_active(&[false, false, false]);
        let plan_b = gm.kv_admit_request(2, b_p.ids.len()).unwrap();
        assert_eq!(plan_b.target, 2048, "{bk}: B repeat plan target");
        assert!(plan_b.victims.is_empty(), "{bk}: B repeat must not need a victim: {plan_b:?}");
        gm.preserve_image_source(2).unwrap();
        gm.kv_apply_request(2, true).unwrap();
        assert_eq!(gm.kv_caps(), &[1666, 1, 2048]);
        gm.use_slot(2);
        gm.owner = owner;
        gm.conversation = None;
        let t_restore = std::time::Instant::now();
        let (logits_b, reused_b) = gm.prefill_image_cached_with(&b_p, &b_embs, &b_hashes, 0, b_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: repeated B image turn failed: {e:#}"));
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1e3;
        assert!(logits_b.iter().all(|x| x.is_finite()), "{bk}: repeated B logits must be finite");
        assert_eq!(reused_b, b_keep, "{bk}: repeated B must reuse its bounded L2 image prefix");
        assert_ne!(gm.slot_rope_offset(2), 0, "{bk}: repeated B image must be shifted again");
        assert_eq!(gm.slot_tokens(2), &b_p.ids[..]);
        assert_eq!(gm.slot_saved(2).0, &b_keys[..b_keep]);
        let state_b = (gm.slot_tokens(2).to_vec(), gm.slot_saved(2).0.to_vec(), gm.slot_saved_scope(2).clone());
        let mut greedy_b = Vec::new();
        let mut lb = logits_b.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lb) as u32;
            greedy_b.push(t);
            lb = gm.step(t).unwrap();
        }
        for s in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(s), "{bk}: slot {s} incoherent");
            assert!(!gm.kv_slot_invalid_flag(s), "{bk}: slot {s} invalid");
            assert!(!gm.kv_slot_has_pending_request(s), "{bk}: slot {s} leaked a pending request");
        }
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64, "{bk}: parked bytes exceeded cache_ram");
        if let Some(d) = gm.kv_quota_diagnostics() {
            assert_eq!(d["reserved_bytes"].as_u64(), Some(0), "{bk}: leaked quota reservation: {d}");
            assert_eq!(d["inflight_bytes"].as_u64(), Some(0), "{bk}: leaked quota transaction: {d}");
        }
        drop(gm);

        // Fresh-prefill oracle for both image prompts: states, logits, greedy continuations.
        let gpu2 = common::backend(bk).expect("oracle backend");
        let mut oracle = GpuModel::load_slots_kv(&m, gpu2, 5000, 64, 512 << 20, 3, true).unwrap();
        oracle.adapt_every = 0;
        oracle.cache_ram = 256 << 20;
        oracle.owner = owner;
        oracle.conversation = None;
        oracle.use_slot(0);
        let (fresh_a, fresh_reused_a) = oracle.prefill_image_cached_with(&a_p, &a_embs, &a_hashes, 0, a_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: fresh A oracle failed: {e:#}"));
        assert_eq!(fresh_reused_a, 0);
        assert_eq!(oracle.slot_tokens(0), state_a.0, "{bk}: restored A history differs from fresh oracle");
        assert_eq!(oracle.slot_saved(0).0, state_a.1, "{bk}: restored A saved boundary differs from fresh oracle");
        assert_eq!(oracle.slot_saved_scope(0), &state_a.2, "{bk}: restored A saved scope differs from fresh oracle");
        let mut fresh_greedy_a = Vec::new();
        let mut lfa = fresh_a.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lfa) as u32;
            fresh_greedy_a.push(t);
            lfa = oracle.step(t).unwrap();
        }
        assert_eq!(greedy_a, fresh_greedy_a, "{bk}: restored A greedy continuation differs from fresh oracle");
        let diff_a = logits_a.iter().zip(&fresh_a).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let range_a = fresh_a.iter().copied().fold(f32::MIN, f32::max) - fresh_a.iter().copied().fold(f32::MAX, f32::min);
        assert!(diff_a <= 0.05 * range_a, "{bk}: restored A logits differ from fresh by {diff_a} (range {range_a})");
        oracle.use_slot(0);
        oracle.reset().unwrap();
        oracle.owner = owner;
        oracle.conversation = None;
        let (fresh_b, fresh_reused_b) = oracle.prefill_image_cached_with(&b_p, &b_embs, &b_hashes, 0, b_keep, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: fresh B oracle failed: {e:#}"));
        assert_eq!(fresh_reused_b, 0);
        assert_eq!(oracle.slot_tokens(0), state_b.0, "{bk}: restored B history differs from fresh oracle");
        assert_eq!(oracle.slot_saved(0).0, state_b.1, "{bk}: restored B saved boundary differs from fresh oracle");
        assert_eq!(oracle.slot_saved_scope(0), &state_b.2, "{bk}: restored B saved scope differs from fresh oracle");
        let mut fresh_greedy_b = Vec::new();
        let mut lfb = fresh_b.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lfb) as u32;
            fresh_greedy_b.push(t);
            lfb = oracle.step(t).unwrap();
        }
        assert_eq!(greedy_b, fresh_greedy_b, "{bk}: restored B greedy continuation differs from fresh oracle");
        let diff_b = logits_b.iter().zip(&fresh_b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let range_b = fresh_b.iter().copied().fold(f32::MIN, f32::max) - fresh_b.iter().copied().fold(f32::MAX, f32::min);
        assert!(diff_b <= 0.05 * range_b, "{bk}: restored B logits differ from fresh by {diff_b} (range {range_b})");
        eprintln!("{bk} image-victim parity: A_reused={reused_a} dA={diff_a}/{range_a} B_reused={reused_b} dB={diff_b}/{range_b} B_park_reset={park_ms:.2}ms B_L2_restore_turn={restore_ms:.2}ms greedyA={greedy_a:?} greedyB={greedy_b:?}");
    }
    if !saw_gpu { eprintln!("SKIP: no GPU backend opened"); }
}

/// Issue #239 GPU parity: Qwen4-35B-A3B with its MTP head and real projector repeats an image prompt after an
/// interleaved text turn (and the scheduler-style idle release of the shifted image slot). The second image turn
/// must restore the parked head-aside prefix from the bounded L2 pool (`reused == saved prefix`) and match a fresh
/// prefill oracle in state, logits and greedy output, with coherent capacities and no leaked reservation.
#[test]
fn qwen4_repeated_image_prefix_reuses_across_text_turn_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let mm = std::env::var_os("STRATA_QWEN4_MMPROJ").map(std::path::PathBuf::from)
        .filter(|m| m.exists())
        .or_else(|| rusting_strata::vision::find_sibling(&p));
    let Some(mm) = mm else {
        eprintln!("SKIP: no Qwen4 mmproj next to {} or in STRATA_QWEN4_MMPROJ", p.display());
        return
    };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut base = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(600)).unwrap();
    if base.len() < 1750 {
        eprintln!("SKIP: Qwen4 tokenizer produced only {} tokens, need 1750", base.len());
        return
    }
    base.truncate(1750);
    let proj = rusting_strata::vision::VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 0, 0]));
    let pre = proj.preprocess(&img).unwrap();
    let (nx, ny) = proj.count_tokens(pre.width, pre.height).unwrap();
    let feats = proj.encode(&pre).unwrap();
    let (vs, ve, vp) = (
        tok.token_id("<|vision_start|>").expect("vision_start token"),
        tok.token_id("<|vision_end|>").expect("vision_end token"),
        tok.token_id("<|image_pad|>").expect("image_pad token"),
    );
    base.extend_from_slice(&[vs, vp, ve]);
    base.extend(tok.encode("\nWhat is the main color of this image? Answer with one word.<|im_end|>\n<|im_start|>assistant\n").unwrap());
    let p1 = rusting_strata::vision::expand_images(&base, vs, ve, vp, &[(nx, ny)]).unwrap();
    assert_eq!(p1.images.len(), 1);
    let keep1 = p1.ids.len() - 1;
    let extra = tok.encode(" Continue with a short sentence.").unwrap();
    assert!(!extra.is_empty());
    let mut p2 = p1.clone();
    let start = p1.next_position;
    for (i, &t) in extra.iter().enumerate() {
        p2.ids.push(t);
        p2.positions.push([start + i as i32; 4]);
    }
    p2.next_position = start + extra.len() as i32;
    let keep2 = p2.ids.len() - 1;
    let embs = vec![feats];
    let hashes = [0x239_u64];
    let keys2 = p2.cache_keys(&hashes);
    let owner = 7u64;
    let text = tok.encode("<|im_start|>user\nInterleaved text request.<|im_end|>\n<|im_start|>assistant\n").unwrap();
    let mut saw_gpu = false;
    for (bk, gpu) in common::backends() {
        saw_gpu = true;
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 5000, 64, 512 << 20, 1, 3, true).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        gm.owner = owner;
        gm.conversation = None;
        assert!(gm.kv_unified());
        assert!(gm.mtp_active(), "{bk}: Qwen4 fixture must load the MTP head onto the slots");
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (_, first_reused) = gm.prefill_image_cached_with(&p1, &embs, &hashes, 0, keep1, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: first image prompt failed: {e:#}"));
        assert_eq!(first_reused, 0);
        assert!(!gm.mtp_active(), "{bk}: the image prompt must set the draft head aside");
        assert_eq!(gm.slot_saved(0).0, &p1.cache_keys(&hashes)[..keep1]);
        // Scheduler releases the idle shifted image slot before the text admission; the image prefix parks in L2.
        assert!(gm.reset_idle_image_slot(0).unwrap(), "{bk}: the image slot must be idle and shifted");
        // Interleaved text takes the draft head back; the parked head-aside image state stays in L2.
        gm.use_slot(1);
        gm.owner = owner;
        gm.conversation = None;
        let (_, text_reused) = gm.prefill_cached(&text, 0, text.len() - 1)
            .unwrap_or_else(|e| panic!("{bk}: interleaved text failed: {e:#}"));
        assert_eq!(text_reused, 0);
        assert!(gm.mtp_active(), "{bk}: text must restore the draft head");
        // Repeated image turn restores the saved prefix from L2 and continues from it.
        gm.use_slot(0);
        gm.owner = owner;
        gm.conversation = None;
        let (logits, second_reused) = gm.prefill_image_cached_with(&p2, &embs, &hashes, 0, keep2, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: repeated image prompt failed: {e:#}"));
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(second_reused, keep1, "{bk}: the repeated image turn must reuse the saved image prefix");
        assert!(!gm.mtp_active(), "{bk}: the repeated image prompt must set the draft head aside again");
        assert_eq!(gm.slot_tokens(0), &p2.ids[..], "{bk}: restored image token history differs");
        assert_eq!(gm.slot_saved(0).0, &keys2[..keep2]);
        assert_eq!(gm.slot_saved_scope(0).owner, owner);
        assert_eq!(gm.slot_pos(0), p2.ids.len());
        let state = (gm.slot_tokens(0).to_vec(), gm.slot_saved(0).0.to_vec(), gm.slot_saved_scope(0).clone());
        let mut greedy = Vec::new();
        let mut l = logits.clone();
        for _ in 0..4 {
            let t = ops::argmax(&l) as u32;
            greedy.push(t);
            l = gm.step(t).unwrap();
        }
        for slot in 0..3 {
            assert!(gm.kv_slot_capacity_coherent(slot), "{bk}: slot {slot} incoherent");
            assert!(!gm.kv_slot_invalid_flag(slot), "{bk}: slot {slot} invalid");
            assert!(!gm.kv_slot_has_pending_request(slot), "{bk}: slot {slot} leaked reservation");
        }
        assert!(gm.parked_cache_snapshot().bytes <= gm.cache_ram as u64);
        drop(gm);
        // Fresh-prefill oracle for the repeated prompt.
        let gpu2 = common::backend(bk).expect("oracle backend");
        let mut oracle = GpuModel::load_slots_kv_mtp(&m, gpu2, 5000, 64, 512 << 20, 1, 3, true).unwrap();
        oracle.adapt_every = 0;
        oracle.cache_ram = 1 << 30;
        oracle.owner = owner;
        oracle.conversation = None;
        oracle.use_slot(0);
        let (fresh, fresh_reused) = oracle.prefill_image_cached_with(&p2, &embs, &hashes, 0, keep2, &mut |_| Ok(()))
            .unwrap_or_else(|e| panic!("{bk}: fresh oracle image prompt failed: {e:#}"));
        assert_eq!(fresh_reused, 0);
        assert_eq!(oracle.slot_tokens(0), state.0, "{bk}: restored image token history differs from fresh");
        assert_eq!(oracle.slot_saved(0).0, state.1, "{bk}: restored image saved boundary differs from fresh");
        assert_eq!(oracle.slot_saved_scope(0), &state.2, "{bk}: restored image saved scope differs from fresh");
        let mut fresh_greedy = Vec::new();
        let mut lf = fresh.clone();
        for _ in 0..4 {
            let t = ops::argmax(&lf) as u32;
            fresh_greedy.push(t);
            lf = oracle.step(t).unwrap();
        }
        assert_eq!(greedy, fresh_greedy, "{bk}: restored image greedy tokens differ from fresh");
        let diff = max_diff(&logits, &fresh);
        let range = fresh.iter().copied().fold(f32::MIN, f32::max) - fresh.iter().copied().fold(f32::MAX, f32::min);
        assert!(diff <= 0.05 * range, "{bk}: restored image logits differ from fresh by {diff} (range {range})");
        eprintln!("{bk} repeated-image prefix parity: reused={second_reused} diff={diff}/{range} greedy={greedy:?}");
    }
    if !saw_gpu { eprintln!("SKIP: no GPU backend opened"); }
}

/// A prompt that continues only a prefix of the slot's live sequence (the client lost the reply's last token, e.g.
/// a reply cut mid-token by `max_tokens`) reuses the common prefix: the write cursor moves back when the model can
/// rewind.
#[test]
fn cache_reuses_the_common_prefix_of_a_diverged_tail() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    if ids.len() < 360 { eprintln!("SKIP: {} tokens, need 360", ids.len()); return }
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 1024, 64, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids[..340]).unwrap();
        // A final two-token verify writes the DeltaNet snapshots a tail rewind uses; the live sequence is 342.
        gm.verify(&ids[340..342]).unwrap();
        // The next request shares 341 tokens, then diverges (a distinct token, not the periodic test text); its
        // history boundary (`keep`) is 350.
        let other = tok.encode("Zebra quantum xylophone").unwrap();
        assert_ne!(other[0], ids[341], "{bk}: test prompt collides at 341");
        let mut second = ids[..341].to_vec();
        second.extend_from_slice(&other);
        second.extend_from_slice(&ids[350..390]);
        if gm.slot_live_match(0, &second, 350) == 0 {
            eprintln!("{bk}: model cannot rewind its live sequence; skip");
            continue;
        }
        let (_, reused) = gm.prefill_cached(&second, 0, 350).unwrap();
        assert_eq!(reused, 341, "{bk}: common prefix");
        assert_eq!(gm.slot_tokens(0), &second[..], "{bk}: history after rewind");
        gm.reset().unwrap();
    }
}

/// A collecting [`SegmentSink`]: keeps a v2 checkpoint's pieces in memory so a test can inspect the recurrent
/// payload without the archive or the disk.
#[derive(Default)]
struct CollectSegments {
    tokens: Vec<u32>,
    segments: Vec<(usize, usize, Vec<u8>)>,
    state: Vec<u8>,
    next: usize,
}

impl rusting_strata::gpu_model::SegmentSink for CollectSegments {
    fn begin(&mut self, tokens: &[u32], _owner: u64, _fingerprint: u64, _rope_offset: i32) -> anyhow::Result<()> {
        self.tokens = tokens.to_vec();
        Ok(())
    }

    fn put(&mut self, _parent: Option<&str>, tokens: &[u32], payload: &[u8]) -> anyhow::Result<String> {
        let start = self.next;
        self.next += tokens.len();
        self.segments.push((start, start + tokens.len(), payload.to_vec()));
        Ok(format!("segment-{}", self.segments.len() - 1))
    }

    fn state(&mut self, _tokens: &[u32], payload: &[u8]) -> anyhow::Result<()> {
        self.state = payload.to_vec();
        Ok(())
    }

    fn finish(&mut self) -> anyhow::Result<()> { Ok(()) }
}

/// The two checkpoint writers #73 covers: the v1 full stream and the v2 segmented save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointWriter { V1, V2 }

fn take_checkpoint(gm: &mut GpuModel, writer: CheckpointWriter) {
    match writer {
        CheckpointWriter::V1 => {
            let mut stream = Vec::new();
            gm.save_slot_to(0, &mut stream).unwrap();
            assert!(!stream.is_empty(), "the v1 checkpoint wrote no bytes");
        }
        CheckpointWriter::V2 => {
            let owner = gm.slot_owner(0);
            let mut sink = CollectSegments::default();
            gm.save_segmented_to(0, owner, &mut sink, &mut |_: &mut GpuModel| -> anyhow::Result<()> { Ok(()) })
                .unwrap();
            assert!(!sink.state.is_empty(), "the v2 checkpoint wrote no recurrent state");
        }
    }
}

/// Prefill a 340-token prompt (the saved boundary at 300), decode three tokens (live = 343), then checkpoint. The
/// checkpoint must leave `saved`/`saved_ids` at the prompt boundary while the live sequence stays at 343. Returns the
/// live history.
fn stage_checkpoint(gm: &mut GpuModel, writer: CheckpointWriter, ids: &[u32], label: &str) -> Vec<u32> {
    gm.use_slot(0);
    gm.reset().unwrap();
    let (_, reused) = gm.prefill_cached(&ids[..340], 0, 300).unwrap();
    assert_eq!(reused, 0, "{label}: a fresh prompt reused {reused}");
    let mut live = ids[..340].to_vec();
    for _ in 0..3 {
        gm.step(42).unwrap();
        live.push(42);
    }

    take_checkpoint(gm, writer);

    assert_eq!(gm.slot_saved(0).0, &ids[..300], "{label}: the checkpoint moved the prompt snapshot");
    assert_eq!(gm.slot_pos(0), live.len(), "{label}: the checkpoint moved the live position");
    assert_eq!(gm.slot_tokens(0), &live[..], "{label}: the checkpoint changed the live history");
    live
}

/// The prompt boundary is still the prompt's first 300 tokens, so a prompt that rewrites the tail of the last reply
/// reuses exactly those 300 and its continuation logits equal a fresh prefill.
fn assert_tail_rewrite_reuses_the_snapshot(gm: &mut GpuModel, ids: &[u32], other: &[u32], label: &str) {
    let mut second = ids[..300].to_vec();
    second.extend_from_slice(other);
    second.extend_from_slice(&ids[300..340]);
    let keep = second.len() - 1;
    let (got, reused) = gm.prefill_cached(&second, 0, keep).unwrap();
    assert_eq!(reused, 300, "{label}: a tail rewrite reused {reused} tokens, expected the 300-token prompt boundary");
    assert_eq!(gm.slot_tokens(0), &second[..], "{label}: history after the tail rewrite");

    // The same chunk boundaries from a clean slot are the reference (the cached path prefills 300..keep, then keep..).
    gm.reset().unwrap();
    let _ = gm.prefill(&second[..300]).unwrap();
    let _ = gm.prefill(&second[300..keep]).unwrap();
    let want = gm.prefill(&second[keep..]).unwrap();
    let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("{label}: tail rewrite max |dlogit| {diff:.3e}");
    assert_eq!(ops::argmax(&got), ops::argmax(&want), "{label}: logits after the tail rewrite");
    assert!(diff <= 1e-4, "{label}: logits after the tail rewrite differ by {diff}");
}

/// A prompt that diverges before the saved boundary cannot reuse it: the slot resets and the logits equal a fresh
/// prefill.
fn assert_divergence_before_the_snapshot_resets(gm: &mut GpuModel, ids: &[u32], other: &[u32], label: &str) {
    let mut second = ids[..200].to_vec();
    second.extend_from_slice(other);
    second.extend_from_slice(&ids[250..340]);
    let keep = second.len() - 1;
    let (got, reused) = gm.prefill_cached(&second, 0, keep).unwrap();
    assert_eq!(reused, 0, "{label}: a prompt diverging before the saved boundary reused {reused}");
    assert_eq!(gm.slot_tokens(0), &second[..], "{label}: history after the divergence");

    gm.reset().unwrap();
    let _ = gm.prefill(&second[..keep]).unwrap();
    let want = gm.prefill(&second[keep..]).unwrap();
    let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("{label}: divergence max |dlogit| {diff:.3e}");
    assert_eq!(ops::argmax(&got), ops::argmax(&want), "{label}: logits after the divergence");
    assert!(diff <= 1e-4, "{label}: logits after the divergence differ by {diff}");
}

/// A checkpoint (the save taken because the client's history diverged from the live one) must not overwrite the
/// prompt-cache snapshot: the next prompt that rewrites only the tail of the last reply still reuses the saved prefix
/// instead of re-prefilling the whole conversation. Regression for #73; the v1 and v2 writers, single slot,
/// `--kv-unified` and the MTP draft row are all covered. (GPU integration test; not part of the CPU-only pass.)
#[test]
fn checkpoint_keeps_the_prompt_snapshot() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    assert!(ids.len() >= 340, "the test prompt produced {} tokens, need 340", ids.len());
    let other = tok.encode("Zebra quantum xylophone").unwrap();
    assert_ne!(other[0], ids[300], "the test prompt collides at 300");

    for bk in ["cuda", "vulkan"] {
        for (name, unified, mtp) in [("single", false, false), ("unified-2-slots", true, false), ("mtp-2-slots", false, true)] {
            for writer in [CheckpointWriter::V1, CheckpointWriter::V2] {
                let Some(gpu) = common::backend(bk) else { continue };
                let mut gm = if mtp {
                    GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, 1, 2, unified).unwrap()
                } else if unified {
                    GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 2, true).unwrap()
                } else {
                    GpuModel::load(&m, gpu, 1024, 64, 512 << 20, 0).unwrap()
                };
                gm.adapt_every = 0;
                gm.owner = 7;
                let label = format!("{bk} {name} {writer:?}");
                eprintln!("{label}");
                stage_checkpoint(&mut gm, writer, &ids, &label);
                assert_tail_rewrite_reuses_the_snapshot(&mut gm, &ids, &other, &label);
                stage_checkpoint(&mut gm, writer, &ids, &label);
                assert_divergence_before_the_snapshot_resets(&mut gm, &ids, &other, &label);
            }
        }
    }
}

/// The checkpoint stream is the live state, not the prompt boundary: a v1 stream saved after the reply was decoded
/// restores into another slot and continues like the uninterrupted slot. It fails if the writer ever serializes the
/// prompt boundary instead of the live sequence. (GPU integration test; not part of the CPU-only pass.)
#[test]
fn checkpoint_stream_is_the_live_state() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    assert!(ids.len() >= 340, "the test prompt produced {} tokens, need 340", ids.len());
    let tail = tok.encode("Zebra quantum xylophone").unwrap();

    for bk in ["cuda", "vulkan"] {
        let Some(gpu) = common::backend(bk) else { continue };
        eprintln!("{bk}");
        let mut gm = GpuModel::load_slots(&m, gpu, 1024, 64, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        gm.prefill(&ids[..340]).unwrap();
        let mut live = ids[..340].to_vec();
        for _ in 0..3 {
            gm.step(42).unwrap();
            live.push(42);
        }

        // The checkpoint is taken because the client's history diverged: the payload must still be the live state.
        let mut stream = Vec::new();
        gm.save_slot_to(0, &mut stream).unwrap();
        gm.restore_slot_from(1, &mut std::io::Cursor::new(&stream), false).unwrap();
        assert_eq!(gm.slot_tokens(1), &live[..], "{bk}: the checkpoint stream lost the decoded tail");
        assert_eq!(gm.slot_pos(1), live.len(), "{bk}: the checkpoint stream moved the position");

        // Continue both slots with the same prompt: the restored slot must produce the live slot's logits.
        let mut cont = live.clone();
        cont.extend_from_slice(&tail);
        let keep = live.len();
        gm.use_slot(0);
        let (want, r0) = gm.prefill_cached(&cont, 0, keep).unwrap();
        assert_eq!(r0, keep, "{bk}: the live slot reused {r0}");
        gm.use_slot(1);
        let (got, r1) = gm.prefill_cached(&cont, 0, keep).unwrap();
        assert_eq!(r1, keep, "{bk}: the restored slot reused {r1}");
        let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("{bk}: restored continuation max |dlogit| {diff:.3e}");
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "{bk}: restored continuation argmax");
        assert!(diff <= 1e-4, "{bk}: restored continuation logits differ by {diff}");
    }
}

/// A verify on another slot must not overwrite the snapshots slot 0 needs for its tail rewind.
#[test]
fn tail_snapshots_are_per_slot() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    if ids.len() < 400 { eprintln!("SKIP: {} tokens, need 400", ids.len()); return }
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, 2, 2, false).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        gm.prefill(&ids[..340]).unwrap();
        gm.verify(&ids[340..342]).unwrap();
        // Slot 1 verifies too: with one global snapshot set this would replace slot 0's.
        gm.use_slot(1);
        gm.prefill(&ids[..200]).unwrap();
        gm.verify(&ids[200..203]).unwrap();
        gm.use_slot(0);
        let other = tok.encode("Zebra quantum xylophone").unwrap();
        assert_ne!(other[0], ids[341], "{bk}: test prompt collides at 341");
        let mut second = ids[..341].to_vec();
        second.extend_from_slice(&other);
        second.extend_from_slice(&ids[350..390]);
        if gm.slot_live_match(0, &second, 350) == 0 {
            eprintln!("{bk}: model cannot rewind its live sequence; skip");
            continue;
        }
        let (_, reused) = gm.prefill_cached(&second, 0, 350).unwrap();
        assert_eq!(reused, 341, "{bk}: common prefix after another slot verified");
        assert_eq!(gm.slot_tokens(0), &second[..], "{bk}: history after rewind");
    }
}

/// Save a slot, reset, restore it, and continue: the next-token logits are the same as an uninterrupted run.
#[test]
fn slot_save_restore_round_trip() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 1024, 64, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids).unwrap();
        gm.step(42).unwrap();
        let path = std::env::temp_dir().join(format!("strata-slot-{}-{bk}.bin", std::process::id()));
        let written = gm.save_slot_file(0, &path).unwrap();
        assert!(written > 0, "{bk}: empty slot file");
        let mut want = ids.clone();
        want.push(42);
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: saved history");
        let n = want.len();
        let first = gm.step(43).unwrap();
        gm.reset().unwrap();
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: reset before restore");
        gm.restore_slot_file(0, &path, false).unwrap();
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: restored history");
        let second = gm.step(43).unwrap();
        let diff = first.iter().zip(&second).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("{bk}: restored next-token max |dlogit| {diff:.3e}");
        assert_eq!(ops::argmax(&first), ops::argmax(&second), "{bk}: restored argmax");
        assert!(diff <= 1e-4, "{bk}: restored logits differ by {diff}");
        assert_eq!(gm.erase_slot(0).unwrap(), n + 1, "{bk}: erased count");
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: erase clears history");
        let _ = std::fs::remove_file(&path);
    }
}

/// A reader that returns `data` up to `fail_at` bytes, then errors: the staged generic restore must leave every slot
/// untouched when the stream cannot be completed.
struct FailAfterBytes { data: Vec<u8>, sent: usize, fail_at: usize }

impl std::io::Read for FailAfterBytes {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        if self.sent >= self.fail_at {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, "injected read failure"));
        }
        let n = (self.fail_at - self.sent).min(b.len()).min(self.data.len().saturating_sub(self.sent));
        if n == 0 { return Ok(0); }
        b[..n].copy_from_slice(&self.data[self.sent..self.sent + n]);
        self.sent += n;
        Ok(n)
    }
}

/// A rejected v1 restore (truncated payload, bad footer, trailing bytes, or a non-seekable stream that fails
/// mid-copy) leaves the target conversation and every other resident slot exactly as they were. (GPU integration
/// test; not part of the CPU-only pass.)
#[test]
fn slot_restore_rejects_bad_file_without_touching_slots() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40)).unwrap();
    assert!(ids.len() >= 300, "{} tokens, need 300", ids.len());
    let base = std::env::temp_dir().join(format!("strata-slot-reject-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(bk);
        std::fs::create_dir_all(&dir).unwrap();
        let mut gm = GpuModel::load_slots(&m, gpu, 1024, 64, 512 << 20, 3).unwrap();
        gm.adapt_every = 0;

        // A valid snapshot to corrupt later.
        gm.use_slot(2);
        gm.prefill(&ids[..300]).unwrap();
        let good = dir.join("good.slot");
        gm.save_slot_file(2, &good).unwrap();
        let raw = std::fs::read(&good).unwrap();

        // The target and another slot hold different conversations.
        gm.use_slot(0);
        gm.prefill(&tok.encode("The capital of France is").unwrap()).unwrap();
        gm.use_slot(1);
        gm.prefill(&tok.encode("Rust is a systems language").unwrap()).unwrap();
        let target = gm.slot_tokens(0).to_vec();
        let target_pos = gm.slot_pos(0);
        let other = gm.slot_tokens(1).to_vec();
        let other_pos = gm.slot_pos(1);
        let caps = gm.kv_caps().to_vec();

        let mut truncated = raw.clone();
        // Remove the last payload byte and the footer: every frame length is intact, but the payload is short.
        truncated.truncate(raw.len() - 17);
        let mut bad_footer = raw.clone();
        let footer = bad_footer.len() - 16;
        bad_footer[footer] ^= 0xff;
        let mut trailing = raw.clone();
        trailing.extend_from_slice(b"garbage");

        for (what, bytes, expected) in [
            ("truncated", truncated, "reading footer magic"),
            ("bad footer", bad_footer, "bad slot footer magic"),
            ("trailing", trailing, "trailing bytes after the footer"),
        ] {
            let path = dir.join(format!("{what}.slot"));
            std::fs::write(&path, &bytes).unwrap();
            let err = gm.restore_slot_file(0, &path, false).unwrap_err();
            let msg = format!("{err:#}");
            eprintln!("{bk} {what}: {msg}");
            assert!(msg.contains(expected), "{bk}: {what} gave {msg}");
            assert_eq!(gm.slot_tokens(0), &target[..], "{bk}: {what} changed the target history");
            assert_eq!(gm.slot_pos(0), target_pos, "{bk}: {what} changed the target position");
            assert_eq!(gm.slot_tokens(1), &other[..], "{bk}: {what} changed another slot");
            assert_eq!(gm.slot_pos(1), other_pos, "{bk}: {what} changed another slot's position");
            assert_eq!(gm.kv_caps(), &caps[..], "{bk}: {what} changed the KV capacity");
        }

        // A non-seekable stream that fails mid-copy is staged, so the failure happens before any slot changes.
        let mut failing = FailAfterBytes { data: raw.clone(), sent: 0, fail_at: raw.len() / 2 };
        let err = gm.restore_slot_from(0, &mut failing, false).unwrap_err();
        let msg = format!("{err:#}");
        eprintln!("{bk} failed stream: {msg}");
        assert!(msg.contains("staging the slot stream"), "{bk}: {msg}");
        assert!(msg.contains("injected read failure"), "{bk}: {msg}");
        assert_eq!(gm.slot_tokens(0), &target[..], "{bk}: failed stream changed the target");
        assert_eq!(gm.slot_pos(0), target_pos, "{bk}: failed stream changed the target position");
        assert_eq!(gm.slot_tokens(1), &other[..], "{bk}: failed stream changed another slot");
        assert_eq!(gm.kv_caps(), &caps[..], "{bk}: failed stream changed the KV capacity");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// `force=1` does not evict a non-empty victim for a file the preflight rejects: the target and the victim keep
/// their conversations and capacities. (GPU integration test; not part of the CPU-only pass.)
#[test]
fn slot_restore_force_does_not_evict_for_a_rejected_file() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400)).unwrap();
    assert!(ids.len() >= 2500, "{} tokens, need 2500", ids.len());
    let base = std::env::temp_dir().join(format!("strata-slot-force-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(bk);
        std::fs::create_dir_all(&dir).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 3072, 64, 512 << 20, 4, true).unwrap();
        gm.adapt_every = 0;

        // Build a snapshot that needs almost the whole budget, then reset the producer slot. The other slots
        // end at one KV row each, so filling the victim later does not have to reclaim the target.
        gm.use_slot(0);
        gm.prefill(&ids[..2500]).unwrap();
        let good = dir.join("good.slot");
        gm.save_slot_file(0, &good).unwrap();
        let raw = std::fs::read(&good).unwrap();
        gm.reset().unwrap();

        // Target and victim hold conversations; restoring the 2500-token file would need to reclaim the victim.
        gm.use_slot(0);
        gm.prefill(&tok.encode("The capital of France is").unwrap()).unwrap();
        gm.use_slot(1);
        gm.prefill(&tok.encode("Rust is a systems language").unwrap()).unwrap();
        let target = gm.slot_tokens(0).to_vec();
        let target_pos = gm.slot_pos(0);
        let victim = gm.slot_tokens(1).to_vec();
        let victim_pos = gm.slot_pos(1);
        let caps = gm.kv_caps().to_vec();
        assert!(2500 > caps[0], "{bk}: fixture does not force growth (target cap {})", caps[0]);
        assert!(!gm.kv_plan(0, 3069).unwrap().victims.is_empty(), "{bk}: fixture has no eviction victim");

        let truncated = dir.join("truncated.slot");
        // Remove the last payload byte and the footer, so the frame lengths are valid and only the payload/EOF
        // check can reject it (the preflight does not bound the file by the live slot capacity).
        std::fs::write(&truncated, &raw[..raw.len() - 17]).unwrap();
        let err = gm.restore_slot_file(0, &truncated, true).unwrap_err();
        let msg = format!("{err:#}");
        eprintln!("{bk} force + truncated: {msg}");
        assert!(msg.contains("reading footer magic"), "{bk}: {msg}");
        assert!(msg.contains("failed to fill whole buffer"), "{bk}: {msg}");
        assert!(!msg.contains("KV rows do not fit"), "{bk}: rejected at the capacity check: {msg}");
        assert_eq!(gm.slot_tokens(0), &target[..], "{bk}: force+truncated changed the target");
        assert_eq!(gm.slot_pos(0), target_pos, "{bk}: force+truncated changed the target position");
        assert_eq!(gm.slot_tokens(1), &victim[..], "{bk}: force+truncated evicted the victim");
        assert_eq!(gm.slot_pos(1), victim_pos, "{bk}: force+truncated changed the victim position");
        assert_eq!(gm.kv_caps(), &caps[..], "{bk}: force+truncated changed the capacities");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A valid file that needs KV growth is accepted: the preflight only enforces `n_tokens <= ctx`; the unified target
/// grows afterwards, and `force=1` evicts a non-empty victim only for an accepted file. This is the regression for
/// the live per-slot capacity being applied during the preflight. (GPU integration test; not part of the CPU-only
/// pass.)
#[test]
fn slot_restore_grows_a_valid_unified_file() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(500)).unwrap();
    assert!(ids.len() >= 3000, "{} tokens, need 3000", ids.len());
    let base = std::env::temp_dir().join(format!("strata-slot-grow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(bk);
        std::fs::create_dir_all(&dir).unwrap();
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 4096, 64, 512 << 20, 2, true).unwrap();
        gm.adapt_every = 0;

        // Save a valid 3000-token conversation; prefill grows slot 0 past its base share (2048).
        gm.use_slot(0);
        gm.prefill(&ids[..3000]).unwrap();
        let path = dir.join("grow.slot");
        let written = gm.save_slot_file(0, &path).unwrap();
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(written as usize, raw.len(), "{bk}: saved size");

        // Erase the target: its capacity shrinks back to the base share.
        gm.erase_slot(0).unwrap();
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: target emptied");
        let target_cap = gm.kv_caps()[0];
        assert!(3000 > target_cap, "{bk}: erase did not shrink the target (cap {target_cap})");

        // A non-empty victim fills the remaining budget, so a plain restore must refuse and force must evict.
        gm.use_slot(1);
        gm.prefill(&ids[..1500]).unwrap();
        let victim_cap = gm.kv_caps()[1];
        assert!(victim_cap >= 1500, "{bk}: victim cap {victim_cap} does not fit its history");
        let err = gm.restore_slot_file(0, &path, false).unwrap_err();
        let msg = format!("{err:#}");
        eprintln!("{bk} growth restore without force: {msg}");
        assert!(msg.contains("evict"), "{bk}: {msg}");
        assert!(gm.slot_tokens(0).is_empty(), "{bk}: refused restore changed the target");
        assert_eq!(gm.slot_tokens(1), &ids[..1500], "{bk}: refused restore changed the victim");

        // The same valid file is accepted with force; growth restores all 3000 tokens and evicts the victim.
        let n = gm.restore_slot_file(0, &path, true).unwrap();
        assert_eq!(n as usize, raw.len(), "{bk}: restored byte count");
        assert_eq!(gm.slot_tokens(0), &ids[..3000], "{bk}: restored history");
        assert_eq!(gm.slot_pos(0), 3000, "{bk}: restored position");
        assert!(gm.kv_caps()[0] >= 3000, "{bk}: target did not grow");
        assert!(gm.slot_tokens(1).is_empty(), "{bk}: force did not evict the victim");
        // The restored KV rows are usable for a continuation.
        gm.use_slot(0);
        let next = gm.step(42).unwrap();
        assert!(!next.is_empty(), "{bk}: continuation after the grown restore");
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// `save_slot_file_as` writes the explicit conversation owner into the header and the saved state, and leaves the
/// caller's request owner alone on both success and failure. (GPU integration test; not part of the CPU-only pass.)
#[test]
fn slot_save_as_records_explicit_owner() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        gm.owner = 7;
        gm.prefill(&ids).unwrap();
        let path = std::env::temp_dir().join(format!("strata-slot-as-{}-{bk}.bin", std::process::id()));
        gm.save_slot_file_as(0, &path, 0x1234).unwrap();
        assert_eq!(gm.owner, 7, "{bk}: caller owner after success");
        assert_eq!(gm.slot_owner(0), 0x1234, "{bk}: saved owner");
        let mut f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let (h, tokens) = rusting_strata::slot_file::read_header(&mut f).unwrap();
        assert_eq!(h.owner, 0x1234, "{bk}: header owner");
        assert_eq!(h.fingerprint, gm.slot_fingerprint(), "{bk}: header fingerprint");
        assert_eq!(h.n_tokens as usize, ids.len(), "{bk}: header n_tokens");
        assert_eq!(tokens, ids, "{bk}: header tokens");
        // A failed save (empty history) must restore the caller's owner too.
        gm.reset().unwrap();
        assert!(gm.save_slot_file_as(0, &path, 0x5678).is_err(), "{bk}: empty slot saved");
        assert_eq!(gm.owner, 7, "{bk}: caller owner after failure");
        let _ = std::fs::remove_file(&path);
    }
}

/// The streaming/async I/O is byte- and logit-identical to the synchronous file path: `save_slot_to` reproduces the
/// file bytes, `restore_slot_from` a `Cursor` behaves like the file restore, the background writer produces the same
/// file, and the background reader restores the same next-token logits. (GPU integration test; not run by the
/// CPU-only pass.)
#[test]
fn slot_async_io_matches_sync() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 1024, 64, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids).unwrap();
        gm.step(42).unwrap();
        let mut want = ids.clone();
        want.push(42);
        let base = std::env::temp_dir().join(format!("strata-slot-async-{}-{bk}", std::process::id()));
        let file = base.with_extension("bin");
        let afile = base.with_extension("async.bin");

        let n_file = gm.save_slot_file(0, &file).unwrap();
        let sync_bytes = std::fs::read(&file).unwrap();
        assert_eq!(sync_bytes.len() as u64, n_file, "{bk}: sync file size");

        let mut stream = Vec::new();
        let n_stream = gm.save_slot_to(0, &mut stream).unwrap();
        assert_eq!(n_stream, n_file, "{bk}: streamed size");
        assert_eq!(stream, sync_bytes, "{bk}: streamed bytes differ from the file");

        let pending = gm.save_slot_file_async(0, &afile).unwrap();
        // Decode/compute on the model thread while the writer still owns the disk work.
        let first = gm.step(43).unwrap();
        let n_async = pending.join().unwrap();
        assert_eq!(n_async, n_file, "{bk}: async size");
        assert_eq!(std::fs::read(&afile).unwrap(), sync_bytes, "{bk}: async file bytes differ");

        gm.reset().unwrap();
        let mut cur = std::io::Cursor::new(stream);
        let n_cur = gm.restore_slot_from(0, &mut cur, false).unwrap();
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: cursor restore history");
        let from_cur = gm.step(43).unwrap();

        gm.reset().unwrap();
        let n_async_restore = gm.restore_slot_file_async(0, &afile, false).unwrap();
        assert_eq!(gm.slot_tokens(0), &want[..], "{bk}: async restore history");
        let from_async = gm.step(43).unwrap();
        assert_eq!(n_cur, n_async_restore, "{bk}: restore byte counts");

        for (what, other) in [("cursor", &from_cur), ("async", &from_async)] {
            let diff = first.iter().zip(other).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk}: {what} restore max |dlogit| {diff:.3e}");
            assert_eq!(ops::argmax(&first), ops::argmax(other), "{bk}: {what} restore argmax");
            assert!(diff <= 1e-4, "{bk}: {what} restore logits differ by {diff}");
        }

        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_file(&afile);
    }
}

/// `save_slot_file_async_as` puts the explicit conversation owner in the header and the saved state, and restores
/// the caller's request owner on both the hand-off and a failure. The async restore installs the header owner while
/// leaving the caller's owner alone. (GPU integration test; not part of the CPU-only pass.)
#[test]
fn slot_async_save_as_records_explicit_owner() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        gm.owner = 7;
        gm.prefill(&ids).unwrap();
        let path = std::env::temp_dir().join(format!("strata-slot-async-as-{}-{bk}.bin", std::process::id()));
        let pending = gm.save_slot_file_async_as(0, &path, 0x1234).unwrap();
        assert_eq!(gm.owner, 7, "{bk}: caller owner after hand-off");
        assert_eq!(gm.slot_owner(0), 0x1234, "{bk}: saved owner after hand-off");
        pending.join().unwrap();
        assert_eq!(gm.owner, 7, "{bk}: caller owner after join");
        let mut f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let (h, tokens) = rusting_strata::slot_file::read_header(&mut f).unwrap();
        assert_eq!(h.owner, 0x1234, "{bk}: async header owner");
        assert_eq!(h.fingerprint, gm.slot_fingerprint(), "{bk}: async header fingerprint");
        assert_eq!(tokens, ids, "{bk}: async header tokens");

        // Async restore: the saved owner comes from the header, the request owner is the caller's.
        gm.owner = 9;
        gm.reset().unwrap();
        gm.restore_slot_file_async(0, &path, false).unwrap();
        assert_eq!(gm.owner, 9, "{bk}: caller owner after async restore");
        assert_eq!(gm.slot_owner(0), 0x1234, "{bk}: restored saved owner");
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: restored history");

        // A failed save (empty history) restores the caller's owner and leaves the committed file alone.
        gm.reset().unwrap();
        assert!(gm.save_slot_file_async_as(0, &path, 0x5678).is_err(), "{bk}: empty slot saved");
        assert_eq!(gm.owner, 9, "{bk}: caller owner after failed async save");
        let mut f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let (h, _) = rusting_strata::slot_file::read_header(&mut f).unwrap();
        assert_eq!(h.owner, 0x1234, "{bk}: failed save replaced the previous file");
        let _ = std::fs::remove_file(&path);
    }
}

/// Segmented dedup I/O: a >2048-token prefix saved as `save_kv_segment` payloads plus `save_recurrent_to` restores
/// into a second model and continues with the same logits as the uninterrupted run and a full `restore_slot_file`.
/// (GPU integration test; not part of the CPU-only pass.)
#[test]
fn slot_segmented_round_trip() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 2048, "{} tokens, need more than 2048", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0001u64;
    let open = |bk: &str| -> Option<Box<dyn rusting_strata::backend::Backend>> {
        Some(match bk {
            "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?),
            _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?),
        })
    };
    let base = std::env::temp_dir().join(format!("strata-slot-segments-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 4096, 256, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: prefill history");

        let mut segments = Vec::new();
        for (index, start) in (0..ids.len()).step_by(1024).enumerate() {
            let end = (start + 1024).min(ids.len());
            let path = base.join(format!("{bk}-{index}.kv"));
            {
                use std::io::Write;
                let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
                let n = gm.save_kv_segment(0, start, end, &mut f).unwrap();
                assert!(n > 0, "{bk}: KV segment {index} wrote no bytes");
                f.flush().unwrap();
            }
            segments.push((start, end, path));
        }
        let recurrent = base.join(format!("{bk}-recurrent.bin"));
        {
            use std::io::Write;
            let mut f = std::io::BufWriter::new(std::fs::File::create(&recurrent).unwrap());
            let n = gm.save_recurrent_to(0, &mut f).unwrap();
            assert!(n > 0, "{bk}: recurrent segment wrote no bytes");
            f.flush().unwrap();
        }
        let full = base.join(format!("{bk}-full.bin"));
        gm.save_slot_file_as(0, &full, owner).unwrap();
        let want = gm.step(42).unwrap();
        drop(gm);

        let Some(gpu) = open(bk) else {
            eprintln!("{bk}: could not reopen the backend for restore; skipped");
            continue;
        };
        let mut gm = GpuModel::load(&m, gpu, 4096, 256, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;

        // Reference: the full synchronous restore of the same state.
        gm.restore_slot_file(0, &full, false).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: full restore history");
        assert_eq!(gm.slot_owner(0), owner, "{bk}: full restore owner");
        let full_next = gm.step(42).unwrap();
        gm.reset().unwrap();

        // Segmented restore: all KV segments, then the recurrent snapshot, then the commit.
        for (start, end, path) in &segments {
            let mut f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
            gm.restore_kv_segment(0, *start, *end, &mut f).unwrap();
        }
        {
            let mut f = std::io::BufReader::new(std::fs::File::open(&recurrent).unwrap());
            gm.restore_recurrent_from(0, &mut f).unwrap();
        }
        gm.finish_segmented_restore(0, &ids, owner, None, 0).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: segmented history");
        assert_eq!(gm.slot_owner(0), owner, "{bk}: segmented owner");
        assert_eq!(gm.slot_pos(0), ids.len(), "{bk}: segmented position");
        let segmented_next = gm.step(42).unwrap();

        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        for (what, a, b) in [
            ("full vs uninterrupted", &want, &full_next),
            ("segmented vs uninterrupted", &want, &segmented_next),
            ("segmented vs full", &full_next, &segmented_next),
        ] {
            let d = diff(a, b);
            eprintln!(
                "{bk} {what}: argmax {} vs {}, max |dlogit| {d:.3e}",
                ops::argmax(a),
                ops::argmax(b)
            );
            assert_eq!(ops::argmax(a), ops::argmax(b), "{bk}: {what}");
            assert!(d <= 1e-4, "{bk}: {what} differs by {d}");
        }

        for (_, _, path) in &segments { let _ = std::fs::remove_file(path); }
        let _ = std::fs::remove_file(&recurrent);
        let _ = std::fs::remove_file(&full);
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A KV segment whose header disagrees with the request or the model (range, row size or buffer count) is rejected
/// before any row is installed: the slot's K/V bytes are unchanged afterwards. (GPU integration test; not part of
/// the CPU-only pass.)
#[test]
fn slot_segment_rejects_bad_header_before_install() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok
        .encode("The quick brown fox jumps over the lazy dog. The capital of France is")
        .unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 0, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.prefill(&ids).unwrap();
        let end = ids.len();

        let mut baseline = Vec::new();
        let n = gm.save_kv_segment(0, 0, end, &mut baseline).unwrap();
        assert_eq!(n as usize, baseline.len(), "{bk}: segment byte count");
        assert_eq!(&baseline[..8], b"STRKVSEG", "{bk}: segment magic");

        // Offsets in the `STRKVSEG` header: magic 0, version 8, start 12, end 20, n_parts 28, n_buffers 32,
        // first row size 36.
        let n_parts = u32::from_le_bytes(baseline[28..32].try_into().unwrap());
        let n_buffers = u32::from_le_bytes(baseline[32..36].try_into().unwrap());
        assert!(n_parts >= 1 && n_buffers >= 1, "{bk}: model has no KV buffers");

        let mut bad_start = baseline.clone();
        bad_start[12..20].copy_from_slice(&1u64.to_le_bytes());
        let mut bad_end = baseline.clone();
        bad_end[20..28].copy_from_slice(&(end as u64 + 1).to_le_bytes());
        let mut bad_row = baseline.clone();
        let row = u64::from_le_bytes(bad_row[36..44].try_into().unwrap());
        bad_row[36..44].copy_from_slice(&(row + 1).to_le_bytes());
        let mut bad_count = baseline.clone();
        bad_count[32..36].copy_from_slice(&(n_buffers + 1).to_le_bytes());

        for (what, bad) in [
            ("start", bad_start),
            ("end", bad_end),
            ("row size", bad_row),
            ("buffer count", bad_count),
        ] {
            let err = gm
                .restore_kv_segment(0, 0, end, &mut std::io::Cursor::new(&bad))
                .unwrap_err();
            eprintln!("{bk} bad {what}: {err:#}");
            assert!(!err.to_string().is_empty(), "{bk}: bad {what} was accepted");
            let mut after = Vec::new();
            gm.save_kv_segment(0, 0, end, &mut after).unwrap();
            assert_eq!(after, baseline, "{bk}: bad {what} changed the slot");
        }
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: history after rejected segments");
    }
}

/// A conversation archived as a v2 segmented entry restores into another slot with the same tokens, owner and
/// position, and the next-token logits of the uninterrupted run and of a v1 full save/restore. (GPU integration
/// test; not part of the CPU-only pass.)
#[test]
fn slot_archive_segmented_round_trip() {
    use rusting_strata::slot_archive::{Archive, ArchiveConfig};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 2048, "{} tokens, need more than 2048", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0002u64;
    let base = std::env::temp_dir().join(format!("strata-archive-v2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("roundtrip-{bk}"));
        let mut archive = Archive::open(ArchiveConfig {
            dir,
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: prefill history");

        // Both snapshots are taken at the same 3072-token history, before the comparison step.
        let full = base.join(format!("{bk}-full.bin"));
        gm.save_slot_file_as(0, &full, owner).unwrap();
        let entry = archive.save_segmented(&mut gm, 0, owner, "test").unwrap();
        assert_eq!(entry.format, 2, "{bk}: entry format");
        assert_eq!(entry.n_tokens, ids.len(), "{bk}: entry tokens");
        assert_eq!(entry.owner, owner, "{bk}: entry owner");
        assert_eq!(entry.segments.len(), ids.len().div_ceil(1024), "{bk}: segment count");
        assert_eq!(entry.segments.iter().map(|s| s.end - s.start).sum::<usize>(), ids.len());
        assert_eq!(entry.state_file.as_ref().map(|p| p.exists()), Some(true));
        let want = gm.step(43).unwrap();

        // Reference: the v1 full file restores into the second slot.
        gm.restore_slot_file(1, &full, false).unwrap();
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: full restore history");
        gm.use_slot(1);
        let full_next = gm.step(43).unwrap();
        gm.erase_slot(1).unwrap();

        // The v2 entry restores into the same second slot.
        let n = archive.restore_segmented(&mut gm, 1, &entry).unwrap();
        assert_eq!(n, ids.len(), "{bk}: restored token count");
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: segmented restore history");
        assert_eq!(gm.slot_owner(1), owner, "{bk}: segmented restore owner");
        assert_eq!(gm.slot_pos(1), ids.len(), "{bk}: segmented restore position");
        let segmented_next = gm.step(43).unwrap();
        for (what, a, b) in [
            ("full vs uninterrupted", &want, &full_next),
            ("segmented vs uninterrupted", &want, &segmented_next),
            ("segmented vs full", &full_next, &segmented_next),
        ] {
            let d = diff(a, b);
            eprintln!("{bk} {what}: argmax {} vs {}, max |dlogit| {d:.3e}", ops::argmax(a), ops::argmax(b));
            assert_eq!(ops::argmax(a), ops::argmax(b), "{bk}: {what}");
            assert!(d <= 1e-4, "{bk}: {what} differs by {d}");
        }
        let _ = std::fs::remove_file(&full);
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A v2 checkpoint saved with a conversation scope is isolated on lookup and restores into another slot with
/// the same next-step logits. Mirrors `slot_archive_segmented_round_trip` with a scope. (GPU integration test.)
#[test]
fn slot_archive_scoped_segmented_round_trip() {
    use rusting_strata::slot_archive::{Archive, ArchiveConfig};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 2048, "{} tokens, need more than 2048", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0004u64;
    let scope = "agent-a";
    let base = std::env::temp_dir().join(format!("strata-archive-v2-scoped-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("scoped-{bk}"));
        let mut archive = Archive::open(ArchiveConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        assert_eq!(gm.slot_tokens(0), &ids[..], "{bk}: prefill history");

        let entry = archive.save_segmented_conv(&mut gm, 0, owner, Some(scope), "test").unwrap();
        assert_eq!(entry.format, 2, "{bk}: entry format");
        assert_eq!(entry.conversation.as_deref(), Some(scope), "{bk}: entry scope");
        assert_eq!(entry.n_tokens, ids.len(), "{bk}: entry tokens");
        let want = gm.step(43).unwrap();

        // A scoped lookup finds the entry; a different scope and an unscoped lookup do not.
        assert_eq!(
            archive.lookup_leased_conv(owner, Some(scope), &ids, ids.len(), gm.slot_fingerprint(), gm.ctx())
                .unwrap().unwrap().0.id,
            entry.id,
            "{bk}: same-scope lookup"
        );
        assert!(archive
            .lookup_leased_conv(owner, Some("agent-b"), &ids, ids.len(), gm.slot_fingerprint(), gm.ctx())
            .unwrap()
            .is_none(), "{bk}: foreign-scope lookup");
        assert!(archive
            .lookup_leased_conv(owner, None, &ids, ids.len(), gm.slot_fingerprint(), gm.ctx())
            .unwrap()
            .is_none(), "{bk}: unscoped lookup");

        let n = archive.restore_segmented(&mut gm, 1, &entry).unwrap();
        assert_eq!(n, ids.len(), "{bk}: restored token count");
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: restored history");
        gm.use_slot(1);
        let got = gm.step(43).unwrap();
        let d = diff(&want, &got);
        eprintln!("{bk} scoped segmented: argmax {} vs {}, max |dlogit| {d:.3e}", ops::argmax(&want), ops::argmax(&got));
        assert_eq!(ops::argmax(&want), ops::argmax(&got), "{bk}: scoped next token");
        assert!(d <= 1e-4, "{bk}: scoped logits differ by {d}");

        // The scope survives a manifest rebuild from the state file.
        drop(archive);
        std::fs::remove_file(dir.join(rusting_strata::slot_archive::MANIFEST)).unwrap();
        let archive = Archive::open(ArchiveConfig {
            dir,
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let rebuilt = archive.list(None, 0);
        assert_eq!(rebuilt.len(), 1, "{bk}: rebuild kept the scoped entry");
        assert_eq!(rebuilt[0].id, entry.id, "{bk}: rebuilt id");
        assert_eq!(rebuilt[0].conversation.as_deref(), Some(scope), "{bk}: rebuilt scope");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// Two v2 entries sharing a 1k/2k prefix reuse the same segment ids and refcounts; deleting one entry leaves every
/// segment the other still needs, and deleting the last entry removes them. (GPU integration test; not run by the
/// CPU-only pass.)
#[test]
fn slot_archive_segments_are_shared_and_unref_only_on_the_last_entry() {
    use rusting_strata::slot_archive::{Archive, ArchiveConfig};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 3072, "{} tokens, need more than 3072", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0003u64;
    let base = std::env::temp_dir().join(format!("strata-archive-share-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("share-{bk}"));
        let mut archive = Archive::open(ArchiveConfig {
            dir,
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let mut gm = GpuModel::load(&m, gpu, 4096, 256, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;

        gm.prefill(&ids[..1024]).unwrap();
        let first = archive.save_segmented(&mut gm, 0, owner, "first").unwrap();
        assert_eq!(first.segments.len(), 1, "{bk}: 1k entry segments");

        gm.reset().unwrap();
        gm.prefill(&ids[..2048]).unwrap();
        let second = archive.save_segmented(&mut gm, 0, owner, "second").unwrap();
        assert_eq!(second.segments.len(), 2, "{bk}: 2k entry segments");
        assert_eq!(first.segments[0].id, second.segments[0].id, "{bk}: shared prefix segment id");
        let shared = second.segments[0].id.clone();
        assert_eq!(
            archive.segments().segment(&shared).unwrap().refs,
            2,
            "{bk}: the shared segment is referenced twice"
        );
        let shared_file = archive.segments().segment(&shared).unwrap().file.clone();
        assert!(shared_file.exists());

        archive.delete(&first.id).unwrap();
        assert!(shared_file.exists(), "{bk}: deleting the first entry removed a shared segment");
        assert_eq!(archive.segments().segment(&shared).unwrap().refs, 1, "{bk}: refcount after delete");
        assert_eq!(archive.stats().entries, 1);

        // The surviving entry is still openable and its segment still readable.
        drop(archive);
        let mut archive = Archive::open(ArchiveConfig {
            dir: base.join(format!("share-{bk}")),
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        assert_eq!(archive.stats().entries, 1);
        assert!(archive.segments().contains(&shared));
        assert_eq!(archive.delete(&second.id).unwrap(), second.bytes);
        assert!(archive.segments().list().is_empty(), "{bk}: last delete must release every segment");
        assert!(!shared_file.exists());
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A corrupt state file or KV segment makes the segmented restore fail before it is usable, and the target slot is
/// cleared so the server prefills instead of continuing from a half-installed state. (GPU integration test; not run
/// by the CPU-only pass.)
#[test]
fn slot_archive_corrupt_v2_data_is_rejected_and_clears_the_slot() {
    use rusting_strata::slot_archive::{Archive, ArchiveConfig};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok
        .encode("The quick brown fox jumps over the lazy dog. The capital of France is")
        .unwrap();
    let owner = 0x5151_0000_0000_0004u64;
    let base = std::env::temp_dir().join(format!("strata-archive-corrupt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("corrupt-{bk}"));
        let mut archive = Archive::open(ArchiveConfig {
            dir,
            budget_bytes: 64 << 30,
            min_tokens: 1,
            min_delta: 0,
            versions: 1,
        })
        .unwrap();
        let mut gm = GpuModel::load_slots(&m, gpu, 512, 0, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;
        gm.prefill(&ids).unwrap();
        let state_entry = archive.save_segmented(&mut gm, 0, owner, "state").unwrap();

        // A different token history, so the second entry has its own segment chain.
        let other: Vec<u32> = ids.iter().map(|t| t.wrapping_add(17)).collect();
        gm.reset().unwrap();
        gm.prefill(&other).unwrap();
        let segment_entry = archive.save_segmented(&mut gm, 0, owner, "segment").unwrap();

        // A target slot with a live history proves that a failed restore clears it.
        gm.use_slot(1);
        gm.prefill(&ids[..8]).unwrap();

        let state_file = state_entry.state_file.clone().unwrap();
        let mut raw = std::fs::read(&state_file).unwrap();
        raw[0] ^= 0xff;
        std::fs::write(&state_file, &raw).unwrap();
        let err = archive.restore_segmented(&mut gm, 1, &state_entry).unwrap_err();
        eprintln!("{bk}: corrupt state rejected: {err:#}");
        assert!(gm.slot_tokens(1).is_empty(), "{bk}: a failed state restore must clear the slot");
        assert_eq!(gm.slot_pos(1), 0, "{bk}: cleared position");

        // Prefill the target again, then corrupt the first KV segment of the other entry.
        gm.use_slot(1);
        gm.prefill(&other[..8]).unwrap();
        let segment_file = archive.segments().segment(&segment_entry.segments[0].id).unwrap().file.clone();
        let mut raw = std::fs::read(&segment_file).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(&segment_file, &raw).unwrap();
        let err = archive.restore_segmented(&mut gm, 1, &segment_entry).unwrap_err();
        eprintln!("{bk}: corrupt segment rejected: {err:#}");
        assert!(gm.slot_tokens(1).is_empty(), "{bk}: a failed segment restore must clear the slot");
        assert_eq!(gm.slot_pos(1), 0, "{bk}: cleared position after a bad segment");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The resumable whole-slot save/restore produces exactly the synchronous bytes and logits while running a step on
/// another slot after every bounded chunk. (GPU integration test; not run by the CPU-only pass.)
#[test]
fn slot_resumable_io_matches_sync() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The capital of France is").unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots(&m, gpu, 1024, 64, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        gm.step(42).unwrap();
        gm.use_slot(1);
        gm.prefill(&ids[..8]).unwrap();
        gm.use_slot(0);

        let saved_tokens = gm.slot_tokens(0).to_vec();
        let mut sync = Vec::new();
        let n_sync = gm.save_slot_to(0, &mut sync).unwrap();

        let mut save_turns = 0usize;
        let mut got = Vec::new();
        let n_got = {
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                save_turns += 1;
                g.use_slot(1);
                g.step(7)?;
                Ok(())
            };
            gm.save_slot_to_with(0, &mut got, &mut between).unwrap()
        };
        assert_eq!(n_got, n_sync, "{bk}: resumable save size");
        assert_eq!(got, sync, "{bk}: resumable save bytes");
        assert!(save_turns > 0, "{bk}: resumable save never yielded");

        // The reference logits are the continuation of the saved state; resuming must reproduce them.
        let want = gm.step(99).unwrap();
        gm.use_slot(0);
        gm.reset().unwrap();

        let mut restore_turns = 0usize;
        let n_restored = {
            let mut cur = std::io::Cursor::new(got);
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                restore_turns += 1;
                g.use_slot(1);
                g.step(8)?;
                Ok(())
            };
            gm.restore_slot_from_with(0, &mut cur, false, &mut between).unwrap()
        };
        assert_eq!(n_restored, n_sync, "{bk}: resumable restore size");
        assert!(restore_turns > 0, "{bk}: resumable restore never yielded");
        assert_eq!(gm.slot_tokens(0), &saved_tokens[..], "{bk}: resumable restore history");
        let got_next = gm.step(99).unwrap();
        let d = diff(&want, &got_next);
        eprintln!("{bk}: resumable restore max |dlogit| {d:.3e}");
        assert_eq!(ops::argmax(&want), ops::argmax(&got_next), "{bk}: resumable restore argmax");
        assert!(d <= 1e-4, "{bk}: resumable restore logits differ by {d}");
    }
}

/// The resumable segmented/recurrent variants yield after bounded copies and restore the same next-token logits as
/// the uninterrupted run. (GPU integration test; not run by the CPU-only pass.)
#[test]
fn slot_resumable_segmented_io_round_trip() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The capital of France is").unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load_slots(&m, gpu, 2048, 64, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        gm.use_slot(1);
        gm.prefill(&ids[..8]).unwrap();
        gm.use_slot(0);
        let n = ids.len();

        // Synchronous reference payloads, then the resumable ones, which step slot 1 between copies.
        let mut sync_kv = Vec::new();
        gm.save_kv_segment(0, 0, n, &mut sync_kv).unwrap();
        let mut save_turns = 0usize;
        let mut got_kv = Vec::new();
        {
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                save_turns += 1;
                g.use_slot(1);
                g.step(7)?;
                Ok(())
            };
            gm.save_kv_segment_with(0, 0, n, &mut got_kv, &mut between).unwrap();
        }
        assert_eq!(got_kv, sync_kv, "{bk}: resumable KV segment bytes");
        assert!(save_turns > 0, "{bk}: resumable KV save never yielded");

        let mut sync_recurrent = Vec::new();
        gm.save_recurrent_to(0, &mut sync_recurrent).unwrap();
        let mut recurrent_turns = 0usize;
        let mut got_recurrent = Vec::new();
        {
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                recurrent_turns += 1;
                g.use_slot(1);
                g.step(7)?;
                Ok(())
            };
            gm.save_recurrent_to_with(0, &mut got_recurrent, &mut between).unwrap();
        }
        assert_eq!(got_recurrent, sync_recurrent, "{bk}: resumable recurrent bytes");
        assert!(recurrent_turns > 0, "{bk}: resumable recurrent save never yielded");

        let want = gm.step(99).unwrap();

        // Restore into slot 1, stepping slot 0 (the source) between copies.
        gm.use_slot(1);
        gm.reset().unwrap();
        let mut kv_restore_turns = 0usize;
        {
            let mut cur = std::io::Cursor::new(got_kv);
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                kv_restore_turns += 1;
                g.use_slot(0);
                g.step(8)?;
                Ok(())
            };
            gm.restore_kv_segment_with(1, 0, n, &mut cur, &mut between).unwrap();
        }
        assert!(kv_restore_turns > 0, "{bk}: resumable KV restore never yielded");

        let mut recurrent_restore_turns = 0usize;
        {
            let mut cur = std::io::Cursor::new(got_recurrent);
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                recurrent_restore_turns += 1;
                g.use_slot(0);
                g.step(8)?;
                Ok(())
            };
            gm.restore_recurrent_from_with(1, &mut cur, &mut between).unwrap();
        }
        assert!(recurrent_restore_turns > 0, "{bk}: resumable recurrent restore never yielded");
        gm.finish_segmented_restore(1, &ids, 0, None, 0).unwrap();
        gm.use_slot(1);
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: resumable segmented history");
        let got_next = gm.step(99).unwrap();
        let d = diff(&want, &got_next);
        eprintln!("{bk}: resumable segmented restore max |dlogit| {d:.3e}");
        assert_eq!(ops::argmax(&want), ops::argmax(&got_next), "{bk}: resumable segmented argmax");
        assert!(d <= 1e-4, "{bk}: resumable segmented logits differ by {d}");
    }
}

/// Reading a v2 entry on a background thread and installing it through `restore_segmented_from` produces the same
/// tokens, owner, position and next-token logits as the synchronous `restore_segmented`, while the install callback
/// runs on the model thread and can switch the current slot between copies. (GPU integration test; not run by the
/// CPU-only pass.)
#[test]
fn slot_archive_async_segmented_restore_matches_sync() {
    use rusting_strata::slot_archive::{
        start_async_segmented_restore, Archive, ArchiveConfig,
    };
    use std::sync::{Arc, Mutex};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 2048, "{} tokens, need more than 2048", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0004u64;
    let base = std::env::temp_dir().join(format!("strata-archive-async-restore-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("async-{bk}"));
        let archive = Arc::new(Mutex::new(
            Archive::open(ArchiveConfig {
                dir,
                budget_bytes: 64 << 30,
                min_tokens: 1,
                min_delta: 0,
                versions: 1,
            })
            .unwrap(),
        ));
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        let entry = archive
            .lock()
            .unwrap()
            .save_segmented(&mut gm, 0, owner, "test")
            .unwrap();
        assert_eq!(entry.format, 2, "{bk}: entry format");
        let want = gm.step(43).unwrap();

        // Reference: the synchronous v2 restore into slot 1.
        let n_sync = archive.lock().unwrap().restore_segmented(&mut gm, 1, &entry).unwrap();
        assert_eq!(n_sync, ids.len(), "{bk}: synchronous restore length");
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: synchronous history");
        assert_eq!(gm.slot_owner(1), owner, "{bk}: synchronous owner");
        assert_eq!(gm.slot_pos(1), ids.len(), "{bk}: synchronous position");
        gm.use_slot(1);
        let sync_next = gm.step(43).unwrap();
        gm.erase_slot(1).unwrap();

        // Async: the reader thread owns the files, the model thread installs and yields through the callback.
        let (plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry.clone(), None).unwrap();
        gm.use_slot(0);
        let mut install_turns = 0usize;
        let mut callback_slots = Vec::new();
        {
            let mut between = |g: &mut GpuModel| -> anyhow::Result<()> {
                install_turns += 1;
                callback_slots.push(g.current_slot());
                g.use_slot(0);
                Ok(())
            };
            gm.restore_segmented_from(
                1, &plan.tokens, plan.owner, plan.conversation.as_deref(), plan.rope_offset,
                &mut source, &mut between,
            )
            .unwrap();
        }
        handle.join().unwrap();
        assert!(install_turns > 0, "{bk}: async segmented restore never yielded");
        assert!(
            callback_slots.iter().all(|&slot| slot == 1),
            "{bk}: the callback ran with the target selected: {callback_slots:?}"
        );
        assert_eq!(gm.current_slot(), 0, "{bk}: the caller's slot is restored");
        assert_eq!(gm.slot_tokens(1), &ids[..], "{bk}: async history");
        assert_eq!(gm.slot_owner(1), owner, "{bk}: async owner");
        assert_eq!(gm.slot_pos(1), ids.len(), "{bk}: async position");
        gm.use_slot(1);
        let async_next = gm.step(43).unwrap();
        for (what, a, b) in [
            ("async vs uninterrupted", &want, &async_next),
            ("async vs sync", &sync_next, &async_next),
        ] {
            let d = diff(a, b);
            eprintln!("{bk} {what}: argmax {} vs {}, max |dlogit| {d:.3e}", ops::argmax(a), ops::argmax(b));
            assert_eq!(ops::argmax(a), ops::argmax(b), "{bk}: {what}");
            assert!(d <= 1e-4, "{bk}: {what} differs by {d}");
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A corrupt segment read by the background restore aborts the install, clears the target slot (no partial state) and
/// surfaces the error through both the source and `AsyncSegmentedRestore::join`. (GPU integration test; not run by the
/// CPU-only pass.)
#[test]
fn slot_archive_async_segmented_restore_corrupt_segment_resets_slot() {
    use rusting_strata::slot_archive::{
        start_async_segmented_restore, Archive, ArchiveConfig,
    };
    use std::sync::{Arc, Mutex};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut ids = tok
        .encode(&"The quick brown fox jumps over the lazy dog. ".repeat(400))
        .unwrap();
    assert!(ids.len() > 2048, "{} tokens, need more than 2048", ids.len());
    ids.truncate(3072);
    let owner = 0x5151_0000_0000_0005u64;
    let base = std::env::temp_dir().join(format!("strata-archive-async-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let dir = base.join(format!("bad-{bk}"));
        let archive = Arc::new(Mutex::new(
            Archive::open(ArchiveConfig {
                dir,
                budget_bytes: 64 << 30,
                min_tokens: 1,
                min_delta: 0,
                versions: 1,
            })
            .unwrap(),
        ));
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 256, 512 << 20, 2).unwrap();
        gm.adapt_every = 0;
        gm.owner = owner;
        gm.use_slot(0);
        gm.prefill(&ids).unwrap();
        let entry = archive
            .lock()
            .unwrap()
            .save_segmented(&mut gm, 0, owner, "test")
            .unwrap();

        // Give the target a history, then corrupt the first segment's framing so the reader rejects it.
        gm.use_slot(1);
        gm.prefill(&ids[..64]).unwrap();
        assert!(!gm.slot_tokens(1).is_empty());
        let segment_file = archive
            .lock()
            .unwrap()
            .segments()
            .segment(&entry.segments[0].id)
            .unwrap()
            .file
            .clone();
        let mut data = std::fs::read(&segment_file).unwrap();
        data[0] ^= 0xff;
        std::fs::write(&segment_file, &data).unwrap();

        let entry_id = entry.id.clone();
        let lease = archive.lock().unwrap().lease(&entry_id).unwrap();
        let (plan, mut source, handle) =
            start_async_segmented_restore(Arc::clone(&archive), entry, Some(lease)).unwrap();
        gm.use_slot(0);
        let mut between = |_: &mut GpuModel| -> anyhow::Result<()> { Ok(()) };
        let err = gm
            .restore_segmented_from(
                1, &plan.tokens, plan.owner, plan.conversation.as_deref(), plan.rope_offset,
                &mut source, &mut between,
            )
            .unwrap_err();
        eprintln!("{bk}: corrupt async restore rejected: {err:#}");
        assert!(
            gm.slot_tokens(1).is_empty(),
            "{bk}: a failed async restore must clear the target slot"
        );
        assert_eq!(gm.slot_pos(1), 0, "{bk}: cleared position");
        assert_eq!(gm.current_slot(), 0, "{bk}: caller slot after failure");
        assert!(handle.join().is_err(), "{bk}: join must expose the reader error");
        assert_eq!(
            archive.lock().unwrap().leases(&entry_id),
            0,
            "{bk}: joining the failed reader releases the lease"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

fn argmaxes(gm: &mut GpuModel, ids: &[u32]) -> Vec<usize> {
    gm.reset().unwrap();
    ids.iter().map(|&t| ops::argmax(&gm.step(t).unwrap())).collect()
}

/// `vram_reserve` gives expert slots back and takes them again: the shrunk cache answers with its experts on the
/// CPU, and growing back restores every slot (and, where the card held every expert, the tokens of before).
#[test]
fn vram_reserve_shrinks_and_regrows_the_expert_cache() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if !m.cfg.is_moe() { return eprintln!("SKIP: not a MoE model"); }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        let (full, all_in) = gm.cache.as_ref().map(|c| (c.slots(), c.fully_resident())).unwrap();
        let before = argmaxes(&mut gm, &ids);
        let v = gm.vram_reserve(Some(usize::MAX / 2)).unwrap();
        let small = gm.cache.as_ref().unwrap().slots();
        assert!(small < full, "{bk}: {small} of {full} slots after the shrink: {v}");
        let mib = |k: &str| v[k].as_u64().unwrap();
        assert!(mib("vram_free_mib") * 10 >= (mib("expert_cache_full_mib") - mib("expert_cache_mib")) * 9, "{bk}: the freed slots are not free VRAM yet: {v}");
        let misses = gm.misses;
        let shrunk = argmaxes(&mut gm, &ids);
        assert!(gm.misses > misses, "{bk}: the shrunk cache runs experts on the CPU");
        assert_eq!(tok.decode(&[*shrunk.last().unwrap() as u32]).unwrap().trim(), "Paris", "{bk}");
        let v = gm.vram_reserve(None).unwrap();
        // The engine takes more VRAM after the load, out of the margin, so a full card gets a few slots less back.
        let back = gm.cache.as_ref().unwrap().slots();
        assert!(if all_in { back == full } else { back * 20 >= full * 19 }, "{bk}: regrown: {v}");
        if all_in { assert_eq!(argmaxes(&mut gm, &ids), before, "{bk}: every expert back in VRAM"); }
    }
}

/// A LoRA GGUF (F32, llama.cpp names `<target>.lora_a` / `.lora_b`) with `adapter.lora.alpha` = rank, so m = scale.
/// Each target is (name, in_dim, out_dim, n_expert); the factors are small random values.
fn lora_file(targets: &[(String, usize, usize, usize)], rank: usize, sa: f32, sb: f32) -> std::path::PathBuf {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 };
    let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
    let (mut b, mut data, mut off) = (Vec::new(), Vec::new(), 0u64);
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((2 * targets.len() as u64).to_le_bytes());
    b.extend(1u64.to_le_bytes());
    s(&mut b, "adapter.lora.alpha");
    b.extend(6u32.to_le_bytes());
    b.extend((rank as f32).to_le_bytes());
    for (name, in_dim, out_dim, ne) in targets {
        for (suf, dims, sc) in [("lora_a", [*in_dim, rank, *ne], sa), ("lora_b", [rank, *out_dim, *ne], sb)] {
            s(&mut b, &format!("{name}.{suf}"));
            let nd = if *ne > 1 { 3 } else { 2 };
            b.extend((nd as u32).to_le_bytes());
            for d in &dims[..nd] { b.extend((*d as u64).to_le_bytes()); }
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            let n: usize = dims.iter().product();
            for _ in 0..n { data.extend((rnd() * sc).to_le_bytes()); }
            while data.len() % 32 != 0 { data.push(0); }
            off = data.len() as u64;
        }
    }
    while b.len() % 32 != 0 { b.push(0); }
    b.extend(data);
    let p = std::env::temp_dir().join(format!("strata-gpu-lora-{}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    p
}

/// GPU with a LoRA on the last layer's routed `ffn_down_exps` (per expert, run time): decode matches the old path (host
/// deltas), and decode and chunked prefill add the same delta as the CPU, with experts on the GPU and on the CPU
/// worker. The last layer only: on an earlier one the delta moves near-tie routes after it, and a sum in another order
/// is then a different token.
#[test]
fn gpu_lora_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let c = &m.cfg;
    let Some(name) = (0..c.n_layer).rev().map(|i| format!("blk.{i}.ffn_down_exps.weight")).find(|n| m.w.get(n).is_ok()) else {
        eprintln!("SKIP: no routed experts");
        return;
    };
    let lp = lora_file(&[(name, c.n_ff_exp, c.n_embd, c.n_expert)], 4, 0.05, 3.0);
    let ml = Model::load_with_lora(&g, &[(lp.to_str().unwrap().to_string(), 1.0)]);
    std::fs::remove_file(&lp).ok();
    let ml = ml.unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type \
                          safety, and concurrency. It enforces memory safety without a garbage collector.").unwrap();
    // Past `short` (32), so `prefill` takes the chunked path.
    assert!(ids.len() > 32, "{} tokens", ids.len());
    let cpu = |m: &Model| { let mut st = State::new(&m.cfg); let mut l = vec![]; for &t in &ids { l = m.step(&mut st, t); } l };
    let (cb, cl) = (cpu(&m), cpu(&ml));
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
    let sub = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p - q).collect::<Vec<f32>>();
    let effect = diff(&cb, &cl);
    eprintln!("CPU LoRA effect max |dlogit| {effect:.4}");
    assert!(effect > 0.5, "the adapter must change the logits: {effect}");
    for margin in [usize::MAX / 2, 512 << 20] {
        // (backend, prefill logits, last decode logits); `host`: the deltas added on the host as on the old path.
        let run = |mm: &Model, host: bool| -> Vec<(&'static str, Vec<f32>, Vec<f32>)> {
            unsafe { for v in ["STRATA_LORA_HOST", "STRATA_NO_GRAPH"] { if host { std::env::set_var(v, "1") } else { std::env::remove_var(v) } } }
            let r = common::backends().into_iter().map(|(bk, gpu)| {
                let mut gm = GpuModel::load(mm, gpu, 256, 16, margin, 0).unwrap();
                gm.adapt_every = 0;
                // Decode first: the prefill's CPU share follows timing and leaves its experts in the cache.
                let mut dec = vec![];
                for &t in &ids { dec = gm.step(t).unwrap(); }
                gm.reset().unwrap();
                let pre = gm.prefill(&ids).unwrap();
                (bk, pre, dec)
            }).collect();
            unsafe { for v in ["STRATA_LORA_HOST", "STRATA_NO_GRAPH"] { std::env::remove_var(v) } }
            r
        };
        let (base, lora, old) = (run(&m, false), run(&ml, false), run(&ml, true));
        for (((bk, bp, bd), (_, lp, ld)), (_, _, od)) in base.into_iter().zip(lora).zip(old) {
            let eo = diff(&ld, &od);
            eprintln!("{bk}, margin {margin}: decode against the old path {eo:.5}");
            assert!(eo < 0.01 * effect, "{bk}: decode {eo} off the old path, effect {effect}");
            for (what, b, l) in [("prefill", &bp, &lp), ("decode", &bd, &ld)] {
                // The delta on the GPU against the delta on the CPU: a missing or doubled one is off by the whole effect.
                let (eb, el, ed) = (diff(b, &cb), diff(l, &cl), diff(&sub(l, b), &sub(&cl, &cb)));
                eprintln!("{bk}, margin {margin}, {what}: error base {eb:.4} LoRA {el:.4}, delta error {ed:.4}");
                assert!(el <= 1.5 * eb + 0.05 * effect, "{bk} {what}: LoRA error {el} against {eb} without");
                assert!(ed < 0.35 * effect, "{bk} {what}: delta off by {ed}, effect {effect}");
            }
        }
    }
}

// Issue #57: live-tail rewind parity against a clean prefill, with explicit, validated fixtures.

/// Stage slot 0 with a prompt and (optionally) a 4-token verify, then run a forward on slot 1. A rewind that used
/// one global snapshot set instead of the current slot's would see slot 1's verify here.
fn stage_tail_rewind(gm: &mut GpuModel, ids: &[u32], n: usize, verify_tail: bool) {
    gm.use_slot(0);
    gm.reset().unwrap();
    gm.prefill(&ids[..n]).unwrap();
    if verify_tail { gm.verify(&ids[n..n + 4]).unwrap(); }
    gm.use_slot(1);
    gm.reset().unwrap();
    gm.prefill(&ids[..200]).unwrap();
    gm.verify(&ids[200..204]).unwrap();
    gm.use_slot(0);
}

/// Divergence at `diverge`, a `prefill_cached` boundary one token before the end, and a clean full prefill with the
/// same chunk boundaries on the same backend. `expected` is the reused prefix: the first token that differs is
/// `ids[diverge]`, so a correct rewind reuses exactly `diverge` tokens (or zero when the state cannot be rewound).
/// Greedy parity must be exact; a verify batch writes DeltaNet state through different kernels than a prefill chunk,
/// so the documented logit tolerance is 1% of the fresh logit range (~0.5% measured on V100), not a fixed 1e-4.
fn assert_tail_rewind_case(gm: &mut GpuModel, ids: &[u32], other: &[u32], diverge: usize, expected: usize, label: &str) {
    assert_ne!(other[0], ids[diverge], "{label}: divergent token collides at {diverge}");
    let mut second = ids[..diverge].to_vec();
    second.extend_from_slice(other);
    second.extend_from_slice(&ids[diverge + other.len()..diverge + other.len() + 8]);
    let keep = second.len() - 1;
    assert_eq!(gm.slot_live_match(0, &second, keep), expected, "{label}: slot_live_match disagrees with the window");

    let (got, reused) = gm.prefill_cached(&second, 0, keep).unwrap();
    assert_eq!(reused, expected, "{label}: reused {reused} tokens, expected {expected}");
    assert_eq!(gm.slot_tokens(0), &second[..], "{label}: history after the cached continuation");

    gm.reset().unwrap();
    if expected > 0 {
        let _ = gm.prefill(&second[..expected]).unwrap();
        let _ = gm.prefill(&second[expected..keep]).unwrap();
    } else {
        let _ = gm.prefill(&second[..keep]).unwrap();
    }
    let want = gm.prefill(&second[keep..]).unwrap();
    let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
    eprintln!("{label}: reused {reused}, max |dlogit| {diff:.3e}, logit range {range:.3}, relative {:.2}%", 100.0 * diff / range);
    assert_eq!(ops::argmax(&got), ops::argmax(&want), "{label}: cached/fresh argmax differs");
    assert!(diff <= 0.01 * range, "{label}: cached/fresh logits differ by {diff} ({:.2}% of range {range})", 100.0 * diff / range);
}

/// A pure-attention model can rewind an arbitrary tail: the cached continuation must match a clean prefill even
/// after another slot verified. Only an unset `STRATA_REWIND_ATTN_MODEL` skips; a configured wrong-kind fixture fails.
#[test]
fn tail_rewind_attention_only_matches_full_prefill() {
    let _gpu = common::gpu_lock();
    let Some(fx) = common::rewind_fixture("STRATA_REWIND_ATTN_MODEL", common::RewindKind::AttentionOnly) else { return };
    let g = Gguf::open(&fx.path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(50)).unwrap();
    assert!(ids.len() >= 400, "the test prompt produced {} tokens, need 400", ids.len());
    let other = tok.encode("Zebra quantum xylophone").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("{bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 2, false).unwrap();
        gm.adapt_every = 0;
        assert_eq!(gm.snapshot_depth(), 0, "{bk}: an attention-only fixture has no DeltaNet snapshots");
        for off in [1usize, 3] {
            let diverge = 344 - off;
            stage_tail_rewind(&mut gm, &ids, 340, true);
            assert_tail_rewind_case(&mut gm, &ids, &other, diverge, diverge, &format!("{bk} attention off {off}"));
        }
    }
}

/// A DeltaNet model may only rewind inside the last verify's snapshot window (`1..=nsnap` after `snap_start`).
/// With `k = 2`, offsets 1 and 2 are inside; offset 3 is inside the verify but outside the window; a divergence
/// before `snap_start` has no usable state. The latter two must fall back to a full prefill and stay exact.
#[test]
fn tail_rewind_deltanet_snapshot_window_matches_full_prefill() {
    let _gpu = common::gpu_lock();
    let Some(fx) = common::rewind_fixture("STRATA_REWIND_DELTA_MODEL", common::RewindKind::DeltaNet) else { return };
    let g = Gguf::open(&fx.path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(50)).unwrap();
    assert!(ids.len() >= 400, "the test prompt produced {} tokens, need 400", ids.len());
    let other = tok.encode("Zebra quantum xylophone").unwrap();
    for (bk, gpu) in common::backends() {
        let tmax = gpu.verify_rows();
        let k = 2.min(rusting_strata::gpu_model::SNAP_MAX).min(tmax.saturating_sub(1));
        let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, 1024, 64, 512 << 20, k, 2, false).unwrap();
        gm.adapt_every = 0;
        let d = gm.snapshot_depth();
        if d < 2 || d >= 4 {
            eprintln!("SKIP: {bk}: snapshot depth {d} (verify rows {tmax}) cannot exercise 1, nsnap and an out-of-window offset inside the 4-token verify");
            continue;
        }
        for (what, diverge, expected) in [("offset 1", 341, 341usize), ("offset nsnap", 340 + d, 340 + d),
                                          ("outside window", 341 + d, 0), ("before snap_start", 339, 0)] {
            let label = format!("{bk} DeltaNet {what}");
            stage_tail_rewind(&mut gm, &ids, 340, true);
            assert_tail_rewind_case(&mut gm, &ids, &other, diverge, expected, &label);
        }
    }
}

/// Auxiliary state (Qwen4's PLE ring and QSA) cannot be truncated with `pos`. With no usable snapshots on slot 0
/// the cached path must return `reused == 0` and match a clean prefill: stale auxiliary state cannot pass silently.
#[test]
fn tail_rewind_auxiliary_state_falls_back_to_full_prefill() {
    let _gpu = common::gpu_lock();
    let Some(fx) = common::auxiliary_fixture() else { return };
    let g = Gguf::open(&fx.path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(50)).unwrap();
    assert!(ids.len() >= 400, "the test prompt produced {} tokens, need 400", ids.len());
    let other = tok.encode("Zebra quantum xylophone").unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("{bk}");
        let mut gm = GpuModel::load_slots_kv(&m, gpu, 1024, 64, 512 << 20, 2, false).unwrap();
        gm.adapt_every = 0;
        stage_tail_rewind(&mut gm, &ids, 340, false);
        assert_tail_rewind_case(&mut gm, &ids, &other, 339, 0, &format!("{bk} auxiliary"));
    }
}

/// GPU measurement (ignored): exact per-slot DeltaNet snapshot bytes at several depths and two context budgets.
/// Cross-checks the allocation formula from `load_part`, verifies context independence, and reports the VRAM budget.
/// `mem_info` is only a cross-check; the acceptance counter is the sum of `Buf::len()` for each `Snap`.
#[test]
#[ignore = "GPU measurement: set STRATA_REWIND_DELTA_MODEL and run under strata-gpu-lock"]
fn snapshot_bytes_by_depth_and_context() {
    let _gpu = common::gpu_lock();
    let Some(fx) = common::rewind_fixture("STRATA_REWIND_DELTA_MODEL", common::RewindKind::DeltaNet) else { return };
    let g = Gguf::open(&fx.path).unwrap();
    let m = Model::load(&g).unwrap();
    let c = &m.cfg;
    let n_delta = c.layers.iter().filter(|&&k| k == rusting_strata::config::LayerKind::Delta).count();
    assert!(n_delta > 0, "the DeltaNet fixture has no DeltaNet layers");
    let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
    let channels = c.ssm_d_inner + 2 * nk * dk;
    for (bk, _) in common::backends() {
        let Some(gpu) = common::backend(bk) else { continue };
        let tmax = gpu.verify_rows();
        let stride = gpu.delta_snap_stride().max(1);
        let max_depth = rusting_strata::gpu_model::SNAP_MAX.min(tmax.saturating_sub(1));
        let mut by_depth: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for (ctx_name, ctx) in [("small", 1024usize), ("larger", 8192)] {
            for depth in 1..=max_depth {
                let Some(gpu) = common::backend(bk) else { break };
                let (free, total) = gpu.mem_info().unwrap();
                let mut gm = GpuModel::load_slots_kv_mtp(&m, gpu, ctx, 64, 512 << 20, depth, 2, false).unwrap();
                gm.adapt_every = 0;
                let d = gm.snapshot_depth();
                assert_eq!(d, depth.min(rusting_strata::gpu_model::SNAP_MAX).min(tmax.saturating_sub(1)),
                           "{bk}: snapshot depth {d} for requested depth {depth}");
                // load_part: sc = nsnap*(conv-1)*channels, ss = ceil(nsnap/stride)*d_inner*d_state,
                // y = TMAX*channels, b = g = TMAX*dt_rank floats, four bytes each, per DeltaNet layer and slot.
                let per_layer = 4 * (d * (c.ssm_conv - 1) * channels
                    + d.div_ceil(stride) * c.ssm_d_inner * dk
                    + rusting_strata::cpu_worker::TMAX * (channels + 2 * nv));
                let expect = per_layer * n_delta;
                let mut slots = Vec::new();
                for s in 0..gm.slots() {
                    let layers = gm.slot_snapshot_bytes(s);
                    assert_eq!(layers.len(), n_delta, "{bk} ctx {ctx_name} depth {d}: slot {s} has {} snapshot layers, expected {n_delta}", layers.len());
                    assert!(layers.iter().all(|&b| b == per_layer), "{bk} ctx {ctx_name} depth {d}: slot {s} layer sizes {layers:?} != {per_layer} B");
                    let sum: usize = layers.iter().sum();
                    assert_eq!(sum, expect, "{bk} ctx {ctx_name} depth {d}: slot {s} has {sum} B, formula says {expect} B");
                    slots.push(sum);
                }
                assert!(slots.iter().all(|&b| b == slots[0]), "{bk} ctx {ctx_name} depth {d}: slots differ: {slots:?}");
                let total_bytes: usize = slots.iter().sum();
                assert!(total_bytes <= total, "{bk}: snapshots {total_bytes} B exceed the {total} B device");
                by_depth.entry(d).or_default().push(slots[0]);
                eprintln!("{bk}: ctx {ctx_name} ({ctx}), depth {d}, slots {}: per-slot {:.2} MiB, total {:.2} MiB ({} B); VRAM free/total {:.0}/{:.0} MiB",
                          slots.len(), slots[0] as f64 / 1048576.0, total_bytes as f64 / 1048576.0, total_bytes,
                          free as f64 / 1048576.0, total as f64 / 1048576.0);
                eprintln!("  formula per Delta layer: 4*({d}*({}-1)*{channels} + ceil({d}/{stride})*{}*{dk} + TMAX({})*({channels}+2*{nv})) = {per_layer} B; layers {n_delta}",
                          c.ssm_conv, c.ssm_d_inner, rusting_strata::cpu_worker::TMAX);
            }
        }
        for (depth, v) in &by_depth {
            assert_eq!(v.len(), 2, "{bk}: depth {depth} was not measured at both contexts");
            assert_eq!(v[0], v[1], "{bk}: snapshot bytes at depth {depth} changed with context: {v:?}");
        }
        eprintln!("{bk}: snapshot bytes are context-independent at fixed depth; the slot-fit estimate counts KV/live state but not these buffers");
    }
}

/// STRATA_QWEN4_DFLASH2 points to the converted companion GGUF.
#[test]
fn qwen4_dflash2_matches_greedy() {
    let _gpu = common::gpu_lock();
    let Some(path) = std::env::var_os("STRATA_QWEN4_DFLASH2") else { return };
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let aux = Gguf::open(std::path::Path::new(&path)).unwrap();
    let m = Model::load_with_aux(&g, Some(&aux), &[]).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("Write a Rust function that sorts an array of integers.\n```rust\nfn sort").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 1024 << 20, 3).unwrap();
        assert!(gm.has_dflash());
        gm.adapt_every = 0;
        gm.short = 0;
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut plain = Vec::new();
        for _ in 0..48 {
            plain.push(t);
            t = gm.step_greedy(t).unwrap();
        }
        gm.reset().unwrap();
        t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut spec = Vec::new();
        while spec.len() < plain.len() {
            let (block, next, _) = gm.dflash_spec_step(t, &mut ops::Sampler::greedy()).unwrap();
            spec.extend(block);
            t = next;
        }
        eprintln!("{bk} DFlash2 accepted {}/{}", gm.drafts.1, gm.drafts.0);
        assert!(gm.drafts.1 > 0);
        assert_eq!(&spec[..plain.len()], plain, "{bk}");
    }
}

/// `step_rows` across two slots with opposite `cvec` settings, then swapped on the next step (replaying the same
/// graph key), on both a single device (`load_slots`) and a 2-part split (`load_split`, steered layer on part 1).
#[cfg(feature = "cvec")]
#[test]
fn cvec_step_rows_opposite_slots_and_swap() {
    use rusting_strata::cvec::{CvecHost, CvecMode};
    let _gpu = common::gpu_lock();

    let dir = std::env::temp_dir().join(format!("strata_cvec_swap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_2l.gguf");

    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let mut arch_v = Vec::new(); w_s(&mut arch_v, "qwen3");
    w_kv(&mut kvs, "general.architecture", 8, &arch_v);
    w_kv(&mut kvs, "qwen3.block_count", 4, &2u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut n_tensors = 0u64;
    let mut seed = 1usize;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
        n_tensors += 1;
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    for il in 0..2 {
        add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.ffn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
    }
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_tensors.to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(&path, &gg).unwrap();

    let g = Gguf::open(&path).unwrap();
    let mut m = Model::load(&g).unwrap();
    let mut dir_v = vec![0.0f32; 2 * 64];
    for i in 0..64 { dir_v[64 + i] = if i % 2 == 0 { 2.0 } else { -2.0 }; }
    let host = CvecHost {
        dir: dir_v,
        s: vec![0.0, 1.0],
        steered: vec![false, true],
        mode: CvecMode::Add,
        first: 1,
        last: 1,
        n_embd: 64,
        default_on: true,
        digest: 42,
        summary: "add:1-1 (1 steered)".to_string(),
    };
    m.set_cvec(host.clone());

    let schedule: [(u32, (bool, bool)); 3] = [
        (1, (true, false)),
        (2, (false, true)),
        (3, (true, false)),
    ];
    let mut st0 = State::new(&m.cfg);
    let mut st1 = State::new(&m.cfg);
    let mut cpu_ref = Vec::with_capacity(schedule.len());
    for (step_idx, &(tok, (s0_on, s1_on))) in schedule.iter().enumerate() {
        m.set_cvec_enabled(s0_on);
        let l0 = m.step(&mut st0, tok);
        m.set_cvec_enabled(s1_on);
        let l1 = m.step(&mut st1, tok);
        let slot_gap = max_diff(&l0, &l1);
        assert!(slot_gap > 0.1, "CPU step {step_idx}: slots must differ (gap={slot_gap})");
        cpu_ref.push([l0, l1]);
    }

    let run_and_check = |label: &str, gm: &mut GpuModel| {
        gm.set_cvec(&host).unwrap();
        // Capture single-slot GPU baselines for each slot's exact toggle schedule.
        let mut gpu_ref = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
        for s in 0..2 {
            gm.use_slot(0);
            gm.reset().unwrap();
            for (step_idx, &(tok, pair)) in schedule.iter().enumerate() {
                let on = if s == 0 { pair.0 } else { pair.1 };
                gm.set_slot_cvec(0, on).unwrap();
                gpu_ref[step_idx][s] = gm.step(tok).unwrap();
            }
        }
        // Reset both slots and run batched `step_rows` with opposite settings, swapping on subsequent steps.
        gm.use_slot(0);
        gm.reset().unwrap();
        gm.use_slot(1);
        gm.reset().unwrap();
        for (step_idx, &(tok, (s0_on, s1_on))) in schedule.iter().enumerate() {
            gm.set_slot_cvec(0, s0_on).unwrap();
            gm.set_slot_cvec(1, s1_on).unwrap();
            let out = gm.step_rows(&[(0, tok, true), (1, tok, true)]).unwrap();
            assert_eq!(out.len(), 2, "{label} step {step_idx}");
            let (mut cpu_d, mut gpu_d) = ([0.0f32; 2], [0.0f32; 2]);
            for s in 0..2 {
                let want_tok = ops::argmax(&cpu_ref[step_idx][s]);
                assert_eq!(out[s].0 as usize, want_tok, "{label} step {step_idx} slot {s} argmax");
                cpu_d[s] = max_diff(&out[s].1, &cpu_ref[step_idx][s]);
                gpu_d[s] = max_diff(&out[s].1, &gpu_ref[step_idx][s]);
                assert!(gpu_d[s] < 1e-4, "{label} step {step_idx} slot {s}: vs single GPU max_diff={}", gpu_d[s]);
                assert!(cpu_d[s] < 1e-2, "{label} step {step_idx} slot {s}: vs CPU max_diff={}", cpu_d[s]);
            }
            let slot_gap = max_diff(&out[0].1, &out[1].1);
            assert!(slot_gap > 0.1, "{label} step {step_idx}: slots must differ (gap={slot_gap})");
            eprintln!(
                "{label} step {step_idx} ({s0_on}/{s1_on}): tok=({}, {}) vs_gpu=({:.2e}, {:.2e}) vs_cpu=({:.2e}, {:.2e}) slot_gap={slot_gap:.3}",
                out[0].0, out[1].0, gpu_d[0], gpu_d[1], cpu_d[0], cpu_d[1]
            );
        }
    };

    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 64, 0, 0, 2).unwrap();
        run_and_check(&format!("{bk} 1-part"), &mut gm);
        drop(gm);

        let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
            Some(match bk {
                "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?),
                "vulkan" => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?),
                "hip" => Box::new(rusting_strata::hip::Gpu::new(0).ok()?),
                _ => return None,
            })
        };
        if let (Some(g0), Some(g1)) = (open(), open()) {
            let mut sp = GpuModel::load_split(&m, vec![g0, g1], 64, 0, 0, 0, 2).unwrap();
            assert_eq!(sp.part_layers(), vec![1, 1], "{bk}: expected 1 layer per part");
            run_and_check(&format!("{bk} 2-part"), &mut sp);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn head_input_matches_final_norm() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.hc_n > 0 || m.cfg.hadamard.is_some() { return; }
    let norm = m.w.get("output_norm.weight").unwrap().to_f32();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        assert!(gm.last_head_input().is_err());
        gm.short = 0;
        for token in [1, 2, 3] {
            let logits = if token == 1 { gm.prefill(&[4, 5, 6, 7, token]).unwrap() } else { gm.step(token).unwrap() };
            let input = gm.last_head_input().unwrap();
            assert_eq!(logits.len(), m.cfg.n_vocab);
            assert_eq!(input.len(), m.cfg.n_embd);
            let mut expected = vec![0.; input.len()];
            ops::rms_norm(&gm.hidden().unwrap(), &norm, m.cfg.eps, &mut expected);
            assert!(input.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4 * (1. + b.abs())), "{bk} token {token}");
        }
        let (logits, rows) = gm.verify_with_head_inputs(&[8, 9, 10]).unwrap();
        assert_eq!((logits.len(), rows.len()), (3, 3));
        assert_eq!(gm.last_head_input().unwrap(), rows[2]);
        let head = m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")).unwrap();
        for (row, want) in rows.iter().zip(logits) {
            let mut projected = vec![0.; want.len()];
            head.matvec(row, &mut projected);
            let error: f32 = projected.iter().zip(&want).map(|(x, y)| (x - y).powi(2)).sum();
            let scale: f32 = want.iter().map(|x| x * x).sum();
            assert!(error < 0.01 * scale, "{bk} head projection error {error}, scale {scale}");
        }
        gm.reset().unwrap();
        assert!(gm.last_head_input().is_err());
    }
}

/// Incremental segmented expert cache shrink/grow and numerical parity on a real MoE model.
#[test]
fn segmented_expert_cache_incremental_resize_and_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if !m.cfg.is_moe() { eprintln!("SKIP: segmented resize requires a MoE model"); return; }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompt = tok.encode("The capital of France is Paris, and the capital of Germany is").unwrap();

    for (bk, gpu) in common::backends() {
        if !gpu.moe_indirect_supported() { eprintln!("SKIP: {bk} lacks indirect MoE addressing"); continue; }
        let _addr = common::EnvVar::set(&_gpu, "STRATA_EXPERT_ADDRESSING", "indirect");
        let mut gm = GpuModel::load(&m, gpu, 256, 32, 256 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.short = 0;
        let cache = gm.cache.as_ref().expect("MoE cache");
        assert!(cache.indirect());
        assert!(cache.fully_resident());
        let total = cache.total_experts();
        let strides = (0..m.cfg.n_layer).filter_map(|il| cache.layer(il))
            .map(|lx| (lx.mats[2].off + lx.mats[2].bytes).next_multiple_of(16));
        let min_stride = strides.clone().min().unwrap();
        let max_stride = strides.max().unwrap();
        let full_budget = cache.slot_bytes_total();
        let partial_budget = full_budget * 2 / 5;
        let smaller_budget = full_budget / 5;
        let sub_seg_budget = 4 * max_stride;
        let check_shrink = |t: rusting_strata::expert_cache::ResizeTelemetry| {
            assert!(t.actual_allocated_bytes <= t.effective_budget_bytes, "{bk}: {t:?}");
            let relocated = t.relocated_experts as u64;
            assert!((relocated * min_stride as u64..=relocated * max_stride as u64).contains(&t.dtod_bytes), "{bk}: {t:?}");
            if t.admitted_experts > 0 {
                assert!(t.weight_htod_bytes > 0);
                assert!(t.weight_htod_bytes <= t.admitted_experts as u64 * max_stride as u64);
            } else {
                assert_eq!(t.weight_htod_bytes, 0);
            }
        };

        // Baseline full-residency logits.
        let ref_pre = gm.prefill(&prompt).unwrap();
        let tok0 = ops::argmax(&ref_pre) as u32;
        let ref_dec = gm.step(tok0).unwrap();

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), partial_budget).unwrap();
        check_shrink(gm.cache.as_ref().unwrap().last_resize_telemetry());

        // Partial -> Smaller Partial -> Sub-segment (< 1 preferred segment) -> Full.
        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), smaller_budget).unwrap();
        let t_p2 = gm.cache.as_ref().unwrap().last_resize_telemetry();
        check_shrink(t_p2);

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), sub_seg_budget).unwrap();
        let t_sub = gm.cache.as_ref().unwrap().last_resize_telemetry();
        check_shrink(t_sub);
        eprintln!("{bk}: sub-segment shrink {t_sub:?}");

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), full_budget).unwrap();
        assert_eq!(gm.cache.as_ref().unwrap().resident_count(), total);
        assert!(gm.cache.as_ref().unwrap().fully_resident());

        // Exercise the runtime reserve path and check that its ledger follows the live segments.
        let before = gm.ledger_snapshots().remove(0);
        assert_eq!(before.budget.expert_cache_bytes, full_budget);
        let free = gm.gpu.mem_info().unwrap().0;
        gm.vram_reserve(Some(free + full_budget - partial_budget)).unwrap();
        let shrunk = gm.ledger_snapshots().remove(0);
        let cache = gm.cache.as_ref().unwrap();
        assert!(cache.slot_bytes_total() < full_budget, "{bk}: runtime reserve did not reclaim any segments");
        assert_eq!(shrunk.budget.expert_cache_bytes + shrunk.budget.expert_segment_slack_bytes, cache.slot_bytes_total());
        assert_eq!(shrunk.budget.expert_metadata_bytes, before.budget.expert_metadata_bytes);
        gm.vram_reserve(Some(0)).unwrap();
        let restored = gm.ledger_snapshots().remove(0);
        assert_eq!(restored.budget.expert_cache_bytes, full_budget);
        assert_eq!(restored.budget.expert_segment_slack_bytes, 0);
        assert_eq!(restored.pending_peak_bytes, 0);
        assert!(gm.cache.as_ref().unwrap().fully_resident());

        // Post-cycle numerical parity must be bit-exact against pre-resize full-residency logits.
        gm.reset().unwrap();
        let post_pre = gm.prefill(&prompt).unwrap();
        let post_dec = gm.step(tok0).unwrap();
        assert_eq!(max_diff(&ref_pre, &post_pre), 0.0, "{bk}: prefill parity after resize cycles");
        assert_eq!(max_diff(&ref_dec, &post_dec), 0.0, "{bk}: decode parity after resize cycles");
        drop(gm);
        drop(_addr);
        let _addr = common::EnvVar::set(&_gpu, "STRATA_EXPERT_ADDRESSING", "contiguous");

        let Some((_, gpu_c)) = common::backends().into_iter().find(|(b, _)| *b == bk) else { continue };
        let mut gm_c = GpuModel::load(&m, gpu_c, 256, 32, 256 << 20, 0).unwrap();
        gm_c.adapt_every = 0;
        gm_c.short = 0;
        assert!(!gm_c.cache.as_ref().unwrap().indirect());
        gm_c.reset().unwrap();
        assert_eq!(max_diff(&ref_pre, &gm_c.prefill(&prompt).unwrap()), 0.0, "{bk}: contiguous prefill parity");
        assert_eq!(max_diff(&ref_dec, &gm_c.step(tok0).unwrap()), 0.0, "{bk}: contiguous decode parity");
    }
}
