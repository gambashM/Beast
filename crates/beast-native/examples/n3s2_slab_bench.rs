//! N3-2 Step 3 STANDALONE slab bench — no engine wiring.
//!
//! Measures, interleaved with >=6 trials and reported as medians:
//!   1. COLD QD8: slab misses filled by `DirectIoReader` (zero-copy
//!      `beast_io_read_batch_direct` into 4 KiB-aligned slots) vs the
//!      staged `read_batch` control, GB/s of REQUESTED bytes against
//!      the 5.286 GB/s SN850X ceiling (PLAN.md ledger, N2-1 Step 2).
//!   2. WARM hits: lookup-only latency and scan bandwidth from DDR5.
//!   3. HIT-RATE under a deterministic skewed access pattern.
//!   4. REAL GGUF (opt-in `--real`): 16 per-expert slices of
//!      `blk.0.ffn_gate_exps.weight` from shard 2, byte-verified
//!      against buffered preads. Read-only; skipped when absent.
//!
//! Synthetic file: 1 GiB temp file in the OS temp dir, written once and
//! `sync_all`'d. Slab: 1 GiB cap, 64 MiB blocks (so QD8 groups share a
//! block), 128 unaligned 3 MiB "expert" keys = 384 MiB.
//!
//! Usage: cargo run --release -p beast-native --example n3s2_slab_bench
//!        [--trials 7] [--real] [--model-dir C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS]
//!
//! Machine state: record it yourself before running (idle CPU/disk,
//! nothing else loading the model). Contaminated runs are void.

use beast_native::loader::TensorTable;
use beast_native::slab::{superset, DirectIoReader, Slab, SlabConfig, SlabKey, SlabReader};
use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

const CEIL_GBPS: f64 = 5.286;
const SLAB_CAP: usize = 1 << 30;
const BLOCK: usize = 64 << 20;
const N_KEYS: usize = 128;
const KEY_LEN: usize = 3 * 1024 * 1024; // 3 MiB expert slab

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "beast_n3s2_slab_{}_{}_{}.bin",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ))
}

fn write_synthetic_file(path: &std::path::Path, size: usize) {
    let mut f = std::fs::File::create(path).unwrap();
    let chunk = vec![0x5Au8; 1 << 20];
    let mut written = 0usize;
    while written < size {
        let n = (size - written).min(chunk.len());
        f.write_all(&chunk[..n]).unwrap();
        written += n;
    }
    f.sync_all().unwrap();
}

/// In-memory reader for the hit-rate phase (slab logic only, no disk).
struct MemReader {
    data: Vec<u8>,
}
impl SlabReader for MemReader {
    fn read_superset(
        &mut self,
        key: &SlabKey,
        dst: &mut [u8],
    ) -> Result<(), beast_native::slab::SlabError> {
        let (aligned_off, head, aligned_len) = superset(key.offset, key.len);
        assert_eq!(dst.len() as u64, aligned_len);
        let need = (head + key.len) as usize;
        dst[..need].copy_from_slice(&self.data[aligned_off as usize..aligned_off as usize + need]);
        Ok(())
    }
}

fn cold_trial_slab(
    dir: &std::path::Path,
    keys: &[SlabKey],
    handles: &mut BTreeMap<String, beast_ffi::DirectIoFile>,
    qd: usize,
) -> f64 {
    let t0 = Instant::now();
    let mut slab = Slab::new(SlabConfig {
        capacity_bytes: SLAB_CAP,
        block_bytes: BLOCK,
        qd: 8,
        decay_interval: 1024,
        lru_k: 2,
        promote_at: 3,
    })
    .unwrap();
    let mut reader = DirectIoReader::new(dir, handles, qd);
    slab.fetch_batch_with(keys, &mut reader, |_, slices| {
        // Touch every byte once (proves the slot contents, not just
        // the read return code) while the borrow is live.
        let mut sum: u64 = 0;
        for s in slices.iter() {
            for b in s.iter() {
                sum = sum.wrapping_add(*b as u64);
            }
        }
        std::hint::black_box(sum);
    })
    .unwrap();
    t0.elapsed().as_secs_f64()
}

fn cold_trial_staged(
    dir: &std::path::Path,
    keys: &[SlabKey],
    handles: &mut BTreeMap<String, beast_ffi::DirectIoFile>,
    qd: usize,
) -> f64 {
    // Control: existing staged read_batch into Vec bufs (memcpy path).
    let name = keys[0].shard.clone();
    let handle = if handles.contains_key(&name) {
        &mut handles.get_mut(&name).unwrap()
    } else {
        handles.insert(
            name.clone(),
            beast_ffi::DirectIoFile::open(&dir.join(&name), qd as u32).unwrap(),
        );
        &mut handles.get_mut(&name).unwrap()
    };
    let jobs: Vec<(u64, u64)> = keys.iter().map(|k| (k.offset, k.len)).collect();
    let mut bufs: Vec<Vec<u8>> = jobs.iter().map(|&(_, l)| vec![0u8; l as usize]).collect();
    let t0 = Instant::now();
    handle.read_batch(&jobs, &mut bufs).unwrap();
    let mut sum: u64 = 0;
    for b in &bufs {
        for x in b.iter() {
            sum = sum.wrapping_add(*x as u64);
        }
    }
    std::hint::black_box(sum);
    t0.elapsed().as_secs_f64()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut trials = 7usize;
    let mut want_real = false;
    let mut qd: usize = 8;
    let mut model_dir = r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trials" => {
                trials = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(7);
                i += 1;
            }
            "--qd" => {
                qd = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(8);
                i += 1;
            }
            "--real" => want_real = true,
            "--model-dir" => {
                if let Some(v) = args.get(i + 1) {
                    model_dir = v.clone();
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    println!("== N3-2 Step 3 slab bench ==");
    println!(
        "host: {} {} (idle-check manually; void contaminated runs)",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "beast_ffi::available() = {}  alignment = {}",
        beast_ffi::available(),
        beast_ffi::alignment()
    );
    println!("ceiling (SN850X, PLAN.md ledger): {CEIL_GBPS} GB/s");
    println!(
        "slab: {SLAB_CAP} B cap, {BLOCK} B blocks, qd 8; keys: {N_KEYS} x {KEY_LEN} B unaligned"
    );
    println!("trials: {trials} (medians), qd: {qd}");

    // ---- synthetic 1 GiB file, 128 unaligned 3 MiB keys ----
    let path = temp_path("synthetic");
    println!("writing {} MiB synthetic shard: {}", 1024, path.display());
    write_synthetic_file(&path, 1 << 30);
    let shard_name = path.file_name().unwrap().to_str().unwrap().to_string();
    let dir = path.parent().unwrap().to_path_buf();
    let mut keys: Vec<SlabKey> = Vec::with_capacity(N_KEYS);
    for j in 0..N_KEYS {
        // Unaligned: 160 + j*997 mod 4096 residue, well-spaced slots.
        let off = 160 + ((j * 997) % 4096) as u64 + j as u64 * (KEY_LEN as u64 + 4096);
        keys.push(SlabKey::new(shard_name.clone(), off, KEY_LEN as u64));
    }
    let total_bytes = (N_KEYS * KEY_LEN) as f64;

    if beast_ffi::available() {
        let mut slab_times: Vec<f64> = Vec::new();
        let mut staged_times: Vec<f64> = Vec::new();
        for t in 0..trials {
            let mut handles: BTreeMap<String, beast_ffi::DirectIoFile> = BTreeMap::new();
            if t % 2 == 0 {
                slab_times.push(cold_trial_slab(&dir, &keys, &mut handles, qd));
                staged_times.push(cold_trial_staged(&dir, &keys, &mut handles, qd));
            } else {
                staged_times.push(cold_trial_staged(&dir, &keys, &mut handles, qd));
                slab_times.push(cold_trial_slab(&dir, &keys, &mut handles, qd));
            }
        }
        let med_slab = median(slab_times.clone());
        let med_staged = median(staged_times.clone());
        println!("\nCOLD QD8 ({} trials, interleaved slab/staged):", trials);
        println!(
            "  slab zero-copy : {:.3} s  -> {:.3} GB/s ({:.1}% of ceiling)",
            med_slab,
            total_bytes / 1e9 / med_slab,
            100.0 * total_bytes / 1e9 / med_slab / CEIL_GBPS
        );
        println!(
            "  staged control : {:.3} s  -> {:.3} GB/s ({:.1}% of ceiling)",
            med_staged,
            total_bytes / 1e9 / med_staged,
            100.0 * total_bytes / 1e9 / med_staged / CEIL_GBPS
        );
        println!(
            "  slab times: {:?}",
            slab_times
                .iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>()
        );
        println!(
            "  staged times: {:?}",
            staged_times
                .iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>()
        );

        // ---- warm hits: load once, then hammer the same 128 keys ----
        let mut handles: BTreeMap<String, beast_ffi::DirectIoFile> = BTreeMap::new();
        let mut slab = Slab::new(SlabConfig {
            capacity_bytes: SLAB_CAP,
            block_bytes: BLOCK,
            qd: 8,
            decay_interval: 1024,
            lru_k: 2,
            promote_at: 3,
        })
        .unwrap();
        {
            let mut reader = DirectIoReader::new(&dir, &mut handles, 8);
            slab.fetch_batch(&keys, &mut reader).unwrap();
        }
        let mut lookup_times: Vec<f64> = Vec::new();
        let mut scan_times: Vec<f64> = Vec::new();
        let mut reader = DirectIoReader::new(&dir, &mut handles, 8);
        for _ in 0..trials {
            // Lookup only: fetch + drop the borrow, no byte touch.
            let t0 = Instant::now();
            for k in &keys {
                let _ = slab.fetch(k, &mut reader).unwrap();
            }
            lookup_times.push(t0.elapsed().as_secs_f64());
            // Lookup + full byte scan (DDR5 streaming bandwidth).
            let t0 = Instant::now();
            let mut sum: u64 = 0;
            for k in &keys {
                let s = slab.fetch(k, &mut reader).unwrap();
                for b in s.iter() {
                    sum = sum.wrapping_add(*b as u64);
                }
            }
            std::hint::black_box(sum);
            scan_times.push(t0.elapsed().as_secs_f64());
        }
        let med_l = median(lookup_times);
        let med_s = median(scan_times);
        println!("\nWARM (128 keys resident, {trials} trials):");
        println!(
            "  lookup-only: {:.3} ms/pass, {:.1} us/key",
            med_l * 1000.0,
            med_l * 1e6 / N_KEYS as f64
        );
        println!(
            "  lookup+scan: {:.3} s/pass -> {:.2} GB/s (DDR5 streaming)",
            med_s,
            total_bytes / 1e9 / med_s
        );
        let st = slab.stats();
        println!(
            "  stats: hits={} misses={} evictions={} allocated={} B resident={} entries",
            st.hits, st.misses, st.evictions, st.allocated_bytes, st.resident_entries
        );
    } else {
        println!("\nDirect I/O unavailable (native lib not built): cold/warm QD8 phases skipped.");
        println!("Slab logic + hit-rate phase still measured below.");
    }

    // ---- hit-rate: skewed deterministic pattern, slab holds 32 of 128 ----
    {
        let mut data = vec![0xA5u8; 1 << 30];
        data[..21].copy_from_slice(b"beast-n3s2-slab-bench");
        let mut reader = MemReader { data };
        let mut slab = Slab::new(SlabConfig {
            capacity_bytes: 32 * KEY_LEN, // 32 slots resident
            block_bytes: BLOCK.min(32 * KEY_LEN),
            qd: 8,
            decay_interval: 1024,
            lru_k: 2,
            promote_at: 3,
        })
        .unwrap();
        let mut s: u64 = 0x9E37_79B9;
        let next = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s >> 33
        };
        let accesses = 2000usize;
        for _ in 0..accesses {
            // 70% hot set (first 32 keys), 30% uniform over all 128.
            let idx = if next(&mut s) % 10 < 7 {
                (next(&mut s) % 32) as usize
            } else {
                (next(&mut s) % N_KEYS as u64) as usize
            };
            slab.fetch(&keys[idx], &mut reader).unwrap();
        }
        let st = slab.stats();
        println!(
            "\nHIT-RATE ({} accesses, 32 resident / 128 keys, 70% hot set):",
            accesses
        );
        println!(
            "  hits={} misses={} evictions={} promotions={} hit_rate={:.3}",
            st.hits,
            st.misses,
            st.evictions,
            st.promotions,
            slab.hit_rate()
        );
    }

    // ---- real GGUF (opt-in, read-only) ----
    if want_real {
        let md = std::path::Path::new(&model_dir);
        let table_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/native/deepseek41-tensors.json");
        if !md.exists() || !table_path.exists() || !beast_ffi::available() {
            println!("\nREAL GGUF: SKIP (model dir/table missing or Direct I/O unavailable)");
        } else {
            let table = TensorTable::load(&table_path).expect("tensor table loads");
            let t = table
                .get("blk.0.ffn_gate_exps.weight")
                .expect("expert tensor");
            let per_expert = t.nbytes / 384;
            println!(
                "\nREAL GGUF: {} shard {} offset {} nbytes {} (per-expert {} B)",
                t.name, t.shard, t.offset, t.nbytes, per_expert
            );
            let rkeys: Vec<SlabKey> = (0..16u64)
                .map(|e| SlabKey::new(t.shard.clone(), t.offset + e * per_expert, per_expert))
                .collect();
            println!(
                "  expert offsets %4096: {:?}",
                rkeys.iter().map(|k| k.offset % 4096).collect::<Vec<_>>()
            );
            let mut handles: BTreeMap<String, beast_ffi::DirectIoFile> = BTreeMap::new();
            let mut times: Vec<f64> = Vec::new();
            for _ in 0..3 {
                let mut slab = Slab::new(SlabConfig {
                    capacity_bytes: 128 << 20,
                    block_bytes: 32 << 20,
                    qd: 8,
                    decay_interval: 1024,
                    lru_k: 2,
                    promote_at: 3,
                })
                .unwrap();
                let t0 = Instant::now();
                {
                    let mut reader = DirectIoReader::new(md, &mut handles, 8);
                    slab.fetch_batch(&rkeys, &mut reader).unwrap();
                }
                times.push(t0.elapsed().as_secs_f64());
                // Verify head + tail of every served slice vs buffered pread.
                let f = std::fs::File::open(md.join(&t.shard)).unwrap();
                use std::io::{Read, Seek, SeekFrom};
                for k in &rkeys {
                    let mut head_buf = vec![0u8; 4096];
                    let mut f = &f;
                    f.seek(SeekFrom::Start(k.offset)).unwrap();
                    f.read_exact(&mut head_buf).unwrap();
                    assert_eq!(
                        &slab.get(k).unwrap()[..4096],
                        &head_buf[..],
                        "head mismatch expert @{}",
                        k.offset
                    );
                    let mut tail_buf = vec![0u8; 4096];
                    f.seek(SeekFrom::Start(k.offset + k.len - 4096)).unwrap();
                    f.read_exact(&mut tail_buf).unwrap();
                    let g = slab.get(k).unwrap();
                    assert_eq!(
                        &g[g.len() - 4096..],
                        &tail_buf[..],
                        "tail mismatch expert @{}",
                        k.offset
                    );
                }
                println!(
                    "  real-expert batch verified (head+tail x16) in {:.3} s",
                    times.last().unwrap()
                );
            }
            let bytes = 16.0 * per_expert as f64;
            println!(
                "  REAL median: {:.3} s -> {:.3} GB/s ({:.1}% of ceiling)",
                median(times.clone()),
                bytes / 1e9 / median(times.clone()),
                100.0 * bytes / 1e9 / median(times) / CEIL_GBPS
            );
        }
    }

    std::fs::remove_file(&path).ok();
}
