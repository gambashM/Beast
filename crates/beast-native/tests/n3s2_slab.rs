//! N3-2 Step 3: hermetic tests for the routed-expert slab.
//!
//! Synthetic shards only (in-memory `MemReader`), MiB/KiB-scale slabs.
//! The Windows/Direct-I/O end-to-end test is gated on
//! `beast_ffi::available()` and a temp file (never the real model).

use beast_native::slab::{
    align_up, superset, Slab, SlabConfig, SlabError, SlabKey, SlabReader, Tier, ALIGNMENT,
};
use std::collections::HashMap;
use std::io::Write;

/// In-memory shard source: `shard -> bytes`, plus a log of the superset
/// geometry the slab asked for (aligned offset/length assertions).
struct MemReader {
    shards: HashMap<String, Vec<u8>>,
    calls: Vec<(String, u64, u64)>, // (shard, aligned_off, aligned_len)
}

impl MemReader {
    fn new(shard: &str, data: Vec<u8>) -> Self {
        let mut shards = HashMap::new();
        shards.insert(shard.to_string(), data);
        Self {
            shards,
            calls: Vec::new(),
        }
    }
}

impl SlabReader for MemReader {
    fn read_superset(&mut self, key: &SlabKey, dst: &mut [u8]) -> Result<(), SlabError> {
        let (aligned_off, head, aligned_len) = superset(key.offset, key.len);
        assert_eq!(dst.len() as u64, aligned_len, "dst must be the full slot");
        self.calls
            .push((key.shard.clone(), aligned_off, aligned_len));
        let src = self
            .shards
            .get(&key.shard)
            .ok_or_else(|| SlabError::Msg(format!("unknown shard {}", key.shard)))?;
        let need = (head + key.len) as usize;
        assert!(
            aligned_off as usize + need <= src.len(),
            "key past shard end"
        );
        dst[..need].copy_from_slice(&src[aligned_off as usize..aligned_off as usize + need]);
        Ok(())
    }
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut s = seed;
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        v.push((s >> 33) as u8);
    }
    v
}

fn key(offset: u64, len: u64) -> SlabKey {
    SlabKey::new("shard.gguf", offset, len)
}

fn small_slab(capacity: usize, block: usize) -> Slab {
    Slab::new(SlabConfig {
        capacity_bytes: capacity,
        block_bytes: block,
        qd: 8,
        decay_interval: 0, // off: keep freq bookkeeping exact
        lru_k: 2,
        promote_at: 3,
    })
    .unwrap()
}

// ---------------------------------------------------------------- geometry

#[test]
fn superset_geometry() {
    assert_eq!(superset(0, 4096), (0, 0, 4096));
    assert_eq!(superset(192, 176), (0, 192, 4096));
    assert_eq!(
        superset(4096 + 160, 2304000),
        (4096, 160, align_up(160 + 2304000, ALIGNMENT) as u64)
    );
    assert_eq!(superset(4095, 2), (0, 4095, 8192)); // straddles a page
    assert_eq!(superset(8192, 1), (8192, 0, 4096));
    assert_eq!(superset(100, 0), (0, 100, 0));
}

// ------------------------------------------------------- alignment + bytes

#[test]
fn slot_bases_are_4kib_aligned_and_bytes_exact() {
    let data = pattern(65536, 0x51AB);
    let mut reader = MemReader::new("shard.gguf", data.clone());
    let mut slab = small_slab(64 * 1024, 16 * 1024);
    // unaligned offsets and lengths, incl. page-straddling ones
    let keys = [
        key(0, 4096),
        key(1, 176),
        key(192, 5000),
        key(4095, 2),
        key(4096 + 160, 8193),
        key(16384 + 3232, 4096),
    ];
    for k in &keys {
        let got = slab.fetch(k, &mut reader).unwrap().to_vec();
        assert_eq!(
            &got,
            &data[k.offset as usize..k.offset as usize + k.len as usize]
        );
        let base = slab.slot_base_addr(k).unwrap();
        assert_eq!(base % ALIGNMENT, 0, "slot base {base} not 4 KiB-aligned");
    }
    // reader saw aligned geometry only
    assert!(!reader.calls.is_empty());
    for (_, off, len) in &reader.calls {
        assert_eq!(off % ALIGNMENT as u64, 0);
        assert_eq!(len % ALIGNMENT as u64, 0);
    }
    // lazy: three 16 KiB blocks committed for 45 KiB of slots
    // (2 blocks hold at most 32 KiB), never a fourth (64 KiB cap)
    assert_eq!(slab.allocated_bytes(), 48 * 1024);
    assert!(slab.allocated_bytes() <= slab.capacity_bytes());
}

#[test]
fn fetch_hit_serves_without_reader_and_counts() {
    let data = pattern(8192, 7);
    let mut reader = MemReader::new("shard.gguf", data.clone());
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let k = key(100, 1000);
    slab.fetch(&k, &mut reader).unwrap();
    assert_eq!(reader.calls.len(), 1);
    let got = slab.fetch(&k, &mut reader).unwrap().to_vec();
    assert_eq!(got, data[100..1100]);
    assert_eq!(reader.calls.len(), 1, "hit must not re-read");
    assert_eq!(slab.hits(), 1);
    assert_eq!(slab.misses(), 1);
    assert!((slab.hit_rate() - 0.5).abs() < 1e-12);
    assert_eq!(slab.get(&k).unwrap(), &data[100..1100]);
}

// -------------------------------------------------------- promotion/evict

#[test]
fn promotion_and_lfu_eviction_deterministic() {
    // one 16 KiB block == exactly four 4096-B slots
    let data = pattern(65536, 42);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let a = key(0, 4096);
    let b = key(4096, 4096);
    let c = key(8192, 4096);
    let d = key(12288, 4096);
    for k in [&a, &b, &c, &d] {
        slab.fetch(k, &mut reader).unwrap();
    }
    // a: freq 1 (load) + 2 hits = 3 -> promotes
    slab.fetch(&a, &mut reader).unwrap();
    slab.fetch(&a, &mut reader).unwrap();
    assert_eq!(slab.tier(&a), Some(Tier::Hot));
    // c: same -> promotes
    slab.fetch(&c, &mut reader).unwrap();
    slab.fetch(&c, &mut reader).unwrap();
    assert_eq!(slab.promotions(), 2);
    assert_eq!(slab.freq(&a), Some(3));
    // slab full: loading e evicts the warm, least-frequent, oldest-K entry = b
    let e = key(16384, 4096);
    slab.fetch(&e, &mut reader).unwrap();
    assert!(!slab.contains(&b));
    assert!(slab.contains(&a) && slab.contains(&c) && slab.contains(&d) && slab.contains(&e));
    assert_eq!(slab.evictions(), 1);
    // d is the only remaining warm entry (freq 1) -> next load evicts d
    let f = key(20480, 4096);
    slab.fetch(&f, &mut reader).unwrap();
    assert!(!slab.contains(&d));
    assert_eq!(slab.evictions(), 2);
    assert_eq!(slab.len(), 4);
}

#[test]
fn lfu_beats_recency() {
    // q is the MOST RECENT access but has the LOWEST freq (2 vs 4 for
    // p/r/s). LFU evicts q; a pure LRU would evict p (oldest last access).
    let data = pattern(65536, 99);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let p = key(0, 4096);
    let q = key(4096, 4096);
    let r = key(8192, 4096);
    let s = key(12288, 4096);
    for k in [&p, &q, &r, &s] {
        slab.fetch(k, &mut reader).unwrap();
    }
    for _ in 0..3 {
        slab.fetch(&p, &mut reader).unwrap();
    }
    for _ in 0..3 {
        slab.fetch(&r, &mut reader).unwrap();
    }
    for _ in 0..3 {
        slab.fetch(&s, &mut reader).unwrap();
    }
    slab.fetch(&q, &mut reader).unwrap(); // freq 2, most recent
    assert_eq!(slab.freq(&q), Some(2));
    assert_eq!(slab.freq(&p), Some(4));
    let v = key(16384, 4096);
    slab.fetch(&v, &mut reader).unwrap();
    assert!(
        slab.contains(&p),
        "LFU keeps freq-4 p despite older recency"
    );
    assert!(!slab.contains(&q), "lowest-freq q evicts despite recency");
}

#[test]
fn pinned_entries_never_evict_and_cache_full_errors() {
    let data = pattern(65536, 5);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let ks: Vec<SlabKey> = (0..4u64).map(|i| key(i * 4096, 4096)).collect();
    for k in &ks {
        slab.fetch(k, &mut reader).unwrap();
    }
    for k in &ks {
        assert!(slab.pin(k));
    }
    let before = slab.allocated_bytes();
    let extra = key(16384, 4096);
    assert!(matches!(
        slab.fetch(&extra, &mut reader),
        Err(SlabError::CacheFull { .. })
    ));
    assert_eq!(
        slab.allocated_bytes(),
        before,
        "failed fetch must not allocate"
    );
    assert!(ks.iter().all(|k| slab.contains(k)));
    assert!(slab.unpin(&ks[0]));
    slab.fetch(&extra, &mut reader).unwrap();
    assert!(!slab.contains(&ks[0]));
}

#[test]
fn capacity_never_exceeded_under_churn() {
    let data = pattern(1 << 20, 2026);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(48 * 1024, 16 * 1024);
    for i in 0..40u64 {
        let k = key(i * 4096, 4096);
        slab.fetch(&k, &mut reader).unwrap();
        assert!(slab.allocated_bytes() <= slab.capacity_bytes());
        assert!(slab.len() <= 12, "48 KiB / 4096 B slots");
    }
    // exactly three blocks committed, never a fourth
    assert_eq!(slab.allocated_bytes(), 48 * 1024);
}

#[test]
fn entry_larger_than_block_rejected() {
    let data = pattern(65536, 3);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let big = key(0, 20000);
    assert!(matches!(
        slab.fetch(&big, &mut reader),
        Err(SlabError::TooLarge { .. })
    ));
    assert!(slab.is_empty());
    assert_eq!(
        slab.allocated_bytes(),
        0,
        "rejected entry must not allocate"
    );
}

#[test]
fn decay_halves_frequencies() {
    let data = pattern(8192, 11);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = Slab::new(SlabConfig {
        capacity_bytes: 16 * 1024,
        block_bytes: 16 * 1024,
        qd: 8,
        decay_interval: 4,
        lru_k: 2,
        promote_at: 100, // decay observed, not promotion
    })
    .unwrap();
    let a = key(0, 4096);
    slab.fetch(&a, &mut reader).unwrap(); // access 1, freq 1
    slab.fetch(&a, &mut reader).unwrap(); // 2, freq 2
    slab.fetch(&a, &mut reader).unwrap(); // 3, freq 3
    slab.fetch(&a, &mut reader).unwrap(); // 4, freq 4 -> decay halves -> 2
    assert_eq!(slab.freq(&a), Some(2));
}

// ------------------------------------------------------------------ batch

#[test]
fn fetch_batch_serves_all_keys_in_order() {
    let data = pattern(65536, 1234);
    let mut reader = MemReader::new("shard.gguf", data.clone());
    let mut slab = small_slab(64 * 1024, 32 * 1024);
    let keys: Vec<SlabKey> = (0..8u64).map(|i| key(i * 4096 + 160, 3000)).collect();
    let mut seen: Vec<Vec<u8>> = Vec::new();
    slab.fetch_batch_with(&keys, &mut reader, |ks, slices| {
        assert_eq!(ks.len(), slices.len());
        for (k, s) in ks.iter().zip(slices.iter()) {
            assert_eq!(s.len() as u64, k.len);
            seen.push(s.to_vec());
        }
    })
    .unwrap();
    for (k, got) in keys.iter().zip(&seen) {
        assert_eq!(
            got,
            &data[k.offset as usize..k.offset as usize + k.len as usize]
        );
        assert_eq!(
            slab.slot_base_addr(k).unwrap() % ALIGNMENT,
            0,
            "batch slot base aligned"
        );
    }
    assert_eq!(slab.misses(), 8);
    assert_eq!(slab.loads(), 8);
    // second batch: all hits, no reader calls
    let calls = reader.calls.len();
    slab.fetch_batch(&keys, &mut reader).unwrap();
    assert_eq!(reader.calls.len(), calls);
    assert_eq!(slab.hits(), 8);
}

#[test]
fn fetch_batch_rejects_duplicates_and_zero_len() {
    let data = pattern(8192, 1);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let k = key(0, 4096);
    assert!(slab.fetch_batch(&[k.clone(), k], &mut reader).is_err());
    assert!(slab.fetch(&key(0, 0), &mut reader).is_err());
}

// --------------------------------------------------------------- prefetch

#[test]
fn queue_prefetch_is_io_free_then_drains() {
    let data = pattern(65536, 77);
    let mut reader = MemReader::new("shard.gguf", data);
    let mut slab = small_slab(64 * 1024, 32 * 1024);
    let keys: Vec<SlabKey> = (0..4u64).map(|i| key(i * 4096 + 17, 2000)).collect();
    slab.queue_prefetch(&keys);
    assert_eq!(reader.calls.len(), 0, "queueing must not read");
    assert!(slab.is_empty());
    let loaded = slab.drain_prefetch(&mut reader, 1).unwrap(); // qd 8 >= 4
    assert_eq!(loaded, 4);
    assert!(keys.iter().all(|k| slab.contains(k)));
    assert_eq!(slab.stats().prefetch_loads, 4);
    assert_eq!(slab.misses(), 0, "prefetch loads are not fetch misses");
    // now a fetch is a hit
    slab.fetch(&keys[0], &mut reader).unwrap();
    assert_eq!(slab.hits(), 1);
    // immediate prefetch of a resident key loads nothing
    assert_eq!(slab.prefetch(&keys, &mut reader).unwrap(), 0);
}

#[test]
fn insert_prefetched_evicts_lfu_not_pinned_and_serves_exact_bytes() {
    let data = pattern(65536, 31337);
    let mut reader = MemReader::new("shard.gguf", data.clone());
    // one 16 KiB block == exactly four 4096-B slots; fill it, pin one
    // entry, then a prefetch insert evicts an unpinned LFU victim —
    // never the pinned entry, never wrong bytes.
    let mut slab = small_slab(16 * 1024, 16 * 1024);
    let ks: Vec<SlabKey> = (0..4u64).map(|i| key(i * 4096 + 37, 4000)).collect();
    for k in &ks {
        slab.fetch(k, &mut reader).unwrap();
    }
    assert!(slab.pin(&ks[0]));
    let extra = key(16384 + 37, 4000);
    assert!(slab.insert_prefetched(
        &extra,
        &data[extra.offset as usize..extra.offset as usize + extra.len as usize]
    ));
    assert!(slab.contains(&extra), "prefetch insert landed");
    assert!(slab.contains(&ks[0]), "pinned entry must never evict");
    assert_eq!(
        slab.get(&extra).unwrap(),
        &data[extra.offset as usize..extra.offset as usize + extra.len as usize]
    );
    // wrong-length bytes rejected; resident key is a no-op
    assert!(!slab.insert_prefetched(&extra, &data[..100]));
    assert!(!slab.insert_prefetched(
        &ks[0],
        &data[ks[0].offset as usize..ks[0].offset as usize + 4000]
    ));
    // room available: insert lands, counts as prefetch_load (not a miss)
    let mut slab2 = small_slab(64 * 1024, 16 * 1024);
    let k = key(192, 5000);
    assert!(slab2.insert_prefetched(
        &k,
        &data[k.offset as usize..k.offset as usize + k.len as usize]
    ));
    assert_eq!(
        slab2.get(&k).unwrap(),
        &data[k.offset as usize..k.offset as usize + k.len as usize]
    );
    assert_eq!(slab2.stats().prefetch_loads, 1);
    assert_eq!(slab2.misses(), 0);
    assert_eq!(slab2.hits(), 0);
}

#[test]
fn invalid_configs_rejected() {
    assert!(Slab::new(SlabConfig {
        capacity_bytes: 1024,
        ..SlabConfig::default()
    })
    .is_err());
    assert!(Slab::new(SlabConfig {
        qd: 0,
        ..SlabConfig::default()
    })
    .is_err());
    // default: 32 GiB capacity, fresh slab commits nothing
    let slab = Slab::new(SlabConfig::default()).unwrap();
    assert_eq!(slab.capacity_bytes(), 32 << 30);
    assert_eq!(slab.allocated_bytes(), 0);
}

// ------------------------------------------------------- Direct I/O (gated)

#[cfg(windows)]
#[test]
fn direct_io_batch_matches_buffered_bytes() {
    if !beast_ffi::available() {
        eprintln!("SKIP: native Direct I/O lib not built");
        return;
    }
    use beast_native::slab::DirectIoReader;
    use std::collections::BTreeMap;
    // 8 MiB temp shard, deterministic pattern, synced to disk.
    let path = std::env::temp_dir().join(format!(
        "beast_slab_direct_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ));
    let data = pattern(8 * 1024 * 1024, 0x00D1_2EC7);
    {
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
    }
    // 8 x 8192-B aligned supersets fit one 64 KiB block (256 KiB cap).
    let mut slab = small_slab(256 * 1024, 64 * 1024);
    let keys: Vec<SlabKey> = (0..8u64)
        .map(|i| SlabKey::new(path.to_str().unwrap(), i * 8192 + 137, 5000))
        .collect();
    {
        let mut handles: BTreeMap<String, beast_ffi::DirectIoFile> = BTreeMap::new();
        let mut reader = DirectIoReader::new(std::env::temp_dir(), &mut handles, 8);
        // shard field must be the file NAME (handle lookup joins dir+name)
        let keys: Vec<SlabKey> = keys
            .iter()
            .map(|k| SlabKey::new(path.file_name().unwrap().to_str().unwrap(), k.offset, k.len))
            .collect();
        slab.fetch_batch_with(&keys, &mut reader, |ks, slices| {
            for (k, s) in ks.iter().zip(slices.iter()) {
                assert_eq!(
                    &s[..],
                    &data[k.offset as usize..k.offset as usize + k.len as usize],
                    "direct batch job offset {}",
                    k.offset
                );
            }
        })
        .unwrap();
        for k in &keys {
            assert_eq!(slab.slot_base_addr(k).unwrap() % ALIGNMENT, 0);
        }
        // A second fetch of one key is a warm hit (no reader call needed).
        let got = slab.fetch(&keys[0], &mut reader).unwrap().to_vec();
        assert_eq!(
            got,
            data[keys[0].offset as usize..keys[0].offset as usize + keys[0].len as usize]
        );
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn slab_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Slab>();
}
