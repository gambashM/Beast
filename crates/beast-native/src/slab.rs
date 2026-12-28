//! N3-2 Step 3: the 4 KiB-aligned, frequency-weighted (LFU/LRU-K) routed-
//! expert slab — an in-RAM cache of per-expert weight slices backed by
//! Direct I/O (`FILE_FLAG_NO_BUFFERING`, overlapped, QD8).
//!
//! STANDALONE (no engine wiring in this step). The E2E phase consumes the
//! contract below: `fetch` (blocking, returns the slot's bytes),
//! `fetch_batch_with` (blocking batch + callback), `queue_prefetch` /
//! `prefetch` / `drain_prefetch` (prefetch hooks), and the `stats` /
//! counter getters. Kernels read from the returned slice; the slab only
//! guarantees that every byte served is the shard's byte.
//!
//! ## Slot layout
//! A key is one per-expert weight slice: `(shard, offset, len)` — the
//! tensor table stores whole `*_exps` tensors (384 experts packed
//! contiguously); the E2E wiring computes `offset = tensor.offset +
//! expert_index * (tensor.nbytes / 384)`. Slot capacity is the aligned
//! SUPERSET `align_up(head + len, 4096)` where `head = offset % 4096`
//! (expert offsets are almost never 4 KiB-aligned). The Direct I/O read
//! lands in the slot base (4 KiB-aligned); the served slice is
//! `slot[head..head + len]`. The `head` prefix and the `< 4096` tail
//! padding are discarded — never copied. No staging buffer is involved
//! on the zero-copy path (see `DirectIoReader`).
//!
//! ## Allocation (safe block carving — no `unsafe`)
//! Slots live inside lazily allocated `Vec<u8>` blocks (`block_bytes`,
//! 16 MiB by default). A block's first slot starts at the first offset
//! that makes `block_base + offset` 4 KiB-aligned (<= 4095 B pad per
//! block); later slots are `align_up`'d from the previous slot's end.
//! Blocks are allocated only on demand, so a fresh slab commits 0 bytes
//! and a 32 GiB capacity commits only what has actually been fetched.
//! `allocated_bytes` never exceeds `capacity_bytes`: a new block is
//! allocated only while it fits; otherwise victims are evicted first.
//! Entries larger than a whole block are rejected (`TooLarge`).
//!
//! ## 3-tier model
//! - **Cold**: not resident (NVMe only).
//! - **Warm**: resident, LFU-managed, evictable.
//! - **Hot**: resident and repeatedly accessed (`freq >= promote_at`);
//!   evicted only after every warm entry, and demoted back to warm when
//!   decay drops `freq` below `promote_at`. `pin`/`unpin` add a manual,
//!   never-evicted hot state (active-session experts). If every entry is
//!   pinned and no room remains, `fetch` fails with `CacheFull` rather
//!   than ever evicting a pinned entry or exceeding the cap.
//!
//! ## Promotion / eviction
//! Hits increment `freq` and append the access tick to a K-entry
//! history (K = `lru_k`, default 2). Eviction picks the lowest `freq`;
//! ties go to the entry whose K-th most recent access is oldest (LRU-K).
//! Every `decay_interval` accesses, all freqs are halved (old bursts age
//! out). This is LFU with an LRU-K tie-break, not FIFO/LRU.
//!
//! ## QD8 batching
//! `fetch_batch_with` allocates all miss slots first, then fills them
//! block-by-block through `SlabReader::read_superset_batch`, which
//! groups by shard and issues Direct I/O in chunks of `qd` (8). The C
//! layer (`beast_io_read_batch_direct`) keeps up to `qd` overlapped
//! reads in flight with a rolling reap/resubmit window.
//!
//! ## Threading
//! `Slab` is single-owner: every method takes `&mut self` (like
//! `DirectIoFile`, which is `Send` but not `Sync`). Multi-threaded
//! callers wrap it in `Arc<Mutex<Slab>>` — the mutex serializes fills,
//! but QD8 pipelining inside one batch is preserved. `fetch` returns a
//! borrow tied to the `&mut self` call, so kernels must run inside the
//! call (or via `fetch_batch_with`'s callback) while the borrow lives.
//!
//! ## Defaults
//! `--slab-gb` default 32 GiB on 64 GiB DDR5 (leaves OS/KV/dev headroom);
//! flag plumbing into the parity bin / engine config is E2E's job. This
//! module only exposes `SlabConfig::default()` with that capacity.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use thiserror::Error;

/// 4 KiB — Direct I/O alignment for offsets, lengths and slot bases.
pub const ALIGNMENT: usize = 4096;

/// Default slab capacity: 32 GiB (`--slab-gb` default; see module docs).
pub const DEFAULT_CAPACITY_BYTES: usize = 32 << 30;

#[derive(Debug, Error)]
pub enum SlabError {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("slab: invalid config: {0}")]
    InvalidConfig(String),
    #[error("slab: entry of {needed} B exceeds block size {block} B")]
    TooLarge { needed: usize, block: usize },
    #[error("slab: capacity {capacity} B exhausted and all residents are pinned")]
    CacheFull { capacity: usize },
    #[error("slab: {0}")]
    Msg(String),
}

/// Identity of one cached weight slice: a byte range inside one shard.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlabKey {
    pub shard: String,
    pub offset: u64,
    pub len: u64,
}

impl SlabKey {
    pub fn new(shard: impl Into<String>, offset: u64, len: u64) -> Self {
        Self {
            shard: shard.into(),
            offset,
            len,
        }
    }
}

pub fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

pub fn align_down(v: usize, a: usize) -> usize {
    v - (v % a)
}

/// Aligned superset of `[offset, offset + len)`: the 4 KiB-aligned file
/// offset to read from, the head slack before the tensor bytes, and the
/// 4 KiB-multiple length covering `head + len`.
pub fn superset(offset: u64, len: u64) -> (u64, u64, u64) {
    let head = offset % ALIGNMENT as u64;
    let aligned_off = offset - head;
    let aligned_len = if len == 0 {
        0
    } else {
        ((head + len).div_ceil(ALIGNMENT as u64)) * ALIGNMENT as u64
    };
    (aligned_off, head, aligned_len)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Warm,
    Hot,
}

#[derive(Debug, Clone)]
pub struct SlabConfig {
    /// Hard cap on committed block bytes (never exceeded).
    pub capacity_bytes: usize,
    /// Lazy block size carved into slots.
    pub block_bytes: usize,
    /// Queue depth for batched Direct I/O fills.
    pub qd: usize,
    /// Halve all freqs every this many accesses (0 = never).
    pub decay_interval: u64,
    /// LRU-K tie-break depth.
    pub lru_k: usize,
    /// Hits (cumulative freq) at which a warm entry promotes to hot.
    pub promote_at: u64,
}

impl Default for SlabConfig {
    fn default() -> Self {
        Self {
            capacity_bytes: DEFAULT_CAPACITY_BYTES,
            block_bytes: 16 << 20,
            qd: 8,
            decay_interval: 1024,
            lru_k: 2,
            promote_at: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlabStats {
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub prefetch_loads: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub bytes_loaded: u64,
    pub allocated_bytes: usize,
    pub resident_entries: usize,
    pub resident_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Fetch,
    Prefetch,
}

struct Entry {
    key: SlabKey,
    block: usize,
    offset: usize,
    capacity: usize,
    head: usize,
    freq: u64,
    /// Last up-to-`lru_k` access ticks, oldest first.
    history: VecDeque<u64>,
    tier: Tier,
    pinned: bool,
}

struct Block {
    data: Vec<u8>,
    /// Next uncarved offset (free slots live in `free`).
    used: usize,
    /// End of the logical slot space: `base + size` (slots never go past
    /// it). The backing Vec is `size + ALIGNMENT` long; the up-to-4095 B
    /// alignment reserve at the head is not counted in `allocated_bytes`
    /// (the cap applies to logical slot space, and the reserve is
    /// bounded by one page per block).
    usable_end: usize,
    free: Vec<(usize, usize)>, // (offset, capacity)
}

impl Block {
    fn new(size: usize) -> Self {
        // Over-allocate one page so a 4 KiB-aligned base always exists
        // inside the block, whatever the allocator handed back.
        let data = vec![0u8; size + ALIGNMENT];
        let base = align_up(data.as_ptr() as usize, ALIGNMENT) - data.as_ptr() as usize;
        Self {
            data,
            used: base,
            usable_end: base + size,
            free: Vec::new(),
        }
    }
}

pub struct Slab {
    cfg: SlabConfig,
    blocks: Vec<Block>,
    entries: HashMap<SlabKey, Entry>,
    tick: u64,
    access_count: u64,
    allocated: usize,
    stats: SlabStats,
    pending: VecDeque<SlabKey>,
}

impl Slab {
    pub fn new(mut cfg: SlabConfig) -> Result<Self, SlabError> {
        if cfg.capacity_bytes < ALIGNMENT {
            return Err(SlabError::InvalidConfig(format!(
                "capacity_bytes {} < {ALIGNMENT}",
                cfg.capacity_bytes
            )));
        }
        if cfg.block_bytes < ALIGNMENT {
            return Err(SlabError::InvalidConfig(format!(
                "block_bytes {} < {ALIGNMENT}",
                cfg.block_bytes
            )));
        }
        if cfg.qd == 0 {
            return Err(SlabError::InvalidConfig("qd == 0".into()));
        }
        if cfg.lru_k == 0 {
            return Err(SlabError::InvalidConfig("lru_k == 0".into()));
        }
        if cfg.promote_at == 0 {
            return Err(SlabError::InvalidConfig("promote_at == 0".into()));
        }
        cfg.capacity_bytes = align_down(cfg.capacity_bytes, ALIGNMENT);
        if cfg.capacity_bytes == 0 {
            return Err(SlabError::InvalidConfig(
                "capacity_bytes rounds to 0".into(),
            ));
        }
        cfg.block_bytes = align_down(cfg.block_bytes.min(cfg.capacity_bytes), ALIGNMENT);
        if cfg.block_bytes == 0 {
            return Err(SlabError::InvalidConfig("block_bytes rounds to 0".into()));
        }
        Ok(Self {
            cfg,
            blocks: Vec::new(),
            entries: HashMap::new(),
            tick: 0,
            access_count: 0,
            allocated: 0,
            stats: SlabStats::default(),
            pending: VecDeque::new(),
        })
    }

    pub fn config(&self) -> &SlabConfig {
        &self.cfg
    }
    pub fn capacity_bytes(&self) -> usize {
        self.cfg.capacity_bytes
    }
    pub fn block_bytes(&self) -> usize {
        self.cfg.block_bytes
    }
    pub fn allocated_bytes(&self) -> usize {
        self.allocated
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn stats(&self) -> SlabStats {
        SlabStats {
            hits: self.stats.hits,
            misses: self.stats.misses,
            loads: self.stats.loads,
            prefetch_loads: self.stats.prefetch_loads,
            promotions: self.stats.promotions,
            evictions: self.stats.evictions,
            bytes_loaded: self.stats.bytes_loaded,
            allocated_bytes: self.allocated,
            resident_entries: self.entries.len(),
            resident_bytes: self.entries.values().map(|e| e.capacity).sum(),
        }
    }
    pub fn hits(&self) -> u64 {
        self.stats.hits
    }
    pub fn misses(&self) -> u64 {
        self.stats.misses
    }
    pub fn loads(&self) -> u64 {
        self.stats.loads
    }
    pub fn promotions(&self) -> u64 {
        self.stats.promotions
    }
    pub fn evictions(&self) -> u64 {
        self.stats.evictions
    }
    pub fn hit_rate(&self) -> f64 {
        let d = self.stats.hits + self.stats.misses;
        if d == 0 {
            0.0
        } else {
            self.stats.hits as f64 / d as f64
        }
    }
    pub fn contains(&self, key: &SlabKey) -> bool {
        self.entries.contains_key(key)
    }
    /// Peek at a resident slice without touching counters/promotion.
    pub fn get(&self, key: &SlabKey) -> Option<&[u8]> {
        let e = self.entries.get(key)?;
        let b = &self.blocks[e.block];
        Some(&b.data[e.offset + e.head..e.offset + e.head + key.len as usize])
    }
    pub fn freq(&self, key: &SlabKey) -> Option<u64> {
        self.entries.get(key).map(|e| e.freq)
    }
    pub fn tier(&self, key: &SlabKey) -> Option<Tier> {
        self.entries.get(key).map(|e| e.tier)
    }
    /// Absolute address of the slot's (aligned) base — alignment test hook.
    pub fn slot_base_addr(&self, key: &SlabKey) -> Option<usize> {
        let e = self.entries.get(key)?;
        Some(self.blocks[e.block].data.as_ptr() as usize + e.offset)
    }

    pub fn pin(&mut self, key: &SlabKey) -> bool {
        if let Some(e) = self.entries.get_mut(key) {
            e.pinned = true;
            e.tier = Tier::Hot;
            true
        } else {
            false
        }
    }
    pub fn unpin(&mut self, key: &SlabKey) -> bool {
        if let Some(e) = self.entries.get_mut(key) {
            e.pinned = false;
            e.tier = Tier::Warm;
            true
        } else {
            false
        }
    }

    /// Blocking fetch: hit -> slot bytes; miss -> QD fill into a fresh
    /// slot, then the slot bytes. The returned borrow lives for the
    /// caller's `&mut self` borrow.
    pub fn fetch<R: SlabReader>(
        &mut self,
        key: &SlabKey,
        reader: &mut R,
    ) -> Result<&mut [u8], SlabError> {
        if key.len == 0 {
            return Err(SlabError::Msg("fetch: zero-length key".into()));
        }
        // Hit path (record access first, then return the slice).
        if self.entries.contains_key(key) {
            self.record_access(key);
            self.stats.hits += 1;
            return Ok(self.served_slice(key));
        }
        // Miss path: allocate, fill into the slot itself, insert.
        self.stats.misses += 1;
        let (_aligned_off, head, aligned_len) = superset(key.offset, key.len);
        let (block, offset) = self.allocate(aligned_len as usize, &HashSet::new())?;
        {
            let slot = &mut self.blocks[block].data[offset..offset + aligned_len as usize];
            reader.read_superset(key, slot)?;
        }
        self.insert_entry(key, block, offset, aligned_len as usize, head as usize);
        self.stats.loads += 1;
        self.stats.bytes_loaded += key.len;
        Ok(self.served_slice(key))
    }

    /// Blocking batch fetch. `keys` must be distinct. All miss slots are
    /// allocated first (hit entries in this batch are protected from
    /// eviction), then filled via `read_superset_batch` (shard-grouped,
    /// QD-chunked), then the callback runs with one `&mut [u8]` per key
    /// in input order. On any fill error all newly allocated slots are
    /// freed and no entry is inserted.
    pub fn fetch_batch_with<R, F, Ret>(
        &mut self,
        keys: &[SlabKey],
        reader: &mut R,
        f: F,
    ) -> Result<Ret, SlabError>
    where
        R: SlabReader,
        F: FnOnce(&[SlabKey], &mut [&mut [u8]]) -> Ret,
    {
        self.resolve(keys, reader, Mode::Fetch, f)
    }

    /// Load-only batch (no callback): hit accounting as in `fetch`.
    pub fn fetch_batch<R: SlabReader>(
        &mut self,
        keys: &[SlabKey],
        reader: &mut R,
    ) -> Result<(), SlabError> {
        self.fetch_batch_with(keys, reader, |_, _| ())
    }

    /// Non-blocking prefetch hook: enqueue keys only (no I/O).
    pub fn queue_prefetch(&mut self, keys: &[SlabKey]) {
        self.pending.extend(keys.iter().cloned());
    }

    /// Immediate prefetch: batch-load every miss (QD chunks), return the
    /// number newly resident. Resident keys are left untouched (no hit
    /// accounting); loads count as `prefetch_loads`, not `misses`.
    pub fn prefetch<R: SlabReader>(
        &mut self,
        keys: &[SlabKey],
        reader: &mut R,
    ) -> Result<usize, SlabError> {
        let before = self.stats.prefetch_loads;
        self.resolve(keys, reader, Mode::Prefetch, |_, _| ())?;
        Ok((self.stats.prefetch_loads - before) as usize)
    }

    /// Drain up to `max_batches` QD-sized groups from the prefetch queue.
    /// Returns the number of keys newly loaded.
    pub fn drain_prefetch<R: SlabReader>(
        &mut self,
        reader: &mut R,
        max_batches: usize,
    ) -> Result<usize, SlabError> {
        let take = max_batches.saturating_mul(self.cfg.qd);
        if take == 0 || self.pending.is_empty() {
            return Ok(0);
        }
        let keys: Vec<SlabKey> = self.pending.drain(..take.min(self.pending.len())).collect();
        self.prefetch(&keys, reader)
    }

    // ------------------------------------------------------------------
    // internals
    // ------------------------------------------------------------------

    fn served_slice(&mut self, key: &SlabKey) -> &mut [u8] {
        let e = self.entries.get(key).expect("entry present");
        let (block, offset, head, len) = (e.block, e.offset, e.head, key.len as usize);
        &mut self.blocks[block].data[offset + head..offset + head + len]
    }

    fn insert_entry(
        &mut self,
        key: &SlabKey,
        block: usize,
        offset: usize,
        capacity: usize,
        head: usize,
    ) {
        self.tick += 1;
        self.access_count += 1;
        let tick = self.tick;
        self.entries.insert(
            key.clone(),
            Entry {
                key: key.clone(),
                block,
                offset,
                capacity,
                head,
                freq: 1,
                history: VecDeque::from([tick]),
                tier: Tier::Warm,
                pinned: false,
            },
        );
        self.maybe_decay();
    }

    fn record_access(&mut self, key: &SlabKey) {
        self.tick += 1;
        self.access_count += 1;
        let tick = self.tick;
        let lru_k = self.cfg.lru_k;
        let promote_at = self.cfg.promote_at;
        if let Some(e) = self.entries.get_mut(key) {
            e.freq += 1;
            e.history.push_back(tick);
            while e.history.len() > lru_k {
                e.history.pop_front();
            }
            if e.tier == Tier::Warm && e.freq >= promote_at {
                e.tier = Tier::Hot;
                self.stats.promotions += 1;
            }
        }
        self.maybe_decay();
    }

    fn maybe_decay(&mut self) {
        let iv = self.cfg.decay_interval;
        if iv > 0 && self.access_count.is_multiple_of(iv) {
            for e in self.entries.values_mut() {
                e.freq >>= 1;
            }
        }
    }

    fn resolve<R, F, Ret>(
        &mut self,
        keys: &[SlabKey],
        reader: &mut R,
        mode: Mode,
        f: F,
    ) -> Result<Ret, SlabError>
    where
        R: SlabReader,
        F: FnOnce(&[SlabKey], &mut [&mut [u8]]) -> Ret,
    {
        if keys.is_empty() {
            let mut v: Vec<&mut [u8]> = Vec::new();
            return Ok(f(keys, &mut v));
        }
        let mut seen = HashSet::new();
        for k in keys {
            if k.len == 0 {
                return Err(SlabError::Msg("batch: zero-length key".into()));
            }
            if !seen.insert(k.clone()) {
                return Err(SlabError::Msg("batch: duplicate key".into()));
            }
        }
        let misses: Vec<SlabKey> = keys
            .iter()
            .filter(|k| !self.entries.contains_key(*k))
            .cloned()
            .collect();
        let protected: HashSet<SlabKey> = keys
            .iter()
            .filter(|k| self.entries.contains_key(*k))
            .cloned()
            .collect();

        // Allocate every miss slot first (evicting only non-protected).
        let mut allocs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(misses.len());
        for k in &misses {
            let (_, head, aligned_len) = superset(k.offset, k.len);
            match self.allocate(aligned_len as usize, &protected) {
                Ok((block, offset)) => {
                    allocs.push((block, offset, aligned_len as usize, head as usize))
                }
                Err(e) => {
                    for &(block, offset, cap, _) in &allocs {
                        self.free_slot(block, offset, cap);
                    }
                    return Err(e);
                }
            }
        }
        // Fill block-by-block through the batch reader. On failure, free
        // every allocated slot and insert nothing. Group by block,
        // preserving miss order within a block.
        let mut by_block: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (ai, &(block, _, _, _)) in allocs.iter().enumerate() {
            by_block.entry(block).or_default().push(ai);
        }
        let mut ok = true;
        for (block, idxs) in &by_block {
            let mut jobs: Vec<(&SlabKey, &mut [u8])> = Vec::with_capacity(idxs.len());
            // Carve disjoint sub-slices out of this block's data.
            {
                let data: &mut [u8] = &mut self.blocks[*block].data;
                let mut rest: &mut [u8] = data;
                let mut consumed = 0usize;
                let mut sorted: Vec<usize> = idxs.clone();
                sorted.sort_by_key(|&ai| allocs[ai].1);
                for ai in sorted {
                    let (_, off, cap, _) = allocs[ai];
                    let (_, after) = rest.split_at_mut(off - consumed);
                    let (chunk, tail) = after.split_at_mut(cap);
                    consumed = off + cap;
                    rest = tail;
                    jobs.push((&misses[ai], chunk));
                }
            }
            if reader.read_superset_batch(&mut jobs).is_err() {
                ok = false;
                break;
            }
        }
        if !ok {
            for &(block, offset, cap, _) in &allocs {
                self.free_slot(block, offset, cap);
            }
            return Err(SlabError::Msg("batch fill failed".into()));
        }
        // Insert all misses, then account for hits (only on success).
        for (ai, (block, offset, cap, head)) in allocs.into_iter().enumerate() {
            self.insert_entry(&misses[ai], block, offset, cap, head);
        }
        match mode {
            Mode::Fetch => {
                for k in keys {
                    if protected.contains(k) {
                        self.record_access(k);
                        self.stats.hits += 1;
                    }
                }
                self.stats.misses += misses.len() as u64;
                self.stats.loads += misses.len() as u64;
                self.stats.bytes_loaded += misses.iter().map(|k| k.len).sum::<u64>();
            }
            Mode::Prefetch => {
                self.stats.prefetch_loads += misses.len() as u64;
                self.stats.bytes_loaded += misses.iter().map(|k| k.len).sum::<u64>();
            }
        }
        // Hand out one served slice per input key, in input order. A
        // single `iter_mut` pass over the blocks gives disjoint borrows
        // (the borrow checker cannot prove that per-block re-borrows
        // into a results Vec are disjoint).
        let mut want: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(keys.len());
        // (block, offset, head, len, input index)
        for (i, k) in keys.iter().enumerate() {
            let e = self.entries.get(k).expect("entry present");
            want.push((e.block, e.offset, e.head, k.len as usize, i));
        }
        let mut pairs: Vec<(usize, &mut [u8])> = Vec::with_capacity(keys.len());
        for (bi, block) in self.blocks.iter_mut().enumerate() {
            let mut mine: Vec<(usize, usize, usize, usize, usize)> =
                want.iter().copied().filter(|w| w.0 == bi).collect();
            if mine.is_empty() {
                continue;
            }
            mine.sort_by_key(|w| w.1);
            let mut rest: &mut [u8] = &mut block.data;
            let mut consumed = 0usize;
            for (_, off, head, len, i) in mine {
                let (_, after) = rest.split_at_mut(off - consumed);
                let (_, after) = after.split_at_mut(head);
                let (served, tail) = after.split_at_mut(len);
                consumed = off + head + len;
                rest = tail;
                pairs.push((i, served));
            }
        }
        pairs.sort_by_key(|p| p.0);
        let mut out: Vec<&mut [u8]> = pairs.into_iter().map(|(_, s)| s).collect();
        debug_assert_eq!(out.len(), keys.len());
        Ok(f(keys, &mut out))
    }

    /// Allocate a slot WITHOUT evicting anything: free-list first fit,
    /// then carve from a block top, then a new lazy block under the cap.
    /// `None` when no such room exists (prefetch inserts must never
    /// evict resident/pinned entries — see `insert_prefetched`).
    fn allocate_no_evict(&mut self, needed: usize) -> Option<(usize, usize)> {
        if needed > self.cfg.block_bytes {
            return None;
        }
        loop {
            for (bi, b) in self.blocks.iter_mut().enumerate() {
                if let Some(pos) = b.free.iter().position(|&(_, cap)| cap >= needed) {
                    let (off, cap) = b.free.remove(pos);
                    if cap - needed >= ALIGNMENT {
                        b.free.push((off + needed, cap - needed));
                    }
                    return Some((bi, off));
                }
            }
            for (bi, b) in self.blocks.iter_mut().enumerate() {
                let pad =
                    (ALIGNMENT - ((b.data.as_ptr() as usize + b.used) % ALIGNMENT)) % ALIGNMENT;
                let off = b.used + pad;
                if off + needed <= b.usable_end {
                    b.used = off + needed;
                    return Some((bi, off));
                }
            }
            if self.allocated + self.cfg.block_bytes <= self.cfg.capacity_bytes {
                self.blocks.push(Block::new(self.cfg.block_bytes));
                self.allocated += self.cfg.block_bytes;
                continue;
            }
            return None;
        }
    }

    /// Insert bytes already loaded out-of-band (async prefetch worker)
    /// into a fresh slot. Lossless by construction: resident keys are a
    /// no-op, wrong-length bytes are rejected, and the bytes served
    /// are exactly the shard bytes the worker read. Allocation may
    /// evict LFU warm/hot entries via the normal `allocate` path —
    /// `evict_one` never evicts pinned entries — but a misprediction
    /// can never change bytes or routing. (A no-evict variant starved
    /// on a full 32 GiB slab: staged entries never landed and every
    /// fetch missed.) Returns `false` only on allocation failure
    /// (all residents pinned / too large), in which case the caller
    /// falls through to `fetch_batch_with`. Success counts as
    /// `prefetch_loads` (not a fetch miss).
    pub fn insert_prefetched(&mut self, key: &SlabKey, bytes: &[u8]) -> bool {
        if key.len == 0 || bytes.len() as u64 != key.len || self.entries.contains_key(key) {
            return false;
        }
        let (_, head, aligned_len) = superset(key.offset, key.len);
        let Ok((block, offset)) = self.allocate(aligned_len as usize, &HashSet::new()) else {
            return false;
        };
        self.blocks[block].data[offset + head as usize..offset + head as usize + bytes.len()]
            .copy_from_slice(bytes);
        self.insert_entry(key, block, offset, aligned_len as usize, head as usize);
        self.stats.prefetch_loads += 1;
        self.stats.bytes_loaded += key.len;
        true
    }

    fn allocate(
        &mut self,
        needed: usize,
        protected: &HashSet<SlabKey>,
    ) -> Result<(usize, usize), SlabError> {
        if needed > self.cfg.block_bytes {
            return Err(SlabError::TooLarge {
                needed,
                block: self.cfg.block_bytes,
            });
        }
        loop {
            if let Some(slot) = self.allocate_no_evict(needed) {
                return Ok(slot);
            }
            if let Some(victim) = self.evict_one(protected) {
                let (block, offset, cap) = {
                    let e = self.entries.remove(&victim).expect("victim present");
                    (e.block, e.offset, e.capacity)
                };
                self.free_slot(block, offset, cap);
                self.stats.evictions += 1;
                continue;
            }
            return Err(SlabError::CacheFull {
                capacity: self.cfg.capacity_bytes,
            });
        }
    }

    fn evict_one(&mut self, protected: &HashSet<SlabKey>) -> Option<SlabKey> {
        // Demote stale hot entries before choosing a victim.
        let promote_at = self.cfg.promote_at;
        for e in self.entries.values_mut() {
            if e.tier == Tier::Hot && !e.pinned && e.freq < promote_at {
                e.tier = Tier::Warm;
            }
        }
        let pick = |tier: Tier| -> Option<SlabKey> {
            self.entries
                .values()
                .filter(|e| !e.pinned && !protected.contains(&e.key) && e.tier == tier)
                .min_by_key(|e| {
                    let kth = if e.history.len() == self.cfg.lru_k {
                        e.history.front().copied().unwrap_or(0)
                    } else {
                        0
                    };
                    (e.freq, kth, e.history.back().copied().unwrap_or(0))
                })
                .map(|e| e.key.clone())
        };
        pick(Tier::Warm).or_else(|| pick(Tier::Hot))
    }

    fn free_slot(&mut self, block: usize, offset: usize, capacity: usize) {
        let b = &mut self.blocks[block];
        b.free.push((offset, capacity));
        b.free.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(b.free.len());
        for (off, cap) in b.free.drain(..) {
            if let Some(last) = merged.last_mut() {
                if off <= last.0 + last.1 {
                    let end = (last.0 + last.1).max(off + cap);
                    last.1 = end - last.0;
                    continue;
                }
            }
            merged.push((off, cap));
        }
        b.free = merged;
    }
}

// ---------------------------------------------------------------------
// Reader seam
// ---------------------------------------------------------------------

/// Source of aligned-superset bytes for one miss. `dst` is the slab slot
/// itself: exactly `superset(key.offset, key.len).2` bytes, starting at
/// a 4 KiB-aligned address. The implementation must place the tensor
/// bytes at `dst[head..head + key.len]`; the rest is discarded.
pub trait SlabReader {
    fn read_superset(&mut self, key: &SlabKey, dst: &mut [u8]) -> Result<(), SlabError>;

    fn read_superset_batch(&mut self, jobs: &mut [(&SlabKey, &mut [u8])]) -> Result<(), SlabError> {
        for (k, d) in jobs.iter_mut() {
            self.read_superset(k, d)?;
        }
        Ok(())
    }
}

/// Direct I/O reader over per-shard `DirectIoFile` handles (opened
/// lazily). Zero-copy: the aligned superset is read straight into the
/// slab slot via `beast_io_read_batch_direct` (QD chunks). On any
/// direct-path failure the staged `read_batch` path re-reads into a
/// scratch Vec and copies only the needed `head + len` bytes into the
/// slot (the MacSeek slow-but-correct fallback).
pub struct DirectIoReader<'a> {
    dir: PathBuf,
    handles: &'a mut BTreeMap<String, beast_ffi::DirectIoFile>,
    qd: usize,
}

impl<'a> DirectIoReader<'a> {
    pub fn new(
        dir: impl Into<PathBuf>,
        handles: &'a mut BTreeMap<String, beast_ffi::DirectIoFile>,
        qd: usize,
    ) -> Self {
        Self {
            dir: dir.into(),
            handles,
            qd: qd.max(1),
        }
    }

    fn handle(&mut self, shard: &str) -> io::Result<&mut beast_ffi::DirectIoFile> {
        if !self.handles.contains_key(shard) {
            let f = beast_ffi::DirectIoFile::open(&self.dir.join(shard), self.qd as u32)?;
            self.handles.insert(shard.to_string(), f);
        }
        Ok(self.handles.get_mut(shard).expect("just inserted"))
    }

    /// Staged fallback for one superset job (into `dst[..head+len]`).
    fn staged(&mut self, key: &SlabKey, dst: &mut [u8]) -> Result<(), SlabError> {
        let (aligned_off, head, aligned_len) = superset(key.offset, key.len);
        let mut bufs = vec![vec![0u8; aligned_len as usize]];
        self.handle(&key.shard)?
            .read_batch(&[(aligned_off, aligned_len)], &mut bufs)?;
        let need = (head + key.len) as usize;
        dst[..need].copy_from_slice(&bufs[0][..need]);
        Ok(())
    }
}

impl<'a> SlabReader for DirectIoReader<'a> {
    fn read_superset(&mut self, key: &SlabKey, dst: &mut [u8]) -> Result<(), SlabError> {
        let (aligned_off, _head, aligned_len) = superset(key.offset, key.len);
        if dst.len() as u64 != aligned_len {
            return Err(SlabError::Msg(format!(
                "read_superset: dst len {} != aligned_len {aligned_len}",
                dst.len()
            )));
        }
        if self
            .handle(&key.shard)?
            .read_batch_direct(&[(aligned_off, aligned_len)], &mut [dst])
            .is_err()
        {
            return self.staged(key, dst);
        }
        Ok(())
    }

    fn read_superset_batch(&mut self, jobs: &mut [(&SlabKey, &mut [u8])]) -> Result<(), SlabError> {
        // Group by shard (first-seen order), then QD-chunk each group.
        let mut shards: Vec<String> = Vec::new();
        for (k, _) in jobs.iter() {
            if !shards.iter().any(|s| s == &k.shard) {
                shards.push(k.shard.clone());
            }
        }
        for shard in &shards {
            let mut group: Vec<((u64, u64), &mut [u8])> = Vec::new();
            for (k, d) in jobs.iter_mut() {
                if &k.shard == shard {
                    let (off, _head, len) = superset(k.offset, k.len);
                    group.push(((off, len), &mut *d));
                }
            }
            // Chunk by qd; each chunk: direct first, staged fallback.
            for chunk in group.chunks_mut(self.qd.max(1)) {
                let mut jobs_c: Vec<(u64, u64)> = Vec::with_capacity(chunk.len());
                let mut dsts: Vec<&mut [u8]> = Vec::with_capacity(chunk.len());
                for ((off, len), d) in chunk.iter_mut() {
                    jobs_c.push((*off, *len));
                    dsts.push(&mut **d);
                }
                if self
                    .handle(shard)?
                    .read_batch_direct(&jobs_c, &mut dsts)
                    .is_err()
                {
                    // Staged fallback for this chunk: re-read each job
                    // into scratch and copy the whole superset (the slab
                    // only ever serves head..head+len from it).
                    for ((off, len), d) in chunk.iter_mut() {
                        let mut bufs = vec![vec![0u8; *len as usize]];
                        self.handle(shard)?.read_batch(&[(*off, *len)], &mut bufs)?;
                        d[..bufs[0].len()].copy_from_slice(&bufs[0]);
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Async prefetch worker (N3-4): background NVMe loads into staging
// ---------------------------------------------------------------------

/// Staging cap for the async prefetch worker: ~8 experts (3 tensors
/// each). Mispredicted loads age out FIFO here, never in the slab.
pub const PREFETCH_STAGING_CAP_BYTES: usize = 256 << 20;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub submitted: u64,
    pub completed: u64,
    pub dropped: u64,
    pub taken: u64,
    /// Staged entries FIFO-evicted before the main thread took them.
    pub staging_evicted: u64,
    pub staging_entries: usize,
    pub staging_bytes: usize,
}

struct Staging {
    map: HashMap<SlabKey, Vec<u8>>,
    order: VecDeque<SlabKey>,
    bytes: usize,
    stats: PrefetchStats,
    /// Keys the worker is currently reading (dedup across batches).
    inflight: HashSet<SlabKey>,
    /// Per-worker staging cap (pregate worker: 256 MiB; overlap: 4 GiB).
    cap: usize,
}

impl Staging {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            stats: PrefetchStats::default(),
            inflight: HashSet::new(),
            cap,
        }
    }
    fn pending(&self, key: &SlabKey) -> bool {
        self.map.contains_key(key) || self.inflight.contains(key)
    }
    fn insert(&mut self, key: SlabKey, data: Vec<u8>) -> bool {
        if self.map.contains_key(&key) || data.len() as u64 != key.len {
            return false;
        }
        // FIFO eviction inside the staging cache only.
        while self.bytes + data.len() > self.cap {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(v) = self.map.remove(&old) {
                self.bytes = self.bytes.saturating_sub(v.len());
                self.stats.staging_evicted += 1;
            }
        }
        if self.bytes + data.len() > self.cap && data.len() > self.cap {
            return false;
        }
        self.bytes += data.len();
        self.order.push_back(key.clone());
        self.map.insert(key, data);
        true
    }
    fn take(&mut self, key: &SlabKey) -> Option<Vec<u8>> {
        let v = self.map.remove(key)?;
        self.bytes = self.bytes.saturating_sub(v.len());
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.stats.taken += 1;
        Some(v)
    }
}

/// Background prefetch thread: `submit` enqueues keys non-blockingly;
/// the thread reads them (its own `DirectIoFile` handles, QD-chunked
/// via `DirectIoReader`) into a bounded staging cache. The main thread
/// pulls finished entries with `take` and inserts them via
/// `Slab::insert_prefetched` (no-evict). Read failures drop the key —
/// the synchronous `fetch_batch_with` path re-reads it, so prefetch
/// can never change bytes or routing. Dropping the worker drops the
/// sender; the thread exits after draining the channel.
pub struct PrefetchWorker {
    tx: Option<SyncSender<Vec<SlabKey>>>,
    staging: Arc<Mutex<Staging>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PrefetchWorker {
    pub fn spawn(dir: PathBuf, qd: usize) -> io::Result<Self> {
        Self::spawn_with_cap(dir, qd, PREFETCH_STAGING_CAP_BYTES)
    }

    /// Spawn with a custom staging cap (Pass 3D overlap worker: 4 GiB,
    /// sized to hold one layer's miss set so the drain never evicts
    /// before the main thread takes it).
    pub fn spawn_with_cap(dir: PathBuf, qd: usize, cap: usize) -> io::Result<Self> {
        // Queue cap: 1 batch. The worker must never run more than one
        // layer ahead of the consumer — with cap 4 it staged ~4 batches
        // (~720 MB) and FIFO-evicted the current layer's entries
        // (measured staging_evicted ~= completed) before consumption.
        // A full queue drops the submission (best-effort).
        let (tx, rx) = mpsc::sync_channel::<Vec<SlabKey>>(1);
        let staging = Arc::new(Mutex::new(Staging::new(cap)));
        let staging_thread = staging.clone();
        let handle = std::thread::Builder::new()
            .name("beast-prefetch".into())
            .spawn(move || prefetch_thread(dir, qd, rx, staging_thread))
            .map_err(io::Error::other)?;
        Ok(Self {
            tx: Some(tx),
            staging,
            handle: Some(handle),
        })
    }

    /// Non-blocking enqueue. Returns accepted batches (0 when the
    /// queue is full — prefetch is best-effort, never a stall).
    pub fn submit(&self, keys: &[SlabKey]) -> usize {
        if keys.is_empty() {
            return 0;
        }
        match self.tx.as_ref() {
            Some(tx) if tx.try_send(keys.to_vec()).is_ok() => 1,
            _ => 0,
        }
    }

    /// Pull a finished entry out of staging (main thread only).
    pub fn take(&self, key: &SlabKey) -> Option<Vec<u8>> {
        self.staging.lock().ok()?.take(key)
    }

    /// True when `key` is staged or currently being read by the worker
    /// (engine-side dedup before queueing).
    pub fn is_pending(&self, key: &SlabKey) -> bool {
        self.staging.lock().is_ok_and(|g| g.pending(key))
    }

    pub fn stats(&self) -> PrefetchStats {
        let Ok(g) = self.staging.lock() else {
            return PrefetchStats::default();
        };
        let mut s = g.stats;
        s.staging_entries = g.map.len();
        s.staging_bytes = g.bytes;
        s
    }
}

impl Drop for PrefetchWorker {
    fn drop(&mut self) {
        // Dropping the last sender closes the channel; the thread exits
        // after draining queued batches, then join it.
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Allocate a 4 KiB-aligned buffer of `len` bytes (safe Rust: oversized
/// Vec + aligned sub-slice). `read_batch_direct` requires aligned dst;
/// plain `vec!` allocations are not, so the unaligned version always
/// fell back to the slow staged per-job path and lagged the main
/// thread by a full layer.
fn aligned_vec(len: usize) -> (Vec<u8>, usize) {
    let v = vec![0u8; len + ALIGNMENT];
    let base = align_up(v.as_ptr() as usize, ALIGNMENT) - v.as_ptr() as usize;
    (v, base)
}

fn prefetch_thread(
    dir: PathBuf,
    qd: usize,
    rx: Receiver<Vec<SlabKey>>,
    staging: Arc<Mutex<Staging>>,
) {
    let mut handles: BTreeMap<String, beast_ffi::DirectIoFile> = BTreeMap::new();
    while let Ok(batch) = rx.recv() {
        let mut reader = DirectIoReader::new(&dir, &mut handles, qd);
        let mut jobs: Vec<(SlabKey, Vec<u8>, usize)> = Vec::new();
        {
            let Ok(mut g) = staging.lock() else { return };
            // Dedup against staged AND in-flight (across batches, not
            // just this batch): re-reading a key already being loaded
            // was the bulk of the submitted/taken waste.
            for k in batch {
                if g.pending(&k) {
                    g.stats.dropped += 1;
                    continue;
                }
                g.stats.submitted += 1;
                g.inflight.insert(k.clone());
                let (_, _, aligned_len) = superset(k.offset, k.len);
                let (buf, base) = aligned_vec(aligned_len as usize);
                jobs.push((k, buf, base));
            }
        }
        if jobs.is_empty() {
            continue;
        }
        let mut refs: Vec<(&SlabKey, &mut [u8])> = jobs
            .iter_mut()
            .map(|(k, b, base)| {
                let (_, _, aligned_len) = superset(k.offset, k.len);
                (&*k, &mut b[*base..*base + aligned_len as usize])
            })
            .collect();
        let read_ok = reader.read_superset_batch(&mut refs).is_ok();
        if let Ok(mut g) = staging.lock() {
            for (k, buf, base) in jobs {
                g.inflight.remove(&k);
                if !read_ok {
                    g.stats.dropped += 1;
                    continue;
                }
                let (_, head, _) = superset(k.offset, k.len);
                let served =
                    buf[base + head as usize..base + head as usize + k.len as usize].to_vec();
                if g.insert(k, served) {
                    g.stats.completed += 1;
                } else {
                    g.stats.dropped += 1;
                }
            }
        }
    }
}
