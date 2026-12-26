use beast_native::slab::{PrefetchWorker, SlabKey};
use std::io::Write;
use std::time::{Duration, Instant};

#[test]
fn worker_completes_and_take_returns_bytes() {
    if !beast_ffi::available() {
        eprintln!("SKIP: native Direct I/O lib not built");
        return;
    }
    let dir = std::env::temp_dir().join(format!("beast_prefetch_{}.d", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let name = "shard.gguf";
    // 400 MiB shard, 18 real-size keys (~10 MiB each).
    let mut data = Vec::with_capacity(400 * 1024 * 1024);
    data.resize(400 * 1024 * 1024, 0xAB);
    std::fs::File::create(dir.join(name))
        .unwrap()
        .write_all(&data)
        .unwrap();
    let worker = PrefetchWorker::spawn(dir.clone(), 8).unwrap();
    let keys: Vec<SlabKey> = (0..18u64)
        .map(|i| SlabKey::new(name, i * 12 * 1024 * 1024 + 100, 10 * 1024 * 1024))
        .collect();
    let t_submit = Instant::now();
    assert_eq!(worker.submit(&keys), 1);
    let t0 = Instant::now();
    let mut got = 0;
    while t0.elapsed() < Duration::from_secs(30) && got < keys.len() {
        for k in &keys {
            if worker.take(k).is_some() {
                got += 1;
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    println!(
        "worker 18x10MiB: got={got} in {:?} (submit at {:?}) stats: {:?}",
        t0.elapsed(),
        t_submit.elapsed(),
        worker.stats()
    );
    assert_eq!(got, keys.len(), "all keys must be takeable");
    std::fs::remove_dir_all(&dir).ok();
}
