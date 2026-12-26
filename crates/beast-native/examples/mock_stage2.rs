//! Local mock Stage-2 server for split-mode `replay2` smoke/bench
//! (no Mac needed). Decodes Stage-1 frames with
//! `decode_request_with_pre_prev` (verifying FLAG_HAS_PRE_PREV +
//! pre_prev round-trip) and replies with a fixed top-1 response.
//! Usage: `cargo run --release --example mock_stage2 -- 127.0.0.1:7701`
//! then `beast-native-parity replay2 --stage2-addr 127.0.0.1:7701 ...`

use beast_native::stage2_client::*;
use std::io::Write;
use std::net::TcpListener;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let addr = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "127.0.0.1:7701".into());
    let full_logits = args.iter().any(|a| a == "--full-logits");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("mock_stage2: bind {addr}: {e}");
        std::process::exit(2);
    });
    eprintln!("mock_stage2: listening on {addr}");
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => break,
        };
        let _ = stream.set_nodelay(true);
        while let Ok(frame) = read_frame(&mut stream) {
            let header = match Header::decode(&frame) {
                Ok(h) => h,
                Err(_) => break,
            };
            let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
            let mut hidden = vec![0.0f32; header.n as usize];
            let mut hc =
                vec![0.0f32; header.m as usize * header.hc_count as usize * header.n as usize];
            let mut hca = HcaState::default();
            let mut pre_prev: [f32; 4] = [0.0; 4];
            if decode_request_with_pre_prev(
                &frame,
                &mut hidden,
                Some(&mut hc),
                Some(&mut hca),
                if has_pre_prev {
                    Some(&mut pre_prev)
                } else {
                    None
                },
            )
            .is_err()
            {
                break;
            }
            eprintln!(
                "mock_stage2: pos={} seq={} pre_prev={has_pre_prev} {:?} hca_topk={}",
                header.position,
                header.seq_id,
                pre_prev,
                hca.topk32.len()
            );
            let full: Option<Vec<f32>> = full_logits.then(|| {
                // argmax = 201 with a clear margin, rest descending noise.
                (0..129_280usize)
                    .map(|i| {
                        if i == 201 {
                            18.0
                        } else {
                            10.0 - (i % 100) as f32 * 0.01
                        }
                    })
                    .collect()
            });
            let mut resp =
                vec![0u8; HEADER_LEN + 4 + 3 * 12 + full.as_ref().map_or(0, |f| f.len() * 4) + 4];
            let n = encode_response_into(
                &mut resp,
                201,
                &[201, 7, 9],
                &[3.0, 2.0, 1.0],
                &[-0.1, -0.6, -1.2],
                full.as_deref(),
                header.seq_id,
                header.position,
                620_000,
                10,
            )
            .unwrap();
            if stream.write_all(&resp[..n]).is_err() {
                break;
            }
        }
    }
}
