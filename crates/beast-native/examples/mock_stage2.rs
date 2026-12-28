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
            let m = header.m as usize;
            let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
            let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
            let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
            let mut hidden = vec![0.0f32; m * header.n as usize];
            let mut hc = vec![0.0f32; m * header.hc_count as usize * header.n as usize];
            let mut hca = HcaState::default();
            let mut pre_prev_batch = vec![0.0f32; 4 * m];
            let ok = decode_request_batch(
                &frame,
                &mut hidden,
                if has_hc { Some(&mut hc) } else { None },
                if has_hca { Some(&mut hca) } else { None },
                if has_pre_prev {
                    Some(&mut pre_prev_batch)
                } else {
                    None
                },
            )
            .is_ok();
            if !ok {
                break;
            }
            eprintln!(
                "mock_stage2: pos={} m={} seq={} pre_prev={has_pre_prev} hca_comp_rows={} per_token={} return_all={}",
                header.position,
                m,
                header.seq_id,
                hca.comp_rows.len(),
                hca.per_token.len(),
                header.flags & FLAG_RETURN_ALL_LOGITS != 0
            );
            let full_one: Option<Vec<f32>> = full_logits.then(|| {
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
            if m > 1 && header.flags & FLAG_RETURN_ALL_LOGITS != 0 {
                let outputs: Vec<TopKResult> = (0..m)
                    .map(|_| TopKResult {
                        selected_token: 201,
                        ids: vec![201, 7, 9],
                        logits: vec![3.0, 2.0, 1.0],
                        logprobs: vec![-0.1, -0.6, -1.2],
                        full_logits: full_one.clone(),
                    })
                    .collect();
                let mut resp =
                    vec![
                        0u8;
                        HEADER_LEN
                            + m * (4 + 3 * 12 + full_one.as_ref().map_or(0, |f| f.len() * 4))
                            + 4
                    ];
                let n = encode_response_batch(
                    &mut resp,
                    &outputs,
                    header.seq_id,
                    header.position,
                    620_000,
                    10,
                )
                .unwrap();
                if stream.write_all(&resp[..n]).is_err() {
                    break;
                }
            } else {
                let mut resp =
                    vec![
                        0u8;
                        HEADER_LEN + 4 + 3 * 12 + full_one.as_ref().map_or(0, |f| f.len() * 4) + 4
                    ];
                let n = encode_response_into(
                    &mut resp,
                    201,
                    &[201, 7, 9],
                    &[3.0, 2.0, 1.0],
                    &[-0.1, -0.6, -1.2],
                    full_one.as_deref(),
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
}
