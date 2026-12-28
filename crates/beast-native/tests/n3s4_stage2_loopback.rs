//! N3-4 Integration Step 1: Stage-1 TCP client loopback tests.
//!
//! Mock Stage-2 (in-process TcpListener on 127.0.0.1:0) implements the
//! exact `transport.rs` framing via the client's public codec. Verifies:
//! header fields, HCA sub-header byte layout, CRC32 acceptance and
//! rejection, `pos == 0` reset semantics, full-logits debug responses,
//! and that `--stage2-addr` unset means local-only (no socket).

use beast_native::quant::{f32_to_fp16, fp16_to_f32};
use beast_native::stage2_client::*;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

fn sample_hidden() -> Vec<f32> {
    // Exactly FP16-representable values.
    (0..5120).map(|i| (((i % 9) as f32) - 4.0) * 0.5).collect()
}

fn sample_hc() -> Vec<f32> {
    (0..4 * 5120)
        .map(|i| (((i % 7) as f32) - 3.0) * 0.25)
        .collect()
}

fn sample_hca() -> HcaState {
    HcaState {
        comp_rows: (0..640).map(|i| (((i % 5) as f32) - 2.0) * 0.5).collect(),
        comp_dim: 640,
        topk32: (0..512u32).map(|i| 511 - i).collect(),
        cand: vec![0, 7, 63],
        per_token: Vec::new(),
    }
}

#[test]
fn crc32_known() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b""), 0);
}

#[test]
fn request_header_and_hca_subheader_layout() {
    let hidden = sample_hidden();
    let hc = sample_hc();
    let hca = sample_hca();
    let mut buf = vec![0u8; HEADER_LEN + (5120 + 4 * 5120) * 2 + hca.wire_bytes(Dtype::Fp16) + 4];
    let n = encode_request_with_hca(
        &mut buf,
        &hidden,
        Some(&hc),
        Some(&hca),
        1,
        5120,
        4,
        77,
        3,
        Dtype::Fp16,
        123,
    )
    .unwrap();

    // Header fields (raw bytes + decoded).
    assert_eq!(&buf[0..4], b"BMT1");
    assert_eq!(u16::from_le_bytes(buf[4..6].try_into().unwrap()), 1);
    assert_eq!(buf[6], MSG_STAGE1_TO_STAGE2);
    assert_ne!(buf[7] & FLAG_HC_RESIDUAL_PRESENT, 0);
    assert_ne!(buf[7] & FLAG_HCA_STATE_PRESENT, 0);
    assert_eq!(buf[7] & FLAG_FULL_LOGITS_DEBUG, 0);
    assert_eq!(
        u16::from_le_bytes(buf[26..28].try_into().unwrap()),
        0,
        "reserved"
    );
    let header = Header::decode(&buf[..n]).unwrap();
    assert_eq!(header.layer_start, 33);
    assert_eq!(header.dtype, Dtype::Fp16);
    assert_eq!(header.hc_count, 4);
    assert_eq!(header.k, 0);
    assert_eq!(header.seq_id, 77);
    assert_eq!(header.position, 3);
    assert_eq!(header.t_encode_us, 123);
    assert_eq!(header.t_compute_us, 0);
    assert_eq!(header.t_serialize_us, 0);

    // Payload: hidden (fp16), hc_residual (fp16), then HCA sub-header.
    let hidden_off = HEADER_LEN;
    assert_eq!(
        fp16_to_f32(u16::from_le_bytes(
            buf[hidden_off..hidden_off + 2].try_into().unwrap()
        )),
        hidden[0]
    );
    let hc_off = hidden_off + 5120 * 2;
    assert_eq!(
        fp16_to_f32(u16::from_le_bytes(
            buf[hc_off..hc_off + 2].try_into().unwrap()
        )),
        hc[0]
    );
    let sub = hc_off + 4 * 5120 * 2;
    let rd32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    assert_eq!(rd32(sub), 1, "n_comp");
    assert_eq!(rd32(sub + 4), 640, "comp_dim");
    assert_eq!(rd32(sub + 8), 512, "n_topk");
    assert_eq!(rd32(sub + 12), 3, "n_cand");
    // First comp row elem (fp16) then topk32 then cand (u32).
    let comp_off = sub + 16;
    assert_eq!(
        fp16_to_f32(u16::from_le_bytes(
            buf[comp_off..comp_off + 2].try_into().unwrap()
        )),
        hca.comp_rows[0]
    );
    let ids_off = comp_off + 640 * 2;
    assert_eq!(rd32(ids_off), 511);
    assert_eq!(rd32(ids_off + 511 * 4), 0);
    let cand_off = ids_off + 512 * 4;
    assert_eq!(rd32(cand_off), 0);
    assert_eq!(rd32(cand_off + 4), 7);
    assert_eq!(rd32(cand_off + 8), 63);

    // Trailing CRC32 covers payload only.
    let payload_len = header.payload_len as usize;
    assert_eq!(
        rd32(HEADER_LEN + payload_len),
        crc32(&buf[HEADER_LEN..HEADER_LEN + payload_len])
    );
    assert_eq!(n, HEADER_LEN + payload_len + 4);

    // Round-trip decode returns identical (fp16-representable) data.
    let mut h2 = vec![0.0f32; 5120];
    let mut hc2 = vec![0.0f32; 4 * 5120];
    let mut got = HcaState::default();
    decode_request_with_hca(&buf[..n], &mut h2, Some(&mut hc2), Some(&mut got)).unwrap();
    assert_eq!(h2, hidden);
    assert_eq!(hc2, hc);
    assert_eq!(got, hca);
}

#[test]
fn corrupt_request_crc_rejected() {
    let mut buf = vec![0u8; HEADER_LEN + 5120 * 2 + 4];
    let n = encode_request_with_hca(
        &mut buf,
        &sample_hidden(),
        None,
        None,
        1,
        5120,
        0,
        1,
        0,
        Dtype::Fp16,
        0,
    )
    .unwrap();
    buf[HEADER_LEN] ^= 0xFF;
    let mut h2 = vec![0.0f32; 5120];
    assert!(decode_request_with_hca(&buf[..n], &mut h2, None, None).is_err());
}

#[test]
fn corrupt_response_crc_rejected() {
    let mut buf = vec![0u8; HEADER_LEN + 4 + 3 * 12 + 4];
    let n = encode_response_into(
        &mut buf,
        7,
        &[7, 3, 9],
        &[2.5, 2.0, 1.0],
        &[-0.1, -0.5, -1.0],
        None,
        5,
        12,
        1000,
        50,
    )
    .unwrap();
    buf[HEADER_LEN] ^= 0xFF;
    let mut ids = [0u32; 3];
    let mut logits = [0.0f32; 3];
    let mut logprobs = [0.0f32; 3];
    assert!(decode_response_into(&buf[..n], &mut ids, &mut logits, &mut logprobs, None).is_err());
}

fn spawn_mock(full_logits: bool) -> (String, thread::JoinHandle<Vec<u32>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.set_nodelay(true).unwrap();
        let mut positions: Vec<u32> = Vec::new();
        let mut expected: Option<u32> = None;
        while let Ok(frame) = read_frame(&mut stream) {
            let mut hidden = vec![0.0f32; 5120];
            let mut hc = vec![0.0f32; 4 * 5120];
            let mut hca = HcaState::default();
            let header =
                decode_request_with_hca(&frame, &mut hidden, Some(&mut hc), Some(&mut hca))
                    .unwrap();
            // Server-side shape checks (stage2.rs step contract).
            assert_eq!(hidden.len(), 5120);
            assert_eq!(hc.len(), 4 * 5120);
            assert_eq!(hca.comp_dim, 640);
            assert_eq!(hca.comp_rows.len(), 640);
            assert_eq!(hca.topk32.len(), 512);
            assert_eq!(hca.cand, vec![0, 7, 63]);
            // pos == next_pos, or pos == 0 resets.
            if header.position == 0 {
                expected = Some(1);
            } else {
                assert_eq!(expected, Some(header.position));
                expected = Some(header.position + 1);
            }
            positions.push(header.position);
            let full: Option<Vec<f32>> =
                full_logits.then(|| (0..4).map(|i| i as f32 * 1.5).collect());
            let payload = HEADER_LEN + 4 + 3 * 12 + full.as_ref().map_or(0, |f| f.len() * 4) + 4;
            let mut resp = vec![0u8; payload];
            let n = encode_response_into(
                &mut resp,
                42,
                &[42, 7, 9],
                &[3.0, 2.0, 1.0],
                &[-0.1, -0.6, -1.2],
                full.as_deref(),
                header.seq_id,
                header.position,
                1234,
                56,
            )
            .unwrap();
            if stream.write_all(&resp[..n]).is_err() {
                break;
            }
        }
        positions
    });
    (addr, handle)
}

#[test]
fn loopback_roundtrip_pos0_reset_and_seq() {
    let (addr, handle) = spawn_mock(false);
    let mut client = Stage2Client::connect(&addr, 33).unwrap();
    assert_eq!(client.addr(), addr);
    assert_eq!(client.start_layer(), 33);

    let hidden = sample_hidden();
    let hc = sample_hc();
    let hca = sample_hca();
    for pos in [0u32, 1, 2] {
        let r = client
            .step(&hidden, Some(&hc), Some(&hca), pos as usize)
            .unwrap();
        assert_eq!(r.selected_token, 42);
        assert_eq!(r.ids, vec![42, 7, 9]);
        assert_eq!(r.logits, vec![3.0, 2.0, 1.0]);
        assert_eq!(r.logprobs, vec![-0.1, -0.6, -1.2]);
        assert!(r.full_logits.is_none());
        assert_eq!(r.position, pos);
        assert_eq!(r.t_compute_us, 1234);
        assert_eq!(r.t_serialize_us, 56);
    }
    // pos == 0 again: server resets KV/HCA state.
    let r = client.step(&hidden, Some(&hc), Some(&hca), 0).unwrap();
    assert_eq!(r.selected_token, 42);
    drop(client);
    assert_eq!(handle.join().unwrap(), vec![0, 1, 2, 0]);
}

#[test]
fn loopback_full_logits_debug() {
    let (addr, handle) = spawn_mock(true);
    let mut client = Stage2Client::connect(&addr, 33).unwrap();
    let r = client
        .step(&sample_hidden(), Some(&sample_hc()), Some(&sample_hca()), 0)
        .unwrap();
    assert_eq!(
        r.full_logits.as_deref(),
        Some([0.0f32, 1.5, 3.0, 4.5].as_slice())
    );
    drop(client);
    assert_eq!(handle.join().unwrap(), vec![0]);
}

#[test]
fn corrupted_response_over_wire_is_hard_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let frame = read_frame(&mut stream).unwrap();
        let header = Header::decode(&frame).unwrap();
        let mut resp = vec![0u8; HEADER_LEN + 4 + 12 + 4];
        let n = encode_response_into(
            &mut resp,
            42,
            &[42],
            &[3.0],
            &[-0.1],
            None,
            header.seq_id,
            header.position,
            10,
            1,
        )
        .unwrap();
        resp[HEADER_LEN] ^= 0xFF; // corrupt payload: CRC must catch it
        let _ = stream.write_all(&resp[..n]);
    });
    let mut client = Stage2Client::connect(&addr, 33).unwrap();
    assert!(client
        .step(&sample_hidden(), Some(&sample_hc()), Some(&sample_hca()), 0)
        .is_err());
    drop(client);
    handle.join().unwrap();
}

#[test]
fn truncated_response_is_hard_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _ = read_frame(&mut stream);
        // Send only a partial header, then drop the connection.
        let _ = stream.write_all(&[0u8; 10]);
    });
    let mut client = Stage2Client::connect(&addr, 33).unwrap();
    assert!(client
        .step(&sample_hidden(), Some(&sample_hc()), Some(&sample_hca()), 0)
        .is_err());
    drop(client);
    handle.join().unwrap();
}

#[test]
fn start_layer_guard() {
    assert!(validate_start_layer(33).is_ok());
    assert!(validate_start_layer(32).is_err());
    assert!(validate_start_layer(34).is_err());
    assert!(validate_start_layer(0).is_err());
}

#[test]
fn local_default_no_socket() {
    // --stage2-addr omitted / empty => local path only; no client is
    // constructed and no connection is attempted (client module API).
    assert!(!stage2_enabled(None));
    assert!(!stage2_enabled(Some("")));
    assert!(!stage2_enabled(Some("   ")));
    assert!(stage2_enabled(Some("192.0.2.1:7701")));
    // Connecting to a closed port is a hard error, not a fallback.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    drop(listener);
    assert!(Stage2Client::connect(&addr, 33).is_err());
}

#[test]
fn fp16_wire_dtype_is_half_bytes() {
    // Hidden + hc_residual at FP16 == 51 KiB/token vs 102 KiB F32.
    let hidden = sample_hidden();
    let hc = sample_hc();
    let hca = sample_hca();
    let mut buf = vec![0u8; 1 << 20];
    let n = encode_request_with_hca(
        &mut buf,
        &hidden,
        Some(&hc),
        Some(&hca),
        1,
        5120,
        4,
        0,
        0,
        Dtype::Fp16,
        0,
    )
    .unwrap();
    let header = Header::decode(&buf[..n]).unwrap();
    assert_eq!(header.dtype, Dtype::Fp16);
    assert_eq!(
        header.payload_len as usize,
        (5120 + 4 * 5120) * 2 + hca.wire_bytes(Dtype::Fp16)
    );
    // Sanity: fp16 conversion is the crate's golden-tested converter.
    assert_eq!(fp16_to_f32(f32_to_fp16(1.5)), 1.5);
    // Connect timeout sanity for the loopback servers above.
    let _ = Duration::from_secs(1);
    let _ = TcpStream::connect_timeout;
}

// N3-4 regression (live Windows <-> Mac failure): the Stage-2 prefill loop
// must ship EVERY prompt token (pos 0,1,2,3 for a 4-token prompt) AND every
// generated token (pos 4,5 for gen=2) to the server, in order. The mock
// server enforces the position contract (pos == next_pos, or pos == 0 to
// reset) and records every frame's position; a skipped/duplicate position
// would either trip the server's assertion or show up in the recorded list.
#[test]
fn loopback_multi_token_prompt_plus_gen_positions_monotonic() {
    let (addr, handle) = spawn_mock(false);
    let mut client = Stage2Client::connect(&addr, 33).unwrap();
    let hidden = sample_hidden();
    let hc = sample_hc();
    let hca = sample_hca();

    // Prompt: 4 tokens (pos 0..3), each shipped with HCA state.
    for pos in 0..4u32 {
        let r = client
            .step(&hidden, Some(&hc), Some(&hca), pos as usize)
            .unwrap();
        assert_eq!(r.selected_token, 42);
        assert_eq!(r.position, pos);
    }
    // Decode: 2 generated tokens (pos 4, 5) — mirrors replay2_stage2's
    // pending-response loop (the response to prompt token 3 feeds gen 0).
    for pos in 4..6u32 {
        let r = client
            .step(&hidden, Some(&hc), Some(&hca), pos as usize)
            .unwrap();
        assert_eq!(r.selected_token, 42);
        assert_eq!(r.position, pos);
    }
    drop(client);
    assert_eq!(handle.join().unwrap(), vec![0, 1, 2, 3, 4, 5]);
}
