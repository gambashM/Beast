#!/usr/bin/env python3
"""Beast-native hardware ceiling ledger (N1 deliverable 1).

Adapted from the inference-optimisation skill's scripts/ceiling.py for the
Project Beast rig: a 2-stage deepseek41 pipeline (Windows 7800X3D stages layers
0-32 + engram; Mac M4 Pro stages 33-39 + LM head) over 1 Gbps Ethernet, with
the measured Gate-0 Engram paging floor and an out-of-core expert slab.

All model byte counts are header-verified from
docs/native/deepseek41-tensors.json (1043 tensors / 279.83 GiB); measured
anchors come from artifacts/native/gate0/gate0-summary.md. Spec-only figures
are flagged UNMEASURED (HARDWARE.md: M1 micro-benches were never run).

  python ceiling.py model-beast-native.json

Prints: decode ceilings per path + serial topology, slab-hit scenarios, MTP
verify scenarios (N4, estimates), prefill floors, KV budget, startup floor.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

GIB = 2**30


def fmt_ms(x):
    return f"{x:.1f}"


def main(path):
    m = json.load(open(path, encoding="utf-8"))
    win = m["win"]
    mac = m["mac"]
    print("=" * 78)
    print("Beast-native ceiling ledger — deepseek41 (DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS)")
    print("=" * 78)

    print("\n-- bytes per decode token (header-verified tensor table) --")
    print(f"  Win dense  (L0-32 attn/shared/router/hc/idx/engram_kv/norms): {win['dense_gib']:7.3f} GiB")
    print(f"  Win routed experts active (6/384 x {win['experts_total_gib']:.1f} GiB):      {win['experts_active_gib']:7.3f} GiB")
    print(f"  Win engram table (gate0 measured, page granularity):           {win['engram_b_per_tok']:7.0f} B")
    print(f"  Mac dense  (L33-39 + output head):              {mac['dense_gib']:7.3f} GiB")
    print(f"  Mac routed experts active (6/384 x {mac['experts_total_gib']:.1f} GiB):      {mac['experts_active_gib']:7.3f} GiB")
    win_tok = win['dense_gib'] + win['experts_active_gib'] + win['engram_b_per_tok'] / GIB
    mac_tok = mac['dense_gib'] + mac['experts_active_gib']
    print(f"  Win total: {win_tok:.3f} GiB/tok   Mac total: {mac_tok:.3f} GiB/tok")

    print("\n-- decode ceilings, serial 2-stage (no speculation) --")
    print(f"  {'DDR5 GB/s':>9} {'Win ms':>8} {'Mac ms':>7} {'wire ms':>8} {'serial ms':>9} {'tok/s':>6}")
    wire_b = m["wire_bytes_per_tok"]
    for bw in m["ddr5_gbs_sweep"]:
        win_ms = win_tok * GIB / (bw * 1e9) * 1e3
        mac_ms = mac_tok * GIB / (mac['bw_gbs'] * 1e9) * 1e3
        wire_ms = wire_b / (m["eth_mbs"] * 1e6) * 1e3
        ser = win_ms + mac_ms + wire_ms
        print(f"  {bw:>9} {fmt_ms(win_ms):>8} {fmt_ms(mac_ms):>7} {fmt_ms(wire_ms):>8} {fmt_ms(ser):>9} {1000/ser:>6.2f}")
    print("  (Mac bw and eth are UNMEASURED spec figures; DDR5 sweep 55-70 brackets")
    print("   HARDWARE.md '55-65 realistic, 76.8 theoretical' + XMP headroom.)")

    print("\n-- decode ceilings, HYBRID (N3 topology: L0-32 dense RESIDENT on RTX 2070 GDDR6,")
    print("   routed experts streamed from DDR5; Mac L33-39 + head; wire) --")
    gpu_dense_ms = win['dense_gib'] * GIB / (m["gpu_read_gbs"] * 1e9) * 1e3
    cpu_exp_ms = win['experts_active_gib'] * GIB / (m["ddr5_mid"] * 1e9) * 1e3
    mac_ms2 = mac_tok * GIB / (mac['bw_gbs'] * 1e9) * 1e3
    wire_ms2 = wire_b / (m["eth_mbs"] * 1e6) * 1e3
    hybrid_ms = gpu_dense_ms + cpu_exp_ms + mac_ms2 + wire_ms2
    # CPU-only equivalent: the Win stage's dense ALSO on DDR5 (serial 2-stage row).
    cpu_dense_ms = win['dense_gib'] * GIB / (m["ddr5_mid"] * 1e9) * 1e3
    cpuonly_ms = cpu_dense_ms + cpu_exp_ms + mac_ms2 + wire_ms2
    print(f"  GPU dense read (L0-32) {win['dense_gib']:.3f} GiB @ {m['gpu_read_gbs']} GB/s measured = {gpu_dense_ms:.1f} ms")
    print(f"  CPU expert stream      {win['experts_active_gib']:.3f} GiB @ {m['ddr5_mid']} GB/s measured = {cpu_exp_ms:.1f} ms")
    print(f"  Mac L33-39+head        {mac_tok:.3f} GiB @ {mac['bw_gbs']} GB/s (UNMEASURED spec) = {mac_ms2:.1f} ms")
    print(f"  wire                   {wire_b} B @ {m['eth_mbs']} MB/s = {wire_ms2:.1f} ms")
    print(f"  -> HYBRID   memory-floor ceiling = {hybrid_ms:.1f} ms/tok = {1000/hybrid_ms:.2f} tok/s")
    print(f"  -> CPU-ONLY memory-floor ceiling = {cpuonly_ms:.1f} ms/tok = {1000/cpuonly_ms:.2f} tok/s (Win dense+experts both on DDR5)")
    print(f"  hybrid wins the dense read by {(cpuonly_ms-hybrid_ms):.1f} ms/tok (GPU {m['gpu_read_gbs']} vs DDR5 {m['ddr5_mid']} GB/s);")
    print("   expert-compute (AVX-512 fused dequant GEMV) + engram preads overlap these floors (N2/N3).")

    print("\n-- NVMe cold-tail scenarios (slab hit from M2-3c Physics Gate) --")
    for hit in (0.86, 0.93, 0.97):
        cold = win['experts_active_gib'] * (1 - hit)
        lo = cold * GIB / (m["nvme_gbs_high"] * 1e9) * 1e3
        hi = cold * GIB / (m["nvme_gbs_low"] * 1e9) * 1e3
        print(f"  hit {hit:>4.0%}: cold tail {cold:.3f} GiB -> {lo:.0f}-{hi:.0f} ms @ {m['nvme_gbs_low']}-{m['nvme_gbs_high']} GB/s (overlappable with compute)")

    print("\n-- N4 MTP verify scenarios (ESTIMATES; measured at N4) --")
    print(f"  {'M':>2} {'accept a':>8} {'union exp':>9} {'Win ms':>8} {'step ms':>8} {'tok/s':>6}")
    for s in m["mtp_scenarios"]:
        M, a, union = s["M"], s["accept"], s["expert_union_frac"]
        exp_bytes = win['experts_active_gib'] * union * M / M  # union applies per verify step
        exp_bytes = win['experts_active_gib'] * union
        dense = win['dense_gib']
        win_ms = (dense + exp_bytes) * GIB / (m["ddr5_mid"] * 1e9) * 1e3
        mac_ms = mac_tok * GIB / (mac['bw_gbs'] * 1e9) * 1e3
        wire_ms = wire_b / (m["eth_mbs"] * 1e6) * 1e3
        step = win_ms + mac_ms + wire_ms
        per_tok = step / a
        print(f"  {M:>2} {a:>8.1f} {union:>9.1f}x {fmt_ms(win_ms):>8} {fmt_ms(step):>8} {1000/per_tok:>6.1f}")
    print("  (union = unique routed experts per verify step / single-token top-6;")
    print("   dense read ONCE per verify step for all M rows = the amortization win.)")

    print("\n-- prefill floors (2048-token ubatch, expert-major streamed) --")
    exp_all = m["experts_total_gib_all_layers"]
    for nvme in (m["nvme_gbs_low"], m["nvme_gbs_high"]):
        s = exp_all * GIB / (nvme * 1e9)
        print(f"  full expert pass {exp_all:.1f} GiB @ {nvme} GB/s = {s:.1f} s -> {2048/s:.0f} tok/s"
              f"  (random-token worst case: ~100% expert coverage per ubatch)")
    cov = m.get("realtext_expert_coverage", (0.6, 0.85))
    t_best = exp_all * cov[0] * GIB / (m["nvme_gbs_high"] * 1e9)
    t_worst = exp_all * cov[1] * GIB / (m["nvme_gbs_low"] * 1e9)
    print(f"  real-text coverage {cov[0]:.0%}-{cov[1]:.0%} (M2-3c locality): "
          f"{2048/t_worst:.0f}-{2048/t_best:.0f} tok/s")
    tf = m["prefill_tflops_per_tok"] * 2048
    print(f"  compute check: {tf:.1f} TFLOP total; RTX 2070 50% of {m['gpu_fp16_tflops']} = "
          f"{m['gpu_fp16_tflops']*0.5:.1f} TF -> {tf/(m['gpu_fp16_tflops']*0.5):.1f} s (not binding)")
    print(f"  oracle anchor (gate0 Run A, semi-warm mmap): 17.72 tok/s PP / 1.36 TG —")
    print(f"   mmap random-4K paging is IOPS-bound (~637 MB/s effective); native aligned")
    print(f"   Direct-I/O streaming is the 4-5x lever the oracle cannot take.")

    kv = m["kv_window_bytes_per_tok_ctx"]
    print(f"\n-- KV @2K ctx: window ring {kv/2**20:.1f} MiB total (40L x 128 rows x 512 x F16, "
          f"K==V, ctx-independent ring); compressed/index caches add ~2x window at 2K "
          f"(sources 2,8,14,20)")

    startup = m["model_total_gib"] * GIB / (m["nvme_gbs_high"] * 1e9)
    print(f"\n-- startup floor: full weight read {m['model_total_gib']:.0f} GiB @ "
          f"{m['nvme_gbs_high']} GB/s = {startup:.0f} s cold; oracle measured 34-86 s "
          f"(lazy/mmap + partial page cache)")

    print("\n-- TARGET vs CEILING VERDICT (skill rule: say it early) --")
    win_ms = win_tok * GIB / (m["ddr5_mid"] * 1e9) * 1e3
    ser = win_ms + mac_tok * GIB / (mac['bw_gbs'] * 1e9) * 1e3 + wire_b / (m["eth_mbs"] * 1e6) * 1e3
    print(f"  TG target 10-20: NO-SPEC ceiling is {1000/ser:.1f}-{1000/(ser*0.85):.1f} tok/s "
          f"(DDR5 {m['ddr5_gbs_sweep'][0]}-{m['ddr5_gbs_sweep'][-1]} GB/s, serial).")
    print(f"    -> 10-20 requires N4 MTP verify (scenarios above); N3 gate >=8 is ABOVE")
    print(f"       the no-spec ceiling and is conditional on measured DDR5 >= ~68 GB/s.")
    print(f"  PP target >=100: random-token floor {2048/(exp_all*GIB/(m['nvme_gbs_low']*1e9)):.0f} tok/s;")
    print(f"    reachable with real-text expert locality + warm cache; NOT for the random-token")
    print(f"    diag replay (that run floors at ~{2048/(exp_all*GIB/(m['nvme_gbs_high']*1e9)):.0f}-{2048/(exp_all*GIB/(m['nvme_gbs_low']*1e9)):.0f}).")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
