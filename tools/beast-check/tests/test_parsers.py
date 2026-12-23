import unittest

from beast_check import parsers


class TestLlamaBenchParser(unittest.TestCase):
    def test_parses_fixture(self):
        from fixtures import FAKE_BENCH_STDOUT
        rows = parsers.parse_llama_bench_json(FAKE_BENCH_STDOUT)
        self.assertEqual(len(rows), 2)
        pp = [r for r in rows if r.kind == "pp"]
        tg = [r for r in rows if r.kind == "tg"]
        self.assertEqual(len(pp), 1)
        self.assertEqual(len(tg), 1)
        self.assertAlmostEqual(pp[0].avg_tps, 500.0)
        self.assertAlmostEqual(tg[0].avg_tps, 25.0)
        self.assertAlmostEqual(tg[0].stddev_tps, 0.25)
        self.assertEqual(pp[0].n_prompt, 512)
        self.assertEqual(tg[0].n_gen, 128)

    def test_summary_separates_pp_tg(self):
        from fixtures import FAKE_BENCH_STDOUT
        rows = parsers.parse_llama_bench_json(FAKE_BENCH_STDOUT)
        s = parsers.bench_summary(rows)
        self.assertAlmostEqual(s["pp_tps"], 500.0)
        self.assertAlmostEqual(s["tg_tps"], 25.0)
        self.assertEqual(s["rows"], 2)

    def test_banner_lines_tolerated(self):
        from fixtures import FAKE_BENCH_STDOUT
        # fixture already has a banner before the JSON array
        rows = parsers.parse_llama_bench_json(FAKE_BENCH_STDOUT)
        self.assertTrue(rows)

    def test_no_json_raises(self):
        with self.assertRaises(parsers.ParseError):
            parsers.parse_llama_bench_json("error: no model")

    def test_empty_array_raises(self):
        with self.assertRaises(parsers.ParseError):
            parsers.parse_llama_bench_json("[]")

    def test_missing_avg_ts_raises(self):
        with self.assertRaises(parsers.ParseError):
            parsers.parse_llama_bench_json('[{"n_prompt": 1, "n_gen": 0}]')


class TestServerParser(unittest.TestCase):
    def test_timings_extracted(self):
        payload = {
            "timings": {
                "prompt_n": 512, "prompt_ms": 1200.0,
                "predicted_n": 128, "predicted_ms": 5000.0,
                "prompt_per_second": 426.7, "predicted_per_second": 25.6,
                "unknown_field": "ignored",
            }
        }
        out = parsers.parse_server_response(payload)
        self.assertAlmostEqual(out["timings"]["predicted_per_second"], 25.6)
        self.assertNotIn("unknown_field", out["timings"])

    def test_draft_stats_extracted(self):
        payload = {"draft_n_accepted": 90, "draft_n_total": 100,
                   "draft_ratio": 0.9}
        out = parsers.parse_server_response(payload)
        self.assertEqual(out["draft"]["draft_n_accepted"], 90)
        self.assertAlmostEqual(out["draft"]["draft_ratio"], 0.9)

    def test_empty_payload(self):
        out = parsers.parse_server_response({})
        self.assertEqual(out["timings"], {})
        self.assertEqual(out["draft"], {})

    def test_timing_log_lines(self):
        # Format from pinned source server-context.cpp print_timings()
        # (:792-806); values synthetic.
        pp_line = ("prompt eval time =    1182.00 ms /   512 tokens"
                   " (    2.31 ms per token,   433.16 tokens per second)")
        tg_line = ("       eval time =    5000.00 ms /   128 tokens"
                   " (   39.06 ms per token,    25.60 tokens per second)")
        m = parsers.parse_timings_log_line(pp_line)
        self.assertIsNotNone(m)
        self.assertEqual(m["kind"], "pp")
        self.assertAlmostEqual(m["tps"], 433.16)
        self.assertEqual(m["n_tokens"], 512)
        m = parsers.parse_timings_log_line(tg_line)
        self.assertIsNotNone(m)
        self.assertEqual(m["kind"], "tg")
        self.assertAlmostEqual(m["tps"], 25.60)

    def test_timing_log_line_nomatch(self):
        self.assertIsNone(parsers.parse_timings_log_line("hello world"))


if __name__ == "__main__":
    unittest.main()