import importlib.util
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).parents[1]
PATCH_DIR = ROOT / "patches" / "vllm-e22-c5"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, PATCH_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class VllmE22C5Tests(unittest.TestCase):
    def test_gpu_suffix_config_defaults_and_overrides(self):
        gse = _load("gpu_suffix_ext")
        off = gse.config_from_env({})
        self.assertFalse(off.enabled)
        on = gse.config_from_env(
            {
                "DSV41_GPU_SUFFIX_EXT": "1",
                "DSV41_GPU_SUFFIX_MIN_MATCH": "4",
                "DSV41_GPU_SUFFIX_MAX_EXTRA": "12",
                "DSV41_GPU_SUFFIX_FACTOR": "2.5",
                "DSV41_GPU_SUFFIX_MAX_HIST": "16384",
            }
        )
        self.assertTrue(on.enabled)
        self.assertEqual(on.min_match, 4)
        self.assertEqual(on.max_extra, 12)
        self.assertEqual(on.max_hist, 16384)
        self.assertTrue(on.skip_b2_on_wide)

    def test_prompt_anchored_hint_ignores_short_prompts_and_self_repetition(self):
        gse = _load("gpu_suffix_ext")
        cfg = gse.GpuSuffixConfig(enabled=True, min_match=4, max_extra=12, factor=2.5)

        # Short prompt (<256 tokens): must never trigger wide mode even when copying
        short_prompt = list(range(100, 220))
        st_short = gse._ReqHintState(short_prompt)
        st_short.sync_to(short_prompt + [901, 902, 903] + short_prompt[20:32])
        self.assertEqual(st_short.probe_hint_width(cfg, batch_size=1), 0)

        # Long prompt (>=256 tokens): self-repetition outside prompt must NOT trigger
        long_prompt = list(range(1000, 1320))
        st_long = gse._ReqHintState(long_prompt)
        repeated_out = [5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008]
        st_long.sync_to(long_prompt + repeated_out + [6001, 6002] + repeated_out)
        self.assertEqual(st_long.probe_hint_width(cfg, batch_size=1), 0)

        # Long prompt copying >=5 consecutive tokens FROM prompt must escalate to captured bucket 12
        st_copy = gse._ReqHintState(long_prompt)
        st_copy.sync_to(long_prompt + [9991, 9992] + long_prompt[40:47])
        self.assertEqual(st_copy.probe_hint_width(cfg, batch_size=1), 12)

        # C2 batch size caps to C2 captured bucket 6
        self.assertEqual(st_copy.probe_hint_width(cfg, batch_size=2), 6)
        # C3+ stays off
        self.assertEqual(st_copy.probe_hint_width(cfg, batch_size=3), 0)

    def test_roce_direct_ar_env_toggle_and_no_private_strings(self):
        rar = _load("roce_direct_ar")
        self.assertFalse(rar.lever_on({}))
        self.assertTrue(rar.lever_on({"DSV41_ROCE_DIRECT_AR": "1"}))

        private_pat = re.compile(
            r"(192\.168\.\d+\.\d+|asources\.com|spark-f975|gx10-e125|\blisong\b|\bthxgx10\b|\bopenclaw\b)"
        )
        for p in sorted(PATCH_DIR.iterdir()):
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(private_pat.search(text), f"private string found in {p.name}")
        for doc_rel in ("README.md", "docs/route-a-vllm-e22.zh-TW.md"):
            doc_text = (ROOT / doc_rel).read_text(encoding="utf-8")
            self.assertIsNone(private_pat.search(doc_text), f"private string found in {doc_rel}")

    def test_roce_direct_ar_system_scope_coherency(self):
        src = (PATCH_DIR / "roce_direct_ar.cu").read_text(encoding="utf-8")
        self.assertIn("st.global.wt.v4.u32", src)
        self.assertIn("st.global.wt.u8", src)
        self.assertIn("__threadfence_system();", src)
        self.assertIn("ld.global.cv.v4.u32", src)
        self.assertIn("ld.global.cv.u16", src)
        self.assertIn("ld.global.cv.f32", src)
        self.assertIn('"roce0,roce1"', src)


if __name__ == "__main__":
    unittest.main()
