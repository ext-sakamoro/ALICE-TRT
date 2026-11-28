#!/usr/bin/env python3
"""Tests of scripts/gpu_receipt_run.py that need no GPU: the count line, the shortfalls, the adapter row read from
`vulkaninfo --summary`, the rule file, and the receipt directory (written once, and refused when run.log or
result.json is changed after it was written)."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_receipt_run as g  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TREE = "a" * 40
SUMMARY = """Devices:
========
GPU0:
\tapiVersion         = 1.3.277
\tvendorID           = 0x10005
\tdeviceID           = 0x0000
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 17.0.6, 256 bits)
GPU1:
\tapiVersion         = 1.3.277
\tvendorID           = 0x10de
\tdeviceID           = 0x2230
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = NVIDIA RTX A6000
"""


class CountLine(unittest.TestCase):
    def test_passed_is_read_from_the_count_line(self):
        self.assertEqual(g.passed("ok   x\ngpu checks: 19 passed, 0 failed\n"), 19)

    def test_a_failure_a_missing_line_or_two_lines_count_zero(self):
        self.assertEqual(g.passed("gpu checks: 18 passed, 1 failed\n"), 0)
        self.assertEqual(g.passed("ok   x\n"), 0)
        self.assertEqual(g.passed("gpu checks: 9 passed, 0 failed\ngpu checks: 9 passed, 0 failed\n"), 0)


class Judge(unittest.TestCase):
    def test_every_suite_at_its_min_and_rc_0_is_a_receipt(self):
        self.assertEqual(g.judge({"s": 19}, {"s": {"passed": 19, "rc": 0}}), [])

    def test_a_count_under_min_a_failure_or_a_missing_suite_is_not(self):
        self.assertTrue(g.judge({"s": 19}, {"s": {"passed": 18, "rc": 0}}))
        self.assertTrue(g.judge({"s": 19}, {"s": {"passed": 19, "rc": 1}}))
        self.assertTrue(g.judge({"s": 19}, {}))


class Adapter(unittest.TestCase):
    def test_the_row_is_the_first_hardware_device_tab_separated(self):
        self.assertEqual(g.adapter_row(SUMMARY), "0x10de\t0x2230\tVulkan\tNVIDIA RTX A6000")

    def test_only_software_devices_give_no_row(self):
        self.assertIsNone(g.adapter_row(SUMMARY.split("GPU1:")[0]))
        self.assertIsNone(g.adapter_row(SUMMARY.replace("0x10de", "0x1ae0")))
        self.assertIsNone(g.adapter_row(""))


class Rule(unittest.TestCase):
    def test_the_repository_rule_parses(self):
        self.assertEqual(g.suites(ROOT), {"test_python_gpu": 19})

    def test_the_rule_covers_the_bindings_the_gpu_code_and_itself(self):
        # the path lines exactly (a commented-out `# path x` must not count)
        listed = {line.split()[1] for line in (ROOT / g.RULE).read_text(encoding="utf-8").splitlines()
                  if line.startswith("path ") and len(line.split()) == 2}
        for path in ("src/python.rs", "src/device.rs", "src/kernel.rs", "src/pipeline.rs", "src/tensor.rs",
                     "src/weights.rs", "src/inference.rs", "build.rs", "Cargo.lock", g.RULE, "scripts/gpu_receipt_run.py",
                     "scripts/test_python_gpu.py"):
            self.assertIn(path, listed)

    def test_every_suite_has_its_script(self):
        for name in g.suites(ROOT):
            self.assertTrue((ROOT / "scripts" / f"{name}.py").is_file(), name)


class Receipt(unittest.TestCase):
    ROW = "0x10de\t0x2230\tVulkan\tNVIDIA RTX A6000"
    GOT = {"test_python_gpu": {"passed": 19, "rc": 0}}

    def write(self, tmp: str) -> Path:
        return g.write_receipt(Path(tmp), "ALICE-TRT", TREE, "r1", "nb", self.ROW, "log line\n", self.GOT)

    def test_the_receipt_is_a_run_directory_with_the_log_and_its_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = self.write(tmp)
            self.assertEqual(d, Path(tmp) / "receipts" / f"ALICE-TRT-{TREE}-r1")
            result = json.loads((d / "result.json").read_text())
            self.assertEqual(result["run_log_sha256"], hashlib.sha256(b"log line\n").hexdigest())
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["result.json", "run.log"])
            self.assertEqual(g.verify(d, "ALICE-TRT", TREE, "r1", {"test_python_gpu": 19}), [])

    def test_writing_to_run_log_after_the_hash_fails_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = self.write(tmp)
            with open(d / "run.log", "a") as f:
                f.write("cleaned\n")
            self.assertIn("run.log does not hash to run_log_sha256", g.verify(d, "ALICE-TRT", TREE, "r1", {"test_python_gpu": 19}))

    def test_trimming_or_editing_run_log_after_the_hash_fails_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = self.write(tmp)
            (d / "run.log").write_bytes(b"log line")
            self.assertTrue(g.verify(d, "ALICE-TRT", TREE, "r1", {"test_python_gpu": 19}))

    def test_a_space_separated_or_software_adapter_row_fails_the_check(self):
        for row in ("0x10de 0x2230 Vulkan NVIDIA RTX A6000", "0x10005\t0x0\tVulkan\tllvmpipe"):
            with tempfile.TemporaryDirectory() as tmp:
                d = g.write_receipt(Path(tmp), "ALICE-TRT", TREE, "r1", "nb", row, "x\n", self.GOT)
                self.assertTrue(g.verify(d, "ALICE-TRT", TREE, "r1", {"test_python_gpu": 19}), row)

    def test_a_receipt_is_written_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp)
            with self.assertRaises(FileExistsError):
                self.write(tmp)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 else 1)
