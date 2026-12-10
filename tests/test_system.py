"""Deterministic resource-policy tests; no large FFTs or allocations."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beam import system


class FakeSetup:
    N = (128, 128, 128)
    pmax = 40
    ratio = 1.
    nmode = 5000
    levM = np.array([64, 128], dtype=np.int32)
    levstart = np.array([0, 1, 2])
    tr = np.array([[0, 1, 1], [1, 1, 1]])
    rlo2 = np.array([0., 4.])
    k_edges_grid = np.array([0., 43.])
    nk, nmu, nt, nlm, nactive_bins = 4, 4, 4, 16, 40

    def shared_pool_bytes(self, fmt):
        slot = 16 if fmt == "f64" else (4.0625 if fmt == "bfp16" else 8)
        return np.array([64**2 * 2 * 41 * slot, 128**2 * 1 * 41 * slot])


def profile(avail=32, total=32, disk=300):
    return system.SystemProfile("test cpu", 4, True, total, avail, 512, disk,
                                ".", "ram_fast", 1, .5)


class ResourcePolicyTests(unittest.TestCase):
    def setUp(self):
        self.setup = FakeSetup()
        self.patch_audit = patch.object(system, "audit_system", return_value=profile())
        self.patch_rss = patch.object(system, "_rss_bytes", return_value=int(.1e9))
        self.patch_audit.start()
        self.patch_rss.start()
        self.addCleanup(self.patch_audit.stop)
        self.addCleanup(self.patch_rss.stop)

    def policy(self, **kw):
        return system.resolve_execution_policy(setup=self.setup, nthreads=2,
                                               ram_budget_gb=2, **kw)

    def test_total_includes_input_coefficients_and_scratch(self):
        p = self.policy()
        plan = p["resource_plan"]
        self.assertLess(p["ram_budget_bytes"], 2e9)
        self.assertGreater(plan["nonpool_reserve_gb"], plan["input_reserve_gb"])
        self.assertAlmostEqual(plan["nonpool_reserve_gb"] + plan["engine_workspace_gb"], 2)
        self.assertEqual(p["allow_bfp16"], 0)
        json.dumps(plan)

    def test_pool_cap_forces_window_without_lossy_switch(self):
        p = self.policy(pool_budget_gb=.001)
        self.assertEqual(p["req_fmt"], 0)
        self.assertEqual(p["resource_plan"]["levels"][-1]["strategy"], "ram_window")
        self.assertAlmostEqual(p["resource_plan"]["effective_pool_gb"], .001)
        self.assertEqual(p["scratch_dir_bytes"], b"")

    def test_explicit_compression_and_f64_conflict(self):
        self.assertEqual(self.policy(compression="bfp16")["req_fmt"], 1)
        self.assertTrue(self.policy(precision="bfp16")["resource_plan"]["lossy_compression"])
        with self.assertRaises(ValueError):
            self.policy(precision="f64", compression="bfp16")

    def test_impossible_budget_rejected(self):
        with self.assertRaises(MemoryError):
            system.resolve_execution_policy(setup=self.setup, ram_budget_gb=.01)
        with self.assertRaises(MemoryError):
            self.policy(pool_budget_gb=.00001)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                system.resolve_execution_policy(setup=self.setup, ram_budget_gb=bad)

    def test_low_ram_disk_stages_full_large_levels(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.policy(mode="low_ram_disk", pool_budget_gb=.001, cache_dir=d)
            self.assertEqual(p["resource_plan"]["levels"][-1]["strategy"], "disk_stage")
            self.assertEqual(p["scratch_dir_bytes"], d.encode())
            self.assertGreater(p["resource_plan"]["peak_scratch_gb"], .001)

    def test_disk_space_rejected_before_run(self):
        du = type("Usage", (), {"free": 100, "total": 512e9})()
        with tempfile.TemporaryDirectory() as d, patch.object(system.shutil, "disk_usage", return_value=du):
            with self.assertRaises(OSError):
                self.policy(mode="low_ram_disk", pool_budget_gb=.001, cache_dir=d)

    def test_full_los_slab_when_feasible(self):
        p = self.policy()
        self.assertEqual(p["resource_plan"]["extraction_batches"], 1)
        self.assertEqual(p["max_plane_bytes"], 128 * 128 * 8 * 41)

    def test_no_home_wisdom_default(self):
        self.assertIsNone(self.policy()["wisdom_dir"])

    def test_requested_cap_is_clamped_to_available_ram(self):
        with patch.object(system, "audit_system", return_value=profile(avail=.5)):
            p = system.resolve_execution_policy(setup=self.setup, ram_budget_gb=100, nthreads=1)
        self.assertLessEqual(p["process_budget_gb"], .5)

    def test_geometry_only_needs_no_field_or_ring_pool(self):
        p = system.resolve_execution_policy(setup=self.setup, nthreads=2,
                                             ram_budget_gb=.2, geometry_only=True)
        plan = p["resource_plan"]
        self.assertEqual(plan["coefficients_gb"], 0)
        self.assertEqual(plan["input_reserve_gb"], 0)
        self.assertEqual(plan["thread_fft_gb"], 0)
        self.assertTrue(all(row["strategy"] == "geometry_only" for row in plan["levels"]))

    def test_tls_selection_matches_c_fraction_cap(self):
        self.setup.nactive_bins = 1_000_000
        p = system.resolve_execution_policy(setup=self.setup, nthreads=2,
                                             ram_budget_gb=4, pool_budget_gb=1)
        self.assertEqual(p["resource_plan"]["tls_bins_gb"], 0)
        self.assertAlmostEqual(p["resource_plan"]["effective_pool_gb"], 1)
        p = system.resolve_execution_policy(setup=self.setup, nthreads=2,
                                             ram_budget_gb=4, pool_budget_gb=2)
        self.assertGreater(p["resource_plan"]["tls_bins_gb"], 0)
        self.assertAlmostEqual(p["resource_plan"]["effective_pool_gb"], 2)

    def test_file_input_residency_is_extraction_only(self):
        with patch.object(system, "_input_reserve", return_value=int(.2e9)):
            plan = self.policy(field="field.brb")["resource_plan"]
        self.assertEqual(plan["input_reserve_gb"], 0)
        self.assertEqual(plan["extraction_input_reserve_gb"], .2)
        with patch.object(system, "_input_reserve", return_value=int(.2e9)):
            held = self.policy(field=np.zeros((1, 1, 1)))["resource_plan"]
        self.assertEqual(held["input_reserve_gb"], .2)
        self.assertAlmostEqual(plan["engine_workspace_gb"] - held["engine_workspace_gb"], .2)

    def test_default_threads_match_native_resolution(self):
        with patch.object(system, "resolve_threads", return_value=2) as resolve:
            p = system.resolve_execution_policy(setup=self.setup, ram_budget_gb=2)
        resolve.assert_called_once_with(None)
        self.assertEqual(p["resource_plan"]["nthreads"], 2)

    def test_npy_conversion_peak_includes_mapping_and_copy(self):
        with tempfile.TemporaryDirectory() as td:
            for dtype, fortran in ((np.float32, True), (np.float64, True), (np.int32, False)):
                arr = np.ones((4, 4, 4), dtype=dtype, order="F" if fortran else "C")
                path = Path(td) / "field.npy"
                np.save(path, arr)
                copy_size = arr.size * (arr.dtype.itemsize if dtype in (np.float32, np.float64) else 8)
                self.assertEqual(system._input_reserve(self.setup, path), arr.nbytes + copy_size)
                self.assertEqual(system._input_reserve(self.setup, arr), arr.nbytes + copy_size)

    def test_cgroup_limit_bounds_memory(self):
        data = {"/proc/meminfo": "MemTotal: 64000000 kB\nMemAvailable: 60000000 kB\n",
                "/proc/self/cgroup": "0::/job\n",
                "/sys/fs/cgroup/memory.max": "max",
                "/sys/fs/cgroup/job/memory.max": "8000000000",
                "/sys/fs/cgroup/job/memory.current": "3000000000"}
        def fake_open(path, *a, **kw):
            if path not in data:
                raise FileNotFoundError(path)
            return io.StringIO(data[path])
        with patch("builtins.open", side_effect=fake_open):
            total, available = system._read_mem_gb()
        self.assertEqual(total, 8.)
        self.assertEqual(available, 5.)


if __name__ == "__main__":
    unittest.main()
