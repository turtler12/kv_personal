from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
HELPER_PATH = HERE / "gpu_dual_lease.py"
DRIVER_PATH = HERE / "run_remote_campaign.sh"
SUPERVISOR_PATH = HERE / "supervise_remote_campaign.sh"
SPEC = importlib.util.spec_from_file_location("gpu_dual_lease", HELPER_PATH)
assert SPEC and SPEC.loader
lease_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lease_module
SPEC.loader.exec_module(lease_module)


class FakeCudaDriver:
    def __init__(self, fail_on: int | None = None) -> None:
        self.fail_on = fail_on
        self.events: list[object] = []

    def initialize(self) -> None:
        self.events.append("initialize")

    def acquire(self, ordinal: int, allocation_bytes: int) -> tuple[int, int, int]:
        self.events.append(("acquire", ordinal, allocation_bytes))
        if ordinal == self.fail_on:
            raise lease_module.LeaseError("synthetic acquisition failure")
        return (ordinal, 1000 + ordinal, 2000 + ordinal)

    def release(self, lease: tuple[int, int, int]) -> None:
        self.events.append(("release", lease[0]))

    def replace_allocation(
        self, lease: tuple[int, int, int], allocation_bytes: int
    ) -> tuple[int, int, int]:
        self.events.append(("replace", lease[0], allocation_bytes))
        return lease[0], lease[1], lease[2] + 100


class LeaseHelperTests(unittest.TestCase):
    def test_parses_gpu_and_compute_inventory(self) -> None:
        inventory = lease_module.parse_gpu_inventory("0, GPU-a\n1, GPU-b\n")
        compute = lease_module.parse_compute_apps("GPU-a, 17\nGPU-b, 17\n")
        snapshot = lease_module.OwnershipSnapshot(inventory, compute, ())
        self.assertEqual(snapshot.lease_devices(17), frozenset({0, 1}))

    def test_malformed_or_empty_inventory_fails_closed(self) -> None:
        with self.assertRaises(lease_module.LeaseViolation):
            lease_module.parse_gpu_inventory("")
        with self.assertRaises(lease_module.LeaseViolation):
            lease_module.parse_compute_apps("GPU-a, not-a-pid\n")

    def test_foreign_process_is_rejected_but_same_pgid_is_owned(self) -> None:
        snapshot = lease_module.OwnershipSnapshot(
            {0: "GPU-a", 1: "GPU-b"},
            (("GPU-a", 17), ("GPU-b", 17), ("GPU-a", 23)),
            (),
        )
        with mock.patch.object(os, "getpgid", side_effect=lambda pid: {17: 5, 23: 6}[pid]):
            self.assertEqual(snapshot.foreign_compute_pids(5), (23,))
            with self.assertRaisesRegex(lease_module.LeaseViolation, "foreign compute"):
                lease_module.validate_snapshot(
                    snapshot,
                    devices=(0, 1),
                    owner_pgid=5,
                    lease_pid=17,
                    require_lease=True,
                )

    def test_disappearing_compute_pid_fails_closed(self) -> None:
        snapshot = lease_module.OwnershipSnapshot(
            {0: "GPU-a", 1: "GPU-b"}, (("GPU-a", 23),), ()
        )
        with mock.patch.object(os, "getpgid", side_effect=ProcessLookupError):
            with self.assertRaisesRegex(lease_module.LeaseViolation, "disappeared"):
                snapshot.foreign_compute_pids(5)

    def test_parked_scheduler_is_tolerated_but_foreign_compute_is_rejected(self) -> None:
        scheduler = lease_module.OwnershipSnapshot({0: "a", 1: "b"}, (), (41,))
        lease_module.validate_snapshot(
            scheduler,
            devices=(0, 1),
            owner_pgid=5,
            lease_pid=17,
            require_lease=False,
        )
        foreign_compute = lease_module.OwnershipSnapshot(
            {0: "a", 1: "b"}, (("a", 23),), (41,)
        )
        with mock.patch.object(os, "getpgid", return_value=6):
            with self.assertRaisesRegex(lease_module.LeaseViolation, "foreign compute"):
                lease_module.validate_snapshot(
                    foreign_compute,
                    devices=(0, 1),
                    owner_pgid=5,
                    lease_pid=17,
                    require_lease=False,
                )

    def test_incomplete_two_gpu_lease_is_rejected(self) -> None:
        incomplete = lease_module.OwnershipSnapshot({0: "a", 1: "b"}, (("a", 17),), ())
        with mock.patch.object(os, "getpgid", return_value=5):
            with self.assertRaisesRegex(lease_module.LeaseViolation, "covers GPUs"):
                lease_module.validate_snapshot(
                    incomplete,
                    devices=(0, 1),
                    owner_pgid=5,
                    lease_pid=17,
                    require_lease=True,
                )

    def test_scheduler_observation_is_retained_in_probe_snapshot(self) -> None:
        outputs = iter(("0, a\n1, b\n", "", "41\n"))

        def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess([], 0, next(outputs), "")

        snapshot = lease_module.OwnershipProbe(runner=run).snapshot()
        self.assertEqual(snapshot.scheduler_pids, (41,))
        self.assertEqual(snapshot.compute, ())

    def test_dual_lease_allocates_one_byte_and_cleans_up_in_reverse(self) -> None:
        driver = FakeCudaDriver()
        lease = lease_module.DualGpuLease(driver, (0, 1))
        checks: list[str] = []
        lease.acquire(lambda: checks.append("checked"))
        lease.close()
        self.assertEqual(checks, ["checked", "checked"])
        self.assertEqual(
            driver.events,
            [
                "initialize",
                ("acquire", 0, 1),
                ("acquire", 1, 1),
                ("release", 1),
                ("release", 0),
            ],
        )

    def test_configured_allocation_bytes_propagate_to_both_devices(self) -> None:
        driver = FakeCudaDriver()
        lease = lease_module.DualGpuLease(driver, (0, 1), allocation_bytes=4096)
        lease.acquire(lambda: None)
        lease.close()
        self.assertIn(("acquire", 0, 4096), driver.events)
        self.assertIn(("acquire", 1, 4096), driver.events)

    def test_same_pgid_worker_shrinks_reservation_exactly_once(self) -> None:
        driver = FakeCudaDriver()
        lease = lease_module.DualGpuLease(driver, (0, 1), allocation_bytes=4096)
        lease.acquire(lambda: None)
        state = lease_module.HandoffState(4096, 4096)
        snapshot = lease_module.OwnershipSnapshot(
            {0: "a", 1: "b"}, (("a", 17), ("b", 17), ("a", 23), ("b", 23)), ()
        )
        with mock.patch.object(os, "getpgid", return_value=5):
            self.assertTrue(
                state.observe(snapshot, owner_pgid=5, lease_pid=17, lease=lease)
            )
            self.assertFalse(
                state.observe(snapshot, owner_pgid=5, lease_pid=17, lease=lease)
            )
        self.assertEqual(
            [event for event in driver.events if isinstance(event, tuple) and event[0] == "replace"],
            [("replace", 0, 1), ("replace", 1, 1)],
        )
        self.assertEqual(state.current_bytes_per_gpu, 1)
        self.assertEqual(state.same_pgid_worker_pids, (23,))
        self.assertIsNotNone(state.handoff_at_utc)

    def test_no_shrink_without_additional_same_pgid_worker(self) -> None:
        driver = FakeCudaDriver()
        lease = lease_module.DualGpuLease(driver, (0, 1), allocation_bytes=4096)
        lease.acquire(lambda: None)
        state = lease_module.HandoffState(4096, 4096)
        only_helper = lease_module.OwnershipSnapshot(
            {0: "a", 1: "b"}, (("a", 17), ("b", 17)), ()
        )
        self.assertFalse(state.observe(only_helper, owner_pgid=5, lease_pid=17, lease=lease))
        self.assertFalse(any(event[0] == "replace" for event in driver.events if isinstance(event, tuple)))
        self.assertEqual(state.current_bytes_per_gpu, 4096)

    def test_handoff_readiness_metadata_records_initial_current_time_and_workers(self) -> None:
        state = lease_module.HandoffState(4096, 1, "2026-08-31T10:00:00Z", (23, 29))
        payload = lease_module.readiness_payload(
            devices=(0, 1),
            owner_pgid=5,
            parent_pid=11,
            lease_pid=17,
            snapshot=lease_module.OwnershipSnapshot({0: "a", 1: "b"}, (), (41,)),
            state=state,
            ready_at_utc="2026-08-31T09:59:00Z",
        )
        self.assertEqual(payload["allocation_initial_bytes_per_gpu"], 4096)
        self.assertEqual(payload["allocation_current_bytes_per_gpu"], 1)
        self.assertEqual(payload["handoff_at_utc"], "2026-08-31T10:00:00Z")
        self.assertEqual(payload["same_pgid_worker_pids"], [23, 29])

    def test_foreign_pid_still_fails_closed_before_handoff(self) -> None:
        snapshot = lease_module.OwnershipSnapshot(
            {0: "a", 1: "b"}, (("a", 17), ("b", 17), ("a", 23), ("b", 29)), ()
        )
        with mock.patch.object(os, "getpgid", side_effect=lambda pid: {17: 5, 23: 5, 29: 6}[pid]):
            with self.assertRaisesRegex(lease_module.LeaseViolation, "foreign compute"):
                lease_module.validate_snapshot(
                    snapshot,
                    devices=(0, 1),
                    owner_pgid=5,
                    lease_pid=17,
                    require_lease=True,
                )

    def test_cli_allocation_default_remains_one_byte(self) -> None:
        parser = lease_module.build_parser()
        args = parser.parse_args(
            [
                "--ready-file", "ready",
                "--contention-marker", "contention",
                "--expected-pgid", "1",
                "--expected-parent-pid", "1",
            ]
        )
        self.assertEqual(args.allocation_bytes, 1)

    def test_partial_acquisition_is_cleaned_before_error_escapes(self) -> None:
        driver = FakeCudaDriver(fail_on=1)
        lease = lease_module.DualGpuLease(driver, (0, 1))
        with self.assertRaises(lease_module.LeaseError):
            lease.acquire(lambda: None)
        self.assertIn(("release", 0), driver.events)
        self.assertEqual(lease.leases, [])

    def test_ready_publication_is_atomic_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".ready"
            lease_module.atomic_write_json(path, {"pid": 17, "devices": [0, 1]})
            self.assertEqual(json.loads(path.read_text()), {"pid": 17, "devices": [0, 1]})
            self.assertEqual(list(path.parent.glob(f".{path.name}.*")), [])

    def test_contention_marker_never_overwrites_first_witness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".contention-abort"
            lease_module.write_contention_marker(path, "first", 9)
            lease_module.write_contention_marker(path, "second", 9)
            self.assertIn("first", path.read_text())
            self.assertNotIn("second", path.read_text())


class CampaignStaticSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.driver = DRIVER_PATH.read_text()
        cls.supervisor = SUPERVISOR_PATH.read_text()
        cls.helper = HELPER_PATH.read_text()

    def test_shell_scripts_parse_without_execution(self) -> None:
        for script in (DRIVER_PATH, SUPERVISOR_PATH):
            subprocess.run(["bash", "-n", str(script)], check=True)

    def test_atomic_lease_precedes_guard_and_immediate_campaign_start(self) -> None:
        start = self.driver.index("\nstart_gpu_lease\n")
        guard = self.driver.index("\nguard_exclusive_window &\n")
        validate = self.driver.index("\nvalidate_leased_quiet_window\n")
        campaign = self.driver.index('\ncd "$REPO/research/kv-transfer"\n')
        self.assertLess(start, guard)
        self.assertLess(guard, validate)
        self.assertLess(validate, campaign)
        self.assertIn("local required_quiet_checks=1", self.driver)
        self.assertIn("continuous guards remain active", self.driver)

    def test_cleanup_and_guards_include_lease_without_foreign_kills(self) -> None:
        self.assertIn('kill "$LEASE_PID"', self.driver)
        self.assertIn('wait "$LEASE_PID"', self.driver)
        self.assertIn('rm -f "$LEASE_READY"', self.driver)
        self.assertIn('process_pgid" != "$owner_pgid"', self.driver)
        self.assertIn("compute_pid_disappeared_during_pgid_lookup", self.driver)
        self.assertIn('kill -TERM -- "-$owner_pgid"', self.driver)
        self.assertNotIn('kill "$pid"', self.driver)
        self.assertNotIn('kill -9', self.driver.lower())

    def test_parked_schedulers_are_observed_but_never_gate_or_terminate(self) -> None:
        self.assertIn("parked schedulers (non-owning)", self.driver)
        self.assertIn("parked schedulers observed (non-owning)", self.driver)
        self.assertIn('elif [[ -z "$compute" ]]; then', self.driver)
        self.assertNotIn('[[ -z "$compute" && -z "$schedulers" ]]', self.driver)
        self.assertNotIn("scheduler_ownership_query_failed", self.driver)
        self.assertNotIn("external_scheduler_pids=", self.driver)
        self.assertNotIn("external bash -s schedulers present", self.helper)

    def test_supervisor_preserves_separate_audio_process_group(self) -> None:
        self.assertIn('setsid bash "$DRIVER" &', self.supervisor)
        self.assertIn('CHILD_PGID=$CHILD_PID', self.supervisor)
        self.assertIn('kill -TERM -- "-$CHILD_PGID"', self.supervisor)
        self.assertIn('kill -KILL -- "-$CHILD_PGID"', self.supervisor)
        self.assertIn('pgrep -g "$CHILD_PGID"', self.supervisor)
        self.assertLess(
            self.supervisor.index("  terminate_child_group\n", self.supervisor.index('wait "$CHILD_PID"')),
            self.supervisor.index('  if [[ -f "$RUN/.contention-abort" ]]'),
        )
        self.assertNotIn("pkill", self.supervisor)

    def test_supervisor_drains_term_ignoring_child_before_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir)
            run = home / "ultravox_campaign" / "overnight-audio-20260831"
            run.mkdir(parents=True)
            driver = run / "run_remote_campaign.sh"
            driver.write_text(
                "\n".join(
                    (
                        "#!/usr/bin/env bash",
                        "set -eu",
                        f'RUN="{run}"',
                        'touch "$RUN/driver.log"',
                        'if [[ ! -f "$RUN/first-attempt" ]]; then',
                        '  touch "$RUN/first-attempt"',
                        f"  {sys.executable} -c 'import signal,time; signal.signal(signal.SIGHUP, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)' &",
                        '  echo $! > "$RUN/orphan.pid"',
                        "  sleep 0.2",
                        '  echo simulated_contention > "$RUN/.contention-abort"',
                        "  exit 143",
                        "fi",
                        'echo "{}" > "$RUN/selection-summary.json"',
                    )
                )
                + "\n"
            )
            driver.chmod(0o755)
            bin_dir = home / "bin"
            bin_dir.mkdir()
            setsid = bin_dir / "setsid"
            setsid.write_text(
                f"#!{sys.executable}\n"
                "import os, sys\n"
                "os.setsid()\n"
                "os.execvp(sys.argv[1], sys.argv[1:])\n"
            )
            setsid.chmod(0o755)
            environment = os.environ.copy()
            environment["HOME"] = str(home)
            environment["PATH"] = f"{bin_dir}:{environment['PATH']}"

            result = subprocess.run(
                ["bash", str(SUPERVISOR_PATH)],
                env=environment,
                capture_output=True,
                text=True,
                timeout=25,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            orphan_pid = int((run / "orphan.pid").read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(orphan_pid, 0)
            self.assertTrue((run / "selection-summary.json").is_file())
            quarantines = tuple(run.glob("failed-contention-*"))
            self.assertEqual(len(quarantines), 1)
            self.assertTrue((quarantines[0] / "contention-abort.txt").is_file())

    def test_helper_stays_minimal_and_does_not_import_model_runtimes(self) -> None:
        self.assertIn("cuMemAlloc", self.helper)
        self.assertIn("allocation), allocation_bytes", self.helper)
        self.assertIn("--allocation-bytes", self.driver)
        self.assertIn("16 * 1024 * 1024 * 1024", self.driver)
        self.assertIn('"allocation_initial_bytes_per_gpu": state.initial_bytes_per_gpu', self.helper)
        self.assertIn('"allocation_current_bytes_per_gpu": state.current_bytes_per_gpu', self.helper)
        for forbidden in ("import torch", "import transformers", "import numpy"):
            self.assertNotIn(forbidden, self.helper)


if __name__ == "__main__":
    unittest.main()
