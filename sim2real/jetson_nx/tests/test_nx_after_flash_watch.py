import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("watch_after_flash", Path(__file__).resolve().parents[1]/"tools/watch_uart4_after_flash.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AfterFlashWatchTests(unittest.TestCase):
    def test_missing_device_is_bounded_and_never_claimed_as_link(self):
        now = [0.]
        def probe(duration):
            now[0] += duration
            raise OSError("no USB device")
        with tempfile.TemporaryDirectory() as temp:
            result = MODULE.watch(probe, Path(temp)/"run", timeout_s=12., window_s=5.,
                interval_s=1., clock=lambda: now[0], sleep=lambda value: now.__setitem__(0, now[0]+value))
            self.assertEqual(result["status"], "timeout_without_verified_protocol_link")
            self.assertEqual(result["attempts"], 2)
            self.assertLessEqual(result["elapsed_s"], 12.)
            self.assertFalse(result["closed_loop_control_validated"])

    def test_diagnostic_stream_verifies_protocol_without_claiming_sensor_alignment(self):
        now = [0.]
        def probe(duration):
            now[0] += duration
            return dict(status_stream_received=True, accepted_status_frames=998,
                        duration_s=duration, sensor_valid_status_frames=0,
                        inference_executed=False, torque_packets_sent=0)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"run"
            result = MODULE.watch(probe, output, timeout_s=30., clock=lambda: now[0])
            self.assertEqual(result["status"], "protocol_link_verified")
            self.assertFalse(result["sensors_reported_valid"])
            self.assertFalse(result["closed_loop_control_validated"])
            self.assertEqual(json.loads((output/"status.json").read_text())["attempts"], 1)

    def test_corrupt_or_faulted_stream_cannot_pass(self):
        for bad in ["parser_rejected_frames", "wrong_contract_frames", "fault_status_frames",
                    "repeated_or_reordered_frames", "execution_active_seen"]:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as temp:
                now = [0.]
                def probe(duration):
                    now[0] += duration
                    return dict(status_stream_received=True, accepted_status_frames=998,
                                duration_s=duration, **{bad: 1})
                result = MODULE.watch(probe, Path(temp)/"run", timeout_s=5., clock=lambda: now[0])
                self.assertEqual(result["status"], "timeout_without_verified_protocol_link")


if __name__ == "__main__":
    unittest.main()
