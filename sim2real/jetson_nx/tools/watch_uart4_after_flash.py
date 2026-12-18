"""Bounded shadow-only UART handshake monitoring during MCU build/flash.

Separate from the controller: no Actor, TORQUE command or execution permission.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time


def watch(probe, output, *, timeout_s=1800., window_s=5., interval_s=1.,
          clock=time.monotonic, sleep=time.sleep):
    for value in (timeout_s, window_s, interval_s):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Finite time limits required")
    if not 0 < window_s <= 120 or not window_s <= timeout_s <= 3600 or not 0 <= interval_s <= 60:
        raise ValueError("Invalid monitoring time limits")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started, attempts = clock(), 0

    def save(state):
        state.update(attempts=attempts, elapsed_s=clock()-started,
                     inference_executed=False, torque_packets_sent=0,
                     closed_loop_control_validated=False)
        pending = output/"status.json.pending"
        pending.write_text(json.dumps(state, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        pending.replace(output/"status.json")
        return state

    save(dict(status="waiting_for_MCU_status"))
    while clock()-started+window_s <= timeout_s:
        attempts += 1
        try:
            result = probe(window_s)
        except OSError as error:
            result = dict(status="port_unavailable", error_type=type(error).__name__, error=str(error))
        if result.get("inference_executed", False) or result.get("torque_packets_sent", 0):
            raise RuntimeError("Diagnostic probe must never run inference or send TORQUE")
        with (output/"attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(attempt=attempts, result=result), ensure_ascii=False)+"\n")
        frames = result.get("accepted_status_frames", 0)
        rate = frames / max(result.get("duration_s", window_s), .001)
        clean = (result.get("status_stream_received", False) and frames >= 100
                 and all(result.get(key, 0) == 0 for key in (
                     "parser_rejected_frames", "wrong_session_frames", "wrong_contract_frames",
                     "invalid_payload_frames", "repeated_or_reordered_frames", "fault_status_frames"))
                 and not result.get("execution_active_seen", False))
        state = dict(status="waiting_for_MCU_status", last_probe=result,
                     received_status_rate_hz=rate)
        if clean and 180. <= rate <= 220.:
            telemetry = result.get("sensor_valid_status_frames", 0) == frames
            state.update(status="protocol_link_verified", sensors_reported_valid=telemetry,
                         sensor_alignment_and_real_output_still_require_verification=True)
            return save(state)
        save(state)
        remaining = timeout_s-(clock()-started)
        if remaining > 0:
            sleep(min(interval_s, remaining))
    return save(dict(status="timeout_without_verified_protocol_link"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path("bundles/selected_nx_policy"))
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, default=2000000)
    parser.add_argument("--timeout", type=float, default=1800.)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    sys.path.insert(0, str(project))
    from wheelleg_deploy.serial_probe import probe_serial_link
    from wheelleg_deploy.transport import SerialTransport
    # Read the frozen contract only. Do not construct or run a policy.
    bundle = args.bundle if args.bundle.is_absolute() else project/args.bundle
    contract = json.loads((bundle/"manifest.json").read_text())["contract_sha256"]

    def exclusive_transport(config):
        import fcntl
        import termios
        transport = SerialTransport(config)
        try:
            # Kernel exclusive mode prevents another controller opening the
            # device during a probe. Close releases it at the end of the window.
            fcntl.ioctl(transport.port.fileno(), termios.TIOCEXCL)
        except BaseException:
            transport.close()
            raise
        original_close = transport.close
        def close():
            try:
                if transport.port.is_open:
                    fcntl.ioctl(transport.port.fileno(), termios.TIOCNXCL)
            finally:
                original_close()
        transport.close = close
        return transport

    import signal
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = watch(lambda duration: probe_serial_link(args.port, args.baudrate, contract,
                       duration_s=duration, transport_factory=exclusive_transport),
                       args.output_dir.expanduser(), timeout_s=args.timeout)
    except KeyboardInterrupt:
        # probe_serial_link's finally sends STOP and closes the device first.
        path = args.output_dir.expanduser()/"status.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        result.update(status="stopped_before_verification", inference_executed=False,
                      torque_packets_sent=0, closed_loop_control_validated=False)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 130
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["status"] == "protocol_link_verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
