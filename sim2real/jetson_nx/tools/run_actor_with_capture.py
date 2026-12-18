"""Run MCU-owned RL execution with simultaneous UART and ACTION recording."""

import argparse
import fcntl
import json
from pathlib import Path
import signal
import termios
import time

from wheelleg_deploy.actor_link import ActorStream
from wheelleg_deploy.numpy_policy import NumpyPolicy
from wheelleg_deploy.transport import SerialTransport


class RecordedSerial(SerialTransport):
    def __init__(self, port, directory):
        self.directory = directory
        self.rx = self.tx = None
        self.started = 0.0
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        super().__init__({"port": port, "baudrate": 2000000})
        try:
            fcntl.ioctl(self.port.fileno(), termios.TIOCEXCL)
        except OSError:
            super().close()
            raise

    def record(self, data, *, action=False):
        if not data:
            return
        now = time.monotonic()
        if self.rx is None or now - self.started >= 60.0:
            self.close_files()
            stamp = time.time_ns()
            self.rx = (self.directory / f"{stamp}_uart8.utst").open("xb")
            self.tx = (self.directory / f"{stamp}_actions.utst").open("xb")
            self.started = now
            for old in sorted(self.directory.glob("*_uart8.utst"))[:-30]:
                old.with_name(old.name.replace("_uart8", "_actions")).unlink(missing_ok=True)
                old.unlink()
        (self.tx if action else self.rx).write(data)

    def read(self, count=4096):
        data = super().read(count)
        self.record(data)
        return data

    def write(self, packet):
        sent = super().write(packet)
        self.record(packet, action=True)
        return sent

    def flush_recording(self):
        if self.rx is not None:
            self.rx.flush()
            self.tx.flush()

    def close_files(self):
        for file in (self.rx, self.tx):
            if file is not None:
                file.close()
        self.rx = self.tx = None

    def close(self):
        try:
            self.close_files()
        finally:
            try:
                fcntl.ioctl(self.port.fileno(), termios.TIOCNXCL)
            finally:
                super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--record-dir", required=True, type=Path)
    parser.add_argument("--vx-estimator", type=Path, help="Five-frame forward-speed estimator weights")
    args = parser.parse_args()
    policy = NumpyPolicy(args.bundle)
    velocity_estimator = None
    if args.vx_estimator is not None:
        from wheelleg_deploy.velocity_estimator import HistoryVelocityEstimator
        velocity_estimator = HistoryVelocityEstimator(args.vx_estimator, policy)
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    transport = RecordedSerial(args.port, args.record_dir)
    try:
        # This entry point is explicitly used for operator-authorized robot tests.
        # ActorStream still sends only for a fresh, ready, matching MCU observation.
        stream = ActorStream(policy, transport, reply=True, velocity_estimator=velocity_estimator)
        started = last_observation_at = last_report_at = time.monotonic()
        previous_observation = None
        previous_replies = 0
        print(json.dumps({"actor_updates": policy.metadata["actual_updates"], "record_dir": str(args.record_dir),
                          "velocity_source": "history_encoder" if stream.velocity_estimator else "mcu"}), flush=True)
        while running:
            stream.step()
            now = time.monotonic()
            if stream.last_observation != previous_observation:
                previous_observation = stream.last_observation
                last_observation_at = now
            if now - last_observation_at >= 1.0:
                # Reopen with a new stream after an MCU reboot or disconnected USB.
                raise TimeoutError("No new MCU observation for one second")
            if now - last_report_at >= 2.0:
                transport.flush_recording()
                rate = (stream.sequence - previous_replies) / (now - last_report_at)
                print(json.dumps({"uptime_s": round(now - started, 1), "mcu_ready": stream.ready,
                                  "action_frames": stream.sequence, "action_hz": round(rate, 1),
                                  "rx_crc_errors": stream.codec.crc_errors}), flush=True)
                last_report_at, previous_replies = now, stream.sequence
    finally:
        transport.close()


if __name__ == "__main__":
    main()
