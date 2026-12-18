"""Trace UART status timing through the existing shadow-only serial probe.

Run from the workstation package or copy beside NX diagnostics. This tool
never loads an Actor and permits only shadow HELLO and STOP transmissions.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time


def summarize(rows):
    if len(rows) < 2:
        return {'status_frames_traced': len(rows), 'timing_available': False}
    host = [b['elapsed_s'] - a['elapsed_s'] for a, b in zip(rows, rows[1:])]
    device = [((b['device_time_us'] - a['device_time_us']) & 0xffffffff) / 1000.
              for a, b in zip(rows, rows[1:])]
    sequence = [(b['sequence'] - a['sequence']) & 0xffffffff
                for a, b in zip(rows, rows[1:])]
    span = rows[-1]['elapsed_s'] - rows[0]['elapsed_s']
    device_span = ((rows[-1]['device_time_us'] - rows[0]['device_time_us']) & 0xffffffff) / 1.e6
    return dict(status_frames_traced=len(rows), timing_available=True,
        first_status_delay_s=rows[0]['elapsed_s'], last_status_elapsed_s=rows[-1]['elapsed_s'],
        host_stream_span_s=span, device_stream_span_s=device_span,
        device_clock_rate_relative_to_host=device_span/span if span > 0 else None,
        stream_frame_rate_Hz=(len(rows)-1)/span if span > 0 else None,
        host_gap_median_ms=statistics.median(host)*1000., host_gap_max_ms=max(host)*1000.,
        host_gaps_over20ms=sum(v > .020 for v in host),
        device_gap_median_ms=statistics.median(device), device_gap_max_ms=max(device),
        device_gap_histogram_ms=dict(sorted(Counter(device).items())),
        missing_sequence_numbers=sum(v-1 for v in sequence if 0 < v < 0x80000000),
        repeated_or_reordered_sequence_pairs=sum(not 0 < v < 0x80000000 for v in sequence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--contract', required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--baudrate', type=int, default=2000000)
    parser.add_argument('--duration', type=float, default=30.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'Keep previous physical probe records'
    sys.path.insert(0, str(args.project.resolve()))
    from wheelleg_deploy.serial_probe import probe_serial_link
    from wheelleg_deploy.transport import SerialTransport
    from wheelleg_deploy.wire import BinaryCodec, HELLO, STOP, STATUS, HELLO_BODY, read_status

    rows, transmitted = [], []
    started = time.monotonic()

    class TracedTransport:
        def __init__(self, config):
            self.serial = SerialTransport(config)
            self.decoder = BinaryCodec()
            self.session = None

        def write(self, data):
            packets = BinaryCodec().feed(data)
            if len(packets) != 1 or packets[0].kind not in (HELLO, STOP):
                raise ValueError('Timing probe permits only HELLO and STOP')
            packet = packets[0]
            if packet.kind == HELLO:
                digest, mode = HELLO_BODY.unpack(packet.payload)
                if mode != 0 or digest.hex() != args.contract.lower():
                    raise ValueError('Shadow HELLO with the explicit contract required')
                self.session = packet.session
            transmitted.append(packet.kind)
            return self.serial.write(data)

        def read(self):
            data = self.serial.read()
            elapsed = time.monotonic() - started
            for packet in self.decoder.feed(data):
                if packet.kind == STATUS and packet.session == self.session:
                    contract, flags, applied, _, _ = read_status(packet)
                    if contract == args.contract.lower():
                        if len(rows) >= 25000:
                            raise RuntimeError('Bounded diagnostic trace limit reached')
                        rows.append(dict(elapsed_s=elapsed, sequence=packet.sequence,
                            device_time_us=packet.time_us, flags=flags,
                            last_applied_torque_sequence=applied))
            return data

        def close(self):
            self.serial.close()

    result = probe_serial_link(args.port, args.baudrate, args.contract,
        duration_s=args.duration, transport_factory=TracedTransport)
    assert result['accepted_status_frames'] == len(rows)
    result.update(at=datetime.now(timezone.utc).isoformat(), timing=summarize(rows),
        transmitted_packet_types=transmitted, frame_trace=rows,
        timing_trace_does_not_verify_real_sensor_alignment_or_motor_execution=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items()
        if key not in ('frame_trace', 'last_status')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
