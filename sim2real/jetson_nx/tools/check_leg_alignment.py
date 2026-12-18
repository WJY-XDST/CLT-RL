#!/usr/bin/env python3
"""Capture existing UART STATUS for manual AE-axis alignment checks only."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wheelleg_deploy.alignment import describe_frame
from wheelleg_deploy.numpy_policy import NumpyPolicy
from wheelleg_deploy.serial_interface import open_robot_serial


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bundle',required=True,type=Path)
    cli.add_argument('--port',required=True)
    cli.add_argument('--baudrate',type=int,default=2000000)
    cli.add_argument('--seconds',type=float,default=15.)
    cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args()
    if not 0<args.seconds<=600:
        cli.error('--seconds must be in0..600')
    policy=NumpyPolicy(args.bundle) # Validates metadata/contract, never calls Actor.
    with args.output.open('x',encoding='utf-8',buffering=1) as log:
        interface=open_robot_serial(args.port,args.baudrate,
            policy.metadata['contract_sha256'],execute=False)
        try:
            start=time.monotonic();next_print=start
            while time.monotonic()-start<args.seconds:
                frame=interface.receive_observation()
                if frame is not None:
                    record=describe_frame(frame,policy.cfg)
                    log.write(json.dumps(record,allow_nan=False)+'\n')
                    if time.monotonic()>=next_print:
                        print(json.dumps(record,ensure_ascii=False,allow_nan=False))
                        next_print=time.monotonic()+.2
                time.sleep(.001)
        finally:
            interface.close() # Only shadow HELLO and final STOP; no TORQUE packet.


if __name__=='__main__':
    main()
