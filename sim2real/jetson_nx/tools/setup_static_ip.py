"""Apply a reviewed NetworkManager IPv4 plan with an independent rollback timer.

Run `launch` once with sudo. A separate root worker applies the settings; a new
SSH session must verify them and write the confirmation token within 120 s.
No password, Wi-Fi secret, motor service or policy is read or changed here.
"""
import argparse
import datetime
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import shutil
import subprocess
import sys
import time
import uuid

BASE = Path('/var/lib/clt-nx-network')
FIELDS = ('ipv4.method', 'ipv4.addresses', 'ipv4.gateway', 'ipv4.dns',
          'ipv4.ignore-auto-dns', 'connection.autoconnect', 'connection.autoconnect-retries')


def command(args, check=True):
    return subprocess.run(args, check=check, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C'))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data, mode=0o600):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.chmod(mode)
    temporary.replace(path)


def publish(directory, state):
    write(directory/'state.json', state)
    public = {key: state[key] for key in ('status', 'transaction', 'interface', 'address',
              'gateway', 'dns', 'confirmation_file', 'confirmation_token')}
    public['automatic_rollback_s'] = 120
    if 'error' in state:
        public['error'] = state['error']
    write(Path(state['confirm_dir'])/'static_ip_status.json', public, 0o644)


def settings(connection_uuid):
    return {key: command(['nmcli', '-g', key, 'connection', 'show', 'uuid',
                          connection_uuid]).stdout.strip() for key in FIELDS}


def modify(connection_uuid, values):
    args = ['nmcli', 'connection', 'modify', 'uuid', connection_uuid]
    for key, value in values.items():
        args.extend((key, value))
    command(args)


def launch(plan):
    assert os.geteuid() == 0, 'Run launch with sudo'
    user = pwd.getpwnam(os.environ['SUDO_USER'])
    interface = plan['interface']
    assert re.fullmatch(r'[A-Za-z0-9_.:-]+', interface)
    connection_uuid = str(uuid.UUID(plan['connection_uuid']))
    address = ipaddress.IPv4Interface(plan['address'])
    assert ipaddress.IPv4Address(plan['gateway']) in address.network
    assert plan['dns'] and all(ipaddress.ip_address(value) for value in plan['dns'])
    assert command(['nmcli', '-g', 'GENERAL.CON-UUID', 'device', 'show', interface]).stdout.strip() == connection_uuid
    confirm_dir = Path(plan['confirm_dir']).resolve()
    assert confirm_dir.is_dir() and confirm_dir.stat().st_uid == user.pw_uid
    transaction = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory = BASE/transaction
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    helper = directory/'helper.py'
    shutil.copyfile(Path(__file__).resolve(), helper)
    helper.chmod(0o700)
    state = dict(plan, connection_uuid=connection_uuid, status='prepared', transaction=transaction,
        owner_uid=user.pw_uid, before=settings(connection_uuid),
        confirmation_file=str(confirm_dir/('confirm_'+transaction+'.txt')),
        confirmation_token=secrets.token_hex(24), rollback_unit='clt-nx-ip-rollback-'+transaction)
    publish(directory, state)
    command(['systemd-run', '--collect', '--unit=clt-nx-ip-apply-'+transaction,
             '/usr/bin/python3', str(helper), 'worker', '--state-dir', str(directory)])
    print(json.dumps(dict(status='worker_started', address=state['address'],
        status_file=str(confirm_dir/'static_ip_status.json'), rollback_timeout_s=120), indent=2))


def rollback(directory):
    with (directory/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(directory/'state.json')
        if state['status'] in ('committed', 'rolled_back'):
            return
        modify(state['connection_uuid'], state['before'])
        command(['nmcli', '--wait', '20', 'connection', 'up', 'uuid', state['connection_uuid']])
        state['status'] = 'rolled_back'
        publish(directory, state)


def worker(directory):
    state = read(directory/'state.json')
    helper = directory/'helper.py'
    unit = state['rollback_unit']
    command(['systemd-run', '--unit='+unit, '--on-active=120s', '--timer-property=AccuracySec=1s',
             '/usr/bin/python3', str(helper), 'rollback', '--state-dir', str(directory)])
    try:
        modify(state['connection_uuid'], {
            'ipv4.method': 'manual', 'ipv4.addresses': state['address'],
            'ipv4.gateway': state['gateway'], 'ipv4.dns': ','.join(state['dns']),
            'ipv4.ignore-auto-dns': 'yes', 'connection.autoconnect': 'yes',
            'connection.autoconnect-retries': '0'})
        reapplied = command(['nmcli', '--wait', '15', 'device', 'reapply', state['interface']], check=False)
        if reapplied.returncode:
            command(['nmcli', '--wait', '20', 'connection', 'up', 'uuid', state['connection_uuid']])
        command(['systemctl', 'enable', 'ssh'])
        state['status'] = 'waiting_for_new_ssh_confirmation'
        publish(directory, state)
        deadline = time.monotonic()+95.
        confirm = Path(state['confirmation_file'])
        while time.monotonic() < deadline:
            if (confirm.is_file() and not confirm.is_symlink()
                    and confirm.stat().st_uid == state['owner_uid']
                    and confirm.read_text().strip() == state['confirmation_token']):
                with (directory/'lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    assert read(directory/'state.json')['status'] == 'waiting_for_new_ssh_confirmation'
                    current = settings(state['connection_uuid'])
                    assert current['ipv4.method'] == 'manual' and current['ipv4.addresses'] == state['address']
                    command(['systemctl', 'stop', unit+'.timer'])
                    state['status'] = 'committed'
                    publish(directory, state)
                return
            time.sleep(.5)
        state['status'] = 'awaiting_automatic_rollback'
        publish(directory, state)
    except Exception as error:
        state['status'] = 'apply_failed_rolling_back'
        state['error'] = str(error)
        publish(directory, state)
        rollback(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'worker', 'rollback'))
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--state-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        if args.plan is None:
            parser.error('--plan is required')
        launch(read(args.plan))
    else:
        assert os.geteuid() == 0
        directory = args.state_dir.resolve()
        assert directory.parent == BASE and directory.stat().st_uid == 0
        (worker if args.action == 'worker' else rollback)(directory)


if __name__ == '__main__':
    main()
