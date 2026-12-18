"""Confirm the NX network change through a newly authenticated SSH connection."""
import argparse
import json
from pathlib import Path
import subprocess
import time

REMOTE_CHECK = r'''
import json,subprocess
from pathlib import Path
p=Path.home()/'clt_rl/network/static_ip_status.json'
if not p.exists():
 print(json.dumps({'status':'not_prepared'}));raise SystemExit(0)
s=json.loads(p.read_text())
if s['status']=='waiting_for_new_ssh_confirmation':
 plan=json.loads((p.parent/'static_ip_plan.json').read_text());uid=plan['connection_uuid']
 def get(args):return subprocess.check_output(args,text=True).strip()
 assert get(['nmcli','-g','ipv4.method','connection','show','uuid',uid])=='manual'
 assert get(['nmcli','-g','ipv4.addresses','connection','show','uuid',uid])==plan['address']
 assert get(['nmcli','-g','ipv4.gateway','connection','show','uuid',uid])==plan['gateway']
 assert get(['nmcli','-g','GENERAL.CON-UUID','device','show',plan['interface']])==uid
 assert get(['nmcli','-g','connection.autoconnect','connection','show','uuid',uid])=='yes'
 assert get(['systemctl','is-enabled','ssh'])=='enabled'
 address,prefix=plan['address'].split('/')
 live=json.loads(get(['ip','-j','address','show','dev',plan['interface']]))
 assert any(a.get('local')==address and a.get('prefixlen')==int(prefix) for a in live[0]['addr_info'])
 confirm=Path(s['confirmation_file'])
 if not confirm.exists():confirm.write_text(s['confirmation_token']+'\n');confirm.chmod(0o600)
 else:assert confirm.read_text().strip()==s['confirmation_token']
 print(json.dumps({'status':'confirmation_sent','transaction':s['transaction'],'address':plan['address']}))
elif s['status']=='committed':
 print(json.dumps({'status':'committed','transaction':s['transaction'],'address':s['address']}))
else:print(json.dumps({'status':s['status'],'transaction':s['transaction']}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='clt-nx')
    parser.add_argument('--timeout', type=float, default=600.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    deadline = time.monotonic()+args.timeout
    previous = None
    print('Independent SSH verifier ready; waiting for the root network worker.', flush=True)
    while time.monotonic() < deadline:
        try:
            result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',
                args.host,'python3','-'],input=REMOTE_CHECK,capture_output=True,text=True,timeout=15.)
            if result.returncode == 0:
                state = json.loads(result.stdout)
                if state != previous:
                    print(json.dumps(state),flush=True)
                    previous = state
                if state['status'] == 'committed':
                    state.update(new_authenticated_SSH_connection_verified=True,host=args.host)
                    with args.output.open('x') as stream:json.dump(state,stream,indent=2)
                    return
        except (OSError,ValueError,subprocess.TimeoutExpired):
            pass
        time.sleep(2.)
    raise SystemExit('No independently verified committed network change before timeout.')


if __name__ == '__main__':
    main()
