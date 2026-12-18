"""Offline ABI checks for the current H723 and H750 Fudan PD cores."""
from pathlib import Path
import json
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from wheelleg_deploy.actor_link import ACTION_KIND
from wheelleg_deploy.fudan_policy import FudanPolicy, FORMAT
from wheelleg_deploy.hardware_pd import _frame


ROOT = Path(__file__).resolve().parents[2]
BOARDS = [ROOT / 'h723', ROOT / 'h750/series_balance_rtos']

HARNESS = r"""
#include <stdio.h>
#include "rl_pd_config.h"
int main(void) {
    RL_PD pd;
    uint8_t packet[RL_PD_ACTION_BYTES];
    float feedback[18] = {1,-2,3, .05f,.02f,-.99f, .1f,.2f,.3f,.4f, 1,2,3,4, 0,0, 5,6};
    float cmd[3] = {.4f,-.2f,.3f};
    float q[6] = {0}, dq[6] = {0}, obs[RL_ACTOR_OBSERVATION_SIZE];
    if (fread(packet, 1, sizeof(packet), stdin) != sizeof(packet)) return 1;
    RL_PDInit(&pd, &clt_pd_config);
    if (!RL_PDAcceptAction(&pd, &clt_actor_config, packet, 100, 30)) return 2;
    if (RL_PDAcceptAction(&pd, &clt_actor_config, packet, 101, 30)) return 3;
    RL_PDBuildObservation(&clt_actor_config, feedback, cmd, pd.action, obs);
    if (!RL_PDCompute(&pd, q, dq, 130)) return 4;
    fwrite(obs, sizeof(float), RL_ACTOR_OBSERVATION_SIZE, stdout);
    fwrite(pd.effort, sizeof(float), 6, stdout);
    if (RL_PDCompute(&pd, q, dq, 131)) return 5;
    return 0;
}
"""


BUNDLE = Path(__file__).resolve().parents[1] / 'bundles/selected_nx_policy'


class FudanArchiveTests(unittest.TestCase):
    def test_history_and_action_reset(self):
        if not (BUNDLE / 'manifest.json').is_file() or json.loads((BUNDLE / 'manifest.json').read_text())['format'] != FORMAT:
            self.skipTest('Fudan bundle required')
        config = json.loads((BUNDLE.parents[1] / 'config/parking_trim.json').read_text())
        policy = FudanPolicy(BUNDLE, parking_config=config)
        frame = np.zeros(25, np.float32)
        frame[5], frame[8] = -1., 1.5
        action = policy.inference(frame, 10)
        self.assertEqual(len(action), 6)
        self.assertTrue(np.isfinite(action).all())
        other = frame.copy()
        other[0] = .25
        policy.inference(other, 20)
        np.testing.assert_array_equal(policy.history[-1], other)
        np.testing.assert_allclose(policy.inference(frame, 50), action, atol=1e-6)
        np.testing.assert_array_equal(policy.history, np.tile(frame, (5, 1)))


class FudanFirmwareTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc') and (ROOT / 'h723').is_dir(), 'Workstation C compiler and firmware required')
    def test_action_frame_observation_pd_and_expiry(self):
        action = [.2, -.1, 1., -.3, .4, -2.]
        packet = _frame(ACTION_KIND, 12, 100, bytes(32) + struct.pack('<III6f', 7, 8, 90, *action))
        self.assertEqual(len(packet), 88)
        offsets = np.array([-.0707452938, -.0336936327, .0707452938, .0336936327])
        expected = np.r_[[.25, -.5, .75, .05, .02, -.99, .8, -.05, 1.5],
                         [.1, .2, .3, .4] - offsets, [.05, .1, .25, .15, .2, .3], action]
        effort = 20 * (offsets + .5 * np.array(action)[[0, 1, 3, 4]])
        with tempfile.TemporaryDirectory() as temp:
            harness = Path(temp) / 'check.c'
            harness.write_text(HARNESS)
            exe = Path(temp) / 'check'
            for board in BOARDS:
                with self.subTest(board=board.name):
                    source = board / 'control'
                    subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-DCLT_FUDAN_VXYZ',
                                    '-I' + str(source), str(harness), str(source / 'rl_pd.c'),
                                    '-lm', '-o', str(exe)], check=True)
                    output = subprocess.run([str(exe)], input=packet, stdout=subprocess.PIPE, check=True)
                    values = np.frombuffer(output.stdout, dtype=np.float32)
                    np.testing.assert_allclose(values[:25], expected, atol=1e-6)
                    np.testing.assert_allclose(values[25:], [*effort[:2], 2., *effort[2:], -4.], atol=1e-6)
