import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from wheelleg_deploy.alignment import leg_geometry,describe_frame,encoder_joint_angles_to_cad,describe_encoder_geometry


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parents[1]/'bundles/selected_nx_policy/runtime_config.json'
        if p.is_file():
            self.cfg = json.loads(p.read_text())
        else:
            trim = json.loads((Path(__file__).resolve().parents[1]/'config/parking_trim.json').read_text())
            self.cfg = dict(leg_joint_position_offset=trim['joint_zero_rad'],
                            five_bar_geometry=trim['five_bar_geometry'])

    def test_policy_zero_reference_is_vertical_with_nonzero_leg_length(self):
        rows=leg_geometry(self.cfg['leg_joint_position_offset'],self.cfg)
        for row in rows:
            self.assertAlmostEqual(row['length_m'],.26465354469,places=8)
            self.assertAlmostEqual(row['phi0_from_AE_horizontal_deg'],90.,places=6)
            self.assertAlmostEqual(row['RL_body_relative_vertical_angle_deg'],0.,places=6)

    def test_encoder_reference_and_CAD_reference_are_distinct(self):
        raw=[.412428648928,-.516867560967,-.412428648928,.516867560967]
        for row in leg_geometry(raw,self.cfg):
            self.assertAlmostEqual(row['length_m'],.1356466,places=6)
            self.assertAlmostEqual(row['phi0_from_AE_horizontal_deg'],90.,places=5)
        self.assertGreater(leg_geometry([0.]*4,self.cfg)[0]['length_m'],.25)

    def test_native_encoder_order_units_and_known_nonvertical_geometry(self):
        result=describe_encoder_geometry([30.,-40.,40.,-30.],self.cfg)
        for row in result['geometry']:
            self.assertAlmostEqual(row['length_m'],.301857932,places=7)
            self.assertAlmostEqual(row['phi0_from_AE_horizontal_deg'],95.,places=5)
            self.assertAlmostEqual(row['RL_body_relative_vertical_angle_deg'],5.,places=5)
        self.assertFalse(result['physical_alignment_confirmed'])
        self.assertFalse(result['motor_commands_sent'])
        moved=encoder_joint_angles_to_cad([30.,-40.,50.,-20.],self.cfg)
        q=result['CAD_joint_rad']
        self.assertEqual(moved[:2],q[:2])
        self.assertAlmostEqual(moved[2]-q[2],-math.radians(10))
        self.assertAlmostEqual(moved[3]-q[3],-math.radians(10))

    def test_periodic_angles_preserve_geometry_without_clamping_measurements(self):
        q=encoder_joint_angles_to_cad([30.,-40.,40.,-30.],self.cfg)
        other=encoder_joint_angles_to_cad([390.,-400.,400.,-390.],self.cfg)
        self.assertGreater(abs(other[0]),math.pi)
        for a,b in zip(leg_geometry(q,self.cfg),leg_geometry(other,self.cfg)):
            self.assertAlmostEqual(a['length_m'],b['length_m'],places=10)
            delta=math.radians(a['RL_body_relative_vertical_angle_deg']-b['RL_body_relative_vertical_angle_deg'])
            self.assertAlmostEqual(math.atan2(math.sin(delta),math.cos(delta)),0.,places=10)

    def test_invalid_sensor_diagnostic_is_never_described_as_a_measured_pose(self):
        frame=SimpleNamespace(flags=0,sequence=1,device_time_us=1000,actuator_state=[0.]*10)
        result=describe_frame(frame,self.cfg)
        self.assertFalse(result['sensor_valid']);self.assertIsNone(result['geometry'])

    def test_nonfinite_input_is_rejected(self):
        with self.assertRaises(ValueError):leg_geometry([math.nan,0,0,0],self.cfg)


if __name__=='__main__':unittest.main()
