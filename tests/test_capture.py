"""Read-only capture contracts. ROS messages, TF and clocks are simulated in memory."""
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / d) for d in ("src", "scripts", "tests")] + sys.path):
    import capture_rgbd as recorder
    from robocup_grasp.offline import replay
    from test_apriltag import HAS_ARUCO, image_fixture
    if HAS_ARUCO:
        import calibrate_handeye


class Stamp(float):
    def to_sec(self):
        return float(self)

    def is_zero(self):
        return self == 0.


def scene_with_simulated_ros():
    """Load a private module so mock imports never leak into the task or other tests."""
    names = ("cv_bridge", "message_filters", "rospy", "tf2_ros", "geometry_msgs.msg",
             "moveit_msgs.msg", "moveit_msgs.srv", "sensor_msgs", "sensor_msgs.msg",
             "shape_msgs.msg", "std_msgs.msg", "tf.transformations", "robocup_grasp.srv")
    modules = {name: MagicMock(name=name) for name in names}
    spec = importlib.util.spec_from_file_location(
        "robocup_grasp._capture_test_scene", ROOT / "src" / "robocup_grasp" / "ros_scene.py")
    scene = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(scene)
    for exception in ("LookupException", "ConnectivityException", "ExtrapolationException"):
        setattr(scene.tf2_ros, exception, LookupError)
    scene.rospy.Duration = float
    scene.quaternion_matrix = lambda q: np.eye(4)  # all mock quaternions are identity
    return scene


def image(value, encoding, stamp):
    header = SimpleNamespace(stamp=Stamp(stamp), frame_id="optical")
    return SimpleNamespace(header=header, height=48, width=64, encoding=encoding, array=value)


def archive(data):
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    stream.seek(0)
    return stream


@unittest.skipUnless(importlib.util.find_spec("cv2"), "install OpenCV for camera checks")
class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.scene = scene_with_simulated_ros()

    def tearDown(self):
        self.scene.rospy.Publisher.assert_not_called()
        self.scene.rospy.ServiceProxy.assert_not_called()

    def camera(self, handeye=False, fixed=False):
        self.scene.rospy.Time.now.side_effect = [Stamp(100.20), Stamp(100.23)]
        cfg = dict(frame="world", optical_frame="optical", color="color", info="cam_info",
                   depth="aligned", stage_timeout=1., tf_tolerance=.025, max_age=.5)
        if not handeye:
            cfg.update(mount="fixed" if fixed else "eye_in_hand", depth_scale=.001,
                       T_ee_camera=np.eye(4), T_world_camera=np.eye(4))
        camera = self.scene.Capture(cfg, handeye)
        camera.bridge.imgmsg_to_cv2 = lambda msg, encoding: msg.array
        identity = SimpleNamespace(translation=SimpleNamespace(x=0., y=0., z=0.),
                                   rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))

        def lookup(dest, source, stamp, timeout):
            self.assertEqual(dest, "world")
            self.assertEqual(stamp, Stamp(100.21))
            t = Stamp(0.) if fixed and source == "optical" else stamp
            return SimpleNamespace(header=SimpleNamespace(stamp=t), transform=identity)

        camera.tf.lookup_transform = Mock(side_effect=lookup)
        camera.tf.get_latest_common_time = Mock(return_value=Stamp(100.25))
        rgb = image(np.full((48, 64, 3), 200, np.uint8), "rgb8", 100.21)
        depth = image(np.full((48, 64), 400, np.uint16), "16UC1", 100.211)
        info = image(None, None, 100.212)
        info.K = [40., 0., 32., 0., 40., 24., 0., 0., 1.]
        info.D = [.001, 0., 0., 0., 0.]
        info.distortion_model = "plumb_bob"
        if handeye:
            camera.receive(rgb, info)
        else:
            camera.receive(rgb, depth, info)
        return camera

    def test_replay_reads_both_mounts_without_publishing(self):
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                camera = self.camera(fixed=fixed)
                stamp, frame = camera.snapshot(lambda: None)
                self.assertTrue(np.all(frame["depth"] == 400))
                self.assertEqual(stamp.to_sec(), frame["tf_stamp"])
                self.assertEqual(frame["depth_stamp"], 100.211)
                self.assertEqual(frame["info_stamp"], 100.212)
                stream = archive(recorder.bundle([frame], camera.cfg, False))
                # Stop exactly at the detector boundary; this tests the NPZ reader.
                detector = Mock()
                detector.detect.return_value = dict(selected=None, reason="no object")
                result = replay(stream, detector, "bottle", None, [0, 0, 0], camera.cfg)
                self.assertEqual(result["error"], "no object")
                detector.detect.assert_called_once()
                np.testing.assert_array_equal(detector.detect.call_args.args[0], frame["rgb"])

    def test_handeye_requires_wrist_tf_only(self):
        camera = self.camera(handeye=True)
        _, frame = camera.snapshot(lambda: None)
        self.assertNotIn("T_world_camera", frame)
        self.assertNotIn("depth", frame)
        self.assertEqual(frame["tf_stamp"], 100.21)
        camera.tf.lookup_transform.assert_called_once_with("world", self.scene.TIP, Stamp(100.21), .5)

    def test_frame_and_depth_contracts(self):
        for attr, bad, reason in (("frame_id", "wrong", "optical"),
                                  ("stamp", Stamp(100.30), "unsynchronised")):
            camera = self.camera()
            setattr(camera.latest[1].header, attr, bad)
            with self.assertRaisesRegex(ValueError, reason):
                camera.snapshot(lambda: None)
        camera = self.camera()
        camera.latest[1].encoding = "32FC1"
        with self.assertRaisesRegex(ValueError, "scale"):
            camera.snapshot(lambda: None)
        camera = self.camera()
        camera.latest[2].K[0] = 0.
        with self.assertRaisesRegex(ValueError, "calibration"):
            camera.snapshot(lambda: None)

    def test_missing_or_static_wrist_tf_and_bad_extrinsics(self):
        camera = self.camera(handeye=True)
        camera.tf.lookup_transform.side_effect = LookupError("missing TF")
        with self.assertRaisesRegex(ValueError, "capture-time TF unavailable"):
            camera.snapshot(lambda: None)
        camera = self.camera(handeye=True)
        camera.tf.get_latest_common_time.return_value = Stamp(0.)
        with self.assertRaisesRegex(ValueError, "dynamic"):
            camera.snapshot(lambda: None)
        camera = self.camera()
        camera.cfg["T_ee_camera"][0, 3] = .04
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            camera.snapshot(lambda: None)

    def test_timeout_and_cancel_do_not_reuse_buffered_image(self):
        camera = self.camera()
        camera.latest[0].header.stamp = Stamp(99.)
        fake_time = SimpleNamespace(monotonic=Mock(side_effect=[0., .1, 1.1]), sleep=Mock())
        with patch.object(self.scene, "time", fake_time):
            with self.assertRaisesRegex(TimeoutError, "after trigger"):
                camera.snapshot(lambda: None)
        camera.tf.lookup_transform.assert_not_called()
        camera = self.camera()
        with self.assertRaises(InterruptedError):
            camera.snapshot(Mock(side_effect=InterruptedError()))
        camera.tf.lookup_transform.assert_not_called()

    @unittest.skipUnless(HAS_ARUCO, "install requirements-vision.txt for AprilTag decoding")
    def test_handeye_archive_reaches_calibration_with_25_synthetic_frames(self):
        fixture = image_fixture()
        frames = [dict(T_world_ee=t, stamp=s, tf_stamp=s+.001, rgb=rgb, K=fixture["K"])
                  for t, s, rgb in zip(fixture["T_world_ee"], fixture["stamp"], fixture["rgb"])]
        cfg = dict(frame="world", optical_frame="optical",
                   apriltag={key: fixture[key] for key in ("id", "family", "tag_size")})
        stream = archive(recorder.bundle(frames, cfg, True))
        report = calibrate_handeye.run(stream, .025, 1.5)
        self.assertTrue(report["passed"])
        self.assertEqual(report["count"], 25)


class JointWindowTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(t, t+100., np.zeros(7)) for t in np.linspace(1., 1.5, 11)]

    def test_stationary_continuous_joint_wrapping_and_actual_motion(self):
        for i, (_, _, q) in enumerate(self.rows):
            q[0] = np.pi-.0001 if i < 5 else -np.pi+.0001
        sample = recorder.JointWindow.stationary(self.rows, 1.3, 1.5, 101.5)
        self.assertEqual(sample["joint_stamp"], 1.3)
        self.rows[3][2][1] += .005
        with self.assertRaisesRegex(ValueError, "moved"):
            recorder.JointWindow.stationary(self.rows, 1.3, 1.5, 101.5)

    def test_gaps_and_stale_feedback_on_either_clock(self):
        for now, wall in ((3., 101.5), (1.5, 103.)):
            with self.assertRaisesRegex(ValueError, "stale"):
                recorder.JointWindow.stationary(self.rows, 1.3, now, wall)
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            recorder.JointWindow.stationary(self.rows[:3]+self.rows[7:], 1.3, 1.5, 101.5)
        with self.assertRaisesRegex(ValueError, "both sides"):
            recorder.JointWindow.stationary(self.rows[:7], 1.3, 1.5, 101.5)

    def test_invalid_joint_messages_invalidate_the_window(self):
        names = ["axis{}".format(i) for i in range(7)]
        window = recorder.JointWindow(names)
        for stamp, positions in ((.9, [0.]*7), (1.2, [0.]*6), (1.3, [np.nan]*7)):
            window.receive(SimpleNamespace(header=SimpleNamespace(stamp=Stamp(1.)),
                                           name=names, position=[0.]*7))
            self.assertEqual(len(window.after(0.)), 1)
            window.receive(SimpleNamespace(header=SimpleNamespace(stamp=Stamp(stamp)),
                                           name=names, position=positions))
            self.assertEqual(window.after(0.), [])
