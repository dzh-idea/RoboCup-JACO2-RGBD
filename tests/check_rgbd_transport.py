"""Pass generated camera messages through the Noetic capture and TF pipeline.

Run only on the planning-only graph started by probe_moveit.launch.
The only publications are simulated camera streams and an optical child TF.
"""
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from moveit_msgs.msg import PlanningSceneComponents as Parts
from moveit_msgs.srv import GetPlanningScene
from sensor_msgs.msg import CameraInfo

from robocup_grasp import geometry
from robocup_grasp.offline import fixture_config
from robocup_grasp.ros_scene import Capture, TIP, matrix, pose


def main():
    rospy.init_node("check_virtual_rgbd", anonymous=True)
    if (rospy.get_param("/move_group/allow_trajectory_execution", None) is not False
            or rospy.get_param("/move_group/controller_list", None) != []
            or rospy.get_param("/joint_state_publisher/zeros/j2s7s300_joint_2", None) != 3.1415):
        raise RuntimeError("requires probe_moveit.launch with no execution or controllers")
    scene = rospy.ServiceProxy("/get_planning_scene", GetPlanningScene)(Parts(components=Parts.OCTOMAP))
    frame = scene.scene.world.octomap.header.frame_id
    if not frame:
        raise RuntimeError("missing planning frame")
    sample = geometry.synthetic_scene(32.)
    cfg = fixture_config()
    cfg.update(frame=frame, mount="eye_in_hand", optical_frame="robocup_probe_optical",
               color="~color", depth="~aligned", info="~info", stage_timeout=10.,
               max_age=5., depth_scale=.001)
    camera = Capture(cfg)
    # Solve a virtual wrist mount for this static joint state. It is never
    # stored as calibration and has no relationship to a physical D435.
    wrist = camera.tf.lookup_transform(frame, TIP, rospy.Time(), rospy.Duration(8.))
    mount = np.linalg.inv(matrix(wrist.transform)) @ sample["T_world_camera"]
    cfg["T_ee_camera"] = mount
    message = TransformStamped()
    message.header.frame_id = TIP
    message.header.stamp = rospy.Time.now()
    message.child_frame_id = cfg["optical_frame"]
    optical = pose(mount)
    message.transform.translation.x = optical.position.x
    message.transform.translation.y = optical.position.y
    message.transform.translation.z = optical.position.z
    message.transform.rotation = optical.orientation
    fixed = tf2_ros.StaticTransformBroadcaster()
    fixed.sendTransform(message)
    camera.tf.lookup_transform(frame, cfg["optical_frame"], rospy.Time(), rospy.Duration(8.))
    rgb = np.zeros((*sample["depth"].shape, 3), dtype=np.uint8)
    rgb[sample["depth"] < 600] = [240, 90, 42]
    color = camera.bridge.cv2_to_imgmsg(rgb, "rgb8")
    depth = camera.bridge.cv2_to_imgmsg(sample["depth"], "16UC1")
    info = CameraInfo(width=color.width, height=color.height, K=sample["K"].ravel().tolist(),
                      distortion_model="plumb_bob", D=[0.]*5)
    channels = [(rospy.Publisher(cfg[k], type(msg), queue_size=1), msg)
                for k, msg in (("color", color), ("depth", depth), ("info", info))]
    end = time.monotonic()+20.

    def guard():
        if rospy.is_shutdown() or time.monotonic() > end:
            raise TimeoutError("virtual camera test stopped")

    def publish(_):
        stamp = rospy.Time.now()
        for publisher, image in channels:
            image.header.stamp = stamp
            image.header.frame_id = cfg["optical_frame"]
            publisher.publish(image)

    timer = rospy.Timer(rospy.Duration(.12), publish)
    try:
        stamp, record = camera.snapshot(guard)
    finally:
        timer.shutdown()
        for publisher, _ in channels:
            publisher.unregister()
    np.testing.assert_allclose(record["T_world_camera"], sample["T_world_camera"], atol=1e-6)
    np.testing.assert_array_equal(record["depth"], sample["depth"])
    np.testing.assert_array_equal(record["rgb"], rgb)
    np.testing.assert_allclose(record["K"], sample["K"])
    # Recover the ROI from the rendered red target. This checks RGB ordering,
    # synchronization and frame transforms independently of neural inference.
    y, x = np.nonzero(record["rgb"][:, :, 0] > 200)
    region = [x.min()-3, y.min()-3, x.max()+4, y.max()+4]
    obj = geometry.estimate(record["depth"], record["K"], record["scale"],
                            record["T_world_camera"], record["stamp"], record["tf_stamp"],
                            rospy.Time.now().to_sec(), region, cfg["table_z"], cfg)
    np.testing.assert_allclose(obj.pose[:3, 3], [.4, 0., .04], atol=.002)
    choices = geometry.candidates(obj, cfg["T_ee_tcp"], record["T_world_ee"], cfg)
    if not choices or record["stamp"] != stamp.to_sec():
        raise RuntimeError("empty proposal set or acquisition clock mismatch")
    print("Synchronized RGB-D, intrinsics and wrist TF passed", len(choices),
          "geometric candidates, frame", frame, "center", obj.pose[:3, 3])


if __name__ == "__main__":
    main()
