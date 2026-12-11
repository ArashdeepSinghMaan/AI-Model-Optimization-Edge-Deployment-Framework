"""ROS2 inference node (spec section 40). Thin adapter: all optimization logic stays in
runtimes/ + pre/postprocessing/, so the framework remains usable outside robotics.

    ros2 run amo amo_inference_node --ros-args -p task:=det_centernet \
        -p backend:=tensorrt -p model:=engines/det_fp16.engine -p precision:=fp16

Topics: /camera/image (sensor_msgs/Image, bgr8) -> /detections (vision_msgs/Detection2DArray),
/segmentation (sensor_msgs/Image mono8), /keypoints (geometry_msgs/PoseArray).
Status: not executed in this repository's results.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseArray, Pose
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

from runtimes.backends import OptimizedModel
from preprocessing.preprocess import frame_fused
from postprocessing import postprocess as pp
from tasks import registry


class InferenceNode(Node):
    def __init__(self):
        super().__init__("amo_inference")
        p = {k: self.declare_parameter(k, v).value for k, v in
             (("task", "det_centernet"), ("backend", "onnxruntime"), ("model", "artifacts/det_centernet/model.onnx"),
              ("precision", "fp32"), ("device", "cpu"))}
        self.task = registry.get(p["task"])
        self.model = OptimizedModel(p["model"], p["backend"], p["precision"], p["device"]).load()
        self.sub = self.create_subscription(Image, "/camera/image", self.on_image, qos_profile_sensor_data)
        self.pub_det = self.create_publisher(Detection2DArray, "/detections", 10)
        self.pub_seg = self.create_publisher(Image, "/segmentation", 10)
        self.pub_kp = self.create_publisher(PoseArray, "/keypoints", 10)
        self.stats = []

    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        x = frame_fused(frame, self.task.input_size)
        t1 = time.perf_counter()
        y = self.model.infer(x)
        t2 = time.perf_counter()
        sx, sy = msg.width / self.task.input_size, msg.height / self.task.input_size
        if self.task.name == "det_centernet":
            out = Detection2DArray(header=msg.header)
            for x1, y1, x2, y2, s, c in pp.detect(y)[0]:
                if s < 0.3:
                    continue
                d = Detection2D(header=msg.header)
                d.bbox.center.position.x, d.bbox.center.position.y = float((x1 + x2) / 2 * sx), float((y1 + y2) / 2 * sy)
                d.bbox.size_x, d.bbox.size_y = float((x2 - x1) * sx), float((y2 - y1) * sy)
                h = ObjectHypothesisWithPose(); h.hypothesis.class_id = str(int(c)); h.hypothesis.score = float(s)
                d.results.append(h); out.detections.append(d)
            self.pub_det.publish(out)
        elif self.task.name == "seg_unet":
            m = pp.segment(y)[0]
            self.pub_seg.publish(Image(header=msg.header, height=m.shape[0], width=m.shape[1], encoding="mono8",
                                       step=m.shape[1], data=m.tobytes()))
        elif self.task.name == "fan_kp":
            pa = PoseArray(header=msg.header)
            for kx, ky in pp.keypoints(y)[0]:
                po = Pose(); po.position.x, po.position.y = float(kx * sx), float(ky * sy); pa.poses.append(po)
            self.pub_kp.publish(pa)
        t3 = time.perf_counter()
        self.stats.append((t1 - t0, t2 - t1, t3 - t2))
        if len(self.stats) == 300:
            pre, inf, post = (np.median(v) * 1e3 for v in zip(*self.stats))
            self.get_logger().info(f"pre {pre:.2f} ms | infer {inf:.2f} ms | post+publish {post:.2f} ms")
            self.stats.clear()


def main():
    rclpy.init()
    rclpy.spin(InferenceNode())


if __name__ == "__main__":
    main()
