#!/usr/bin/env python3

import os
import signal
import sys
import importlib.util
import threading

_node_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, _node_dir)
sys.path.insert(0, os.path.dirname(_node_dir))

_prefix_candidate = os.path.abspath(os.path.join(_node_dir, "..", ".."))
prefixes = [
    _prefix_candidate,
    *(os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)),
]
for prefix in prefixes:
    if not prefix:
        continue
    for python_dir in (
        os.path.join(prefix, "local", "lib", "python3.10", "dist-packages"),
        os.path.join(prefix, "local", "lib", "python3.11", "dist-packages"),
        os.path.join(prefix, "local", "lib", "python3.12", "dist-packages"),
    ):
        if os.path.isdir(python_dir):
            sys.path.insert(0, python_dir)

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile


class AudioContextNode(Node):
    def __init__(self):
        super().__init__("audio_context_node")

        self.declare_parameter("topic", "/audio_context")
        self.declare_parameter("enable_cloud_transcription", True)
        self.declare_parameter("loop_delay", 0.0)

        topic = str(self.get_parameter("topic").value)
        enable_cloud_value = self.get_parameter("enable_cloud_transcription").value
        enable_cloud = (
            enable_cloud_value
            if isinstance(enable_cloud_value, bool)
            else str(enable_cloud_value).lower() in ("true", "1", "yes")
        )

        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory("audio_cim")
        os.environ["AUDIO_CIM_MODEL_PATH"] = os.path.join(share_dir, "models", "model.h5")
        os.environ["AUDIO_CIM_NB_MODEL_PATH"] = os.path.join(share_dir, "models", "NB_model.joblib")
        os.environ["ENABLE_CLOUD_TRANSCRIPTION"] = "true" if enable_cloud else "false"

        classifier_candidates = [
            os.path.join(os.path.dirname(_node_dir), "audio_cim", "context_classifier.py"),
            os.path.join(_node_dir, "audio_cim", "context_classifier.py"),
        ]
        for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
            if prefix:
                classifier_candidates.append(
                    os.path.join(prefix, "lib", "audio_cim", "audio_cim", "context_classifier.py")
                )
        classifier_path = next(
            (path for path in classifier_candidates if os.path.isfile(path)), None
        )
        if classifier_path is None:
            raise RuntimeError("Could not locate audio_cim/context_classifier.py")

        spec = importlib.util.spec_from_file_location("audio_cim_context_classifier", classifier_path)
        self.classifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.classifier)

        self.get_logger().info(
            f"Loading models: {os.environ['AUDIO_CIM_MODEL_PATH']}, "
            f"{os.environ['AUDIO_CIM_NB_MODEL_PATH']}, sentiment-analysis pipeline"
        )
        self.classifier.load_models()
        if not enable_cloud:
            self.get_logger().warn(
                "Whisper transcription disabled: speech is always treated as Disengaged."
            )

        from audio_cim.msg import AudioContext
        self.AudioContext = AudioContext

        self.publisher = self.create_publisher(AudioContext, topic, QoSProfile(depth=10))

        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._audio_worker, daemon=True)
        self.worker.start()

        self.get_logger().info(f"Publishing audio context on {topic}")

    def _publish(self, result):
        probabilities = result["probabilities"]
        msg = self.AudioContext()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "audio"
        msg.transcription = result["transcription"] or ""
        msg.context = result["final_label"]
        msg.alarmed_probability = probabilities[0]
        msg.social_probability = probabilities[1]
        msg.disengaged_probability = probabilities[2]
        msg.probabilities = probabilities
        self.publisher.publish(msg)

    def _audio_worker(self):
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
        except Exception as exc:
            self.get_logger().error(f"Unable to initialize audio: {exc}")
            return

        try:
            loop_delay = float(self.get_parameter("loop_delay").value)
            while not self.stop_event.is_set() and rclpy.ok():
                try:
                    result = self.classifier.process_once(pa)
                except Exception as exc:
                    self.get_logger().error(f"Context cycle failed: {exc}")
                    self.stop_event.wait(1.0)
                    continue

                self.get_logger().info(
                    f"Ambient: {result['ambient_label']} ({result['ambient_confidence']:.2f}), "
                    f"Speech: {result['speech_label']} "
                    f"(keyword {result['keyword_confidence']:.2f}, "
                    f"sentiment {result['sentiment_confidence']:.2f}) "
                    f"-> {result['final_label']}"
                )
                self._publish(result)
                if loop_delay > 0:
                    self.stop_event.wait(loop_delay)
        finally:
            pa.terminate()

    def destroy_node(self):
        self.stop_event.set()
        if hasattr(self, "worker"):
            self.worker.join(timeout=5.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AudioContextNode()

    def stop(_signum, _frame):
        node.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
