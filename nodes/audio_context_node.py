#!/usr/bin/env python3

import os
import signal
import sys
import importlib.util
import threading
from collections import deque

import numpy as np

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
        self.declare_parameter("enable_cloud_transcription", False)
        self.declare_parameter("idle_timeout", 3.0)
        self.declare_parameter("microphone_chunk_size", 1024)

        topic = str(self.get_parameter("topic").value)
        enable_cloud_value = self.get_parameter("enable_cloud_transcription").value
        enable_cloud = (
            enable_cloud_value
            if isinstance(enable_cloud_value, bool)
            else str(enable_cloud_value).lower() in ("true", "1", "yes")
        )

        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory("audio_cim")
        model_path = os.path.join(share_dir, "models", "model.h5")
        nb_path = os.path.join(share_dir, "models", "NB_model.joblib")

        os.environ["AUDIO_CIM_MODEL_PATH"] = model_path
        os.environ["AUDIO_CIM_NB_MODEL_PATH"] = nb_path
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
            (path for path in classifier_candidates if os.path.isfile(path)),
            None,
        )
        if classifier_path is None:
            raise RuntimeError("Could not locate audio_cim/context_classifier.py")

        classifier_spec = importlib.util.spec_from_file_location(
            "audio_cim_context_classifier", classifier_path
        )
        classifier = importlib.util.module_from_spec(classifier_spec)
        classifier_spec.loader.exec_module(classifier)

        CHUNK_SIZE = classifier.CHUNK_SIZE
        SAMPLE_RATE = classifier.SAMPLE_RATE
        capture_speech_segment = classifier.capture_speech_segment
        classify_ambient = classifier.classify_ambient
        classify_context = classifier.classify_context
        process_speech = classifier.process_speech

        from audio_cim.msg import AudioContext

        self.CHUNK_SIZE = CHUNK_SIZE
        self.SAMPLE_RATE = SAMPLE_RATE
        self.capture_speech_segment = capture_speech_segment
        self.classify_ambient = classify_ambient
        self.classify_context = classify_context
        self.process_speech = process_speech
        self.AudioContext = AudioContext

        qos = QoSProfile(depth=10)
        self.publisher = self.create_publisher(AudioContext, topic, qos)
        self.probability_history = deque(maxlen=3)

        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._audio_worker, daemon=True)
        self.worker.start()

        self.get_logger().info(f"Publishing audio context on {topic}")

    def _publish(self, final_context, probabilities, transcription):
        probabilities = [float(value) for value in probabilities]
        if len(probabilities) != 3:
            probabilities = [0.0, 0.0, 1.0]

        self.probability_history.append(probabilities)
        smoothed = np.mean(np.asarray(self.probability_history), axis=0)

        msg = self.AudioContext()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "audio"
        msg.transcription = transcription or ""
        msg.context = final_context
        msg.alarmed_probability = smoothed[0]
        msg.social_probability = smoothed[1]
        msg.disengaged_probability = smoothed[2]
        msg.probabilities = smoothed.tolist()
        self.publisher.publish(msg)

    def _audio_worker(self):
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
        except Exception as exc:
            self.get_logger().error(f"Unable to initialize audio: {exc}")
            return

        try:
            idle_timeout = float(self.get_parameter("idle_timeout").value)
            while not self.stop_event.is_set() and rclpy.ok():
                audio = self.capture_speech_segment(pa, timeout_seconds=idle_timeout)

                if audio is None:
                    _, final_context, probabilities = self.classify_context(
                        0.0, 0.0, 0.0, return_probabilities=True
                    )
                    self._publish(final_context, probabilities, "")
                    continue

                ambient_confidence, _ = self.classify_ambient(audio)
                _, sentiment_confidence, keyword_confidence, _, transcription = self.process_speech(audio)
                _, final_context, probabilities = self.classify_context(
                    ambient_confidence,
                    keyword_confidence,
                    sentiment_confidence,
                    return_probabilities=True,
                )
                self._publish(final_context, probabilities, transcription)
        finally:
            pa.terminate()

    def destroy_node(self):
        self.stop_event.set()
        if hasattr(self, "worker"):
            self.worker.join(timeout=2.0)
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
