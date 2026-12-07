# audio_cim

ROS 2 audio context identification node.

## Topic

Publishes `audio_cim/msg/AudioContext` on `/audio_context`.

Fields:

- `header`: ROS timestamp and `audio` frame
- `transcription`: Whisper transcript, or an empty string
- `context`: `Alarmed`, `Alert`, `Social`, `Passive`, or `Disengaged`
- `alarmed_probability`
- `social_probability`
- `disengaged_probability`
- `probabilities`: `[Alarmed, Social, Disengaged]`

## Build

Run from the parent workspace containing `audio_cim`:

```bash
cd /path/to/context_identification
colcon build --packages-select audio_cim --symlink-install
source install/setup.bash
```

A ROS 2 Python environment must include the existing packages: `numpy`, `pyaudio`, `tensorflow`, `tf-keras`, `librosa`, `openai`, `python-dotenv`, `transformers`, and `joblib`.

## Run

```bash
ros2 launch audio_cim audio_context.launch.py
```

Cloud transcription is disabled by default. It is an explicit opt-in:

```bash
ros2 launch audio_cim audio_context.launch.py enable_cloud_transcription:=true
```

When enabled, set `OPENAI_API_KEY` before launching, or place it in a discovered `.env` file. Speech context uses local semantic and acoustic evidence; audio is never written to disk.

## Inspect

```bash
ros2 topic echo /audio_context
ros2 topic hz /audio_context
```
