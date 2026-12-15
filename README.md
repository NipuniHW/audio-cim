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

The node runs the same pipeline as `Final/pepper_presence_modulation.py`, without the Pepper actions:

1. Record 3 s of audio and classify it with the ambient CNN (`models/model.h5`, copied from `Final/`)
2. Transcribe it with Whisper, then apply the sentiment-analysis pipeline and the keyword rules
3. Fuse the ambient, keyword and sentiment confidences with Naive Bayes (`models/NB_model.joblib`, copied from `Final/`)
4. Map the result to `Alarmed`, `Alert`, `Social`, `Passive` or `Disengaged`

Whisper transcription is on by default, as it was in Final. It needs `OPENAI_API_KEY` in the environment or in `context_identification/.env`. To turn it off (speech is then always treated as `Disengaged`):

```bash
ros2 launch audio_cim audio_context.launch.py enable_cloud_transcription:=false
```

`loop_delay:=3.0` adds a pause between cycles, like the `time.sleep(3)` in `Final/Context_Classifier.py`.

The classifier also runs standalone, without ROS: `python3 audio_cim/context_classifier.py`.

## Inspect

```bash
ros2 topic echo /audio_context
ros2 topic hz /audio_context
```
