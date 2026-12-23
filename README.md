# NeuralDrive

**Forward-collision warning from a single dashcam.** NeuralDrive detects and tracks road users,
works out how far away they are from the geometry of the road, and warns when the time to
collision gets short. Distance, time to collision and the warning itself are each measured
against ground truth on public driving datasets.

**[Try the live demo](https://huggingface.co/spaces/saksham-seth/neuraldrive)**: open a sample, or upload a clip of your own.

[![tests](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml/badge.svg)](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[![The demo: footage with the lane and distances drawn in, the same road in 3D, and a sign that turns from green to yellow](docs/assets/demo.gif)](https://huggingface.co/spaces/saksham-seth/neuraldrive)

*Closing on a slower car. The sign turns yellow at 4 s to collision, and red at 2.5 s.*

## Results

| What | Result | Tested on | Object boxes |
|---|---|---|---|
| **Distance to vehicles** | 6.8% / 7.2% / 11.7% / 18.4% median error at 0–10 / 10–20 / 20–40 / 40+ m | Cityscapes 3D, 1,470 vehicles (95% detected) | from the detector |
| | 4.4% / 5.2% / 7.4% / 11.7% at the same distances | KITTI, 13,749 vehicles | labelled |
| **90% distance intervals** | contain the true distance 91.2% of the time | Cityscapes 3D, three cities not used for calibration | from the detector |
| **Time to collision** | 8% / 12% / 15% median error at 0–2 / 2–4 / 4–8 s | KITTI tracking, 21 drives, all closing vehicles | from the detector |
| | 16% / 18% / 13% for vehicles in the lane | same | from the detector |
| | 8% / 10% / 15% for all closing vehicles | same | labelled |
| **Collision warning** | catches 11 of 12 events, with 15 false warnings in 13.3 minutes | KITTI tracking | from the detector |
| | catches the same number, with 9 false warnings | same | labelled |
| **Real crashes** | a small model on the tracker's output tells clips just before a crash from normal ones with 0.85 average precision (a guess: 0.50; the warning alone: 0.64) | Nexar, 1,344 dashcam clips, scored once | from the detector |
| **Tracking** | cars 70.3 HOTA, 79.6 MOTA; pedestrians 48.3 HOTA, 41.7 MOTA | KITTI tracking, middle 2:1 of the image | from the detector |
| **Detection** | 31.4 AP, 47.9 AP50 with no training on the dataset | Cityscapes, 500 images | from the detector |

Two things to know when reading these numbers:

- **Distances assume the camera's field of view is known.** Its height and horizon are estimated
  from the traffic in the video. Guessing the field of view barely changes time to collision.
- **"From the detector" means the system found the objects in the images itself**, as it does in the
  demo. "Labelled" swaps the detector for the dataset's own boxes, which shows how much of the error
  comes from the geometry, tracking and warning logic alone.

Protocols, full tables and ablations are in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## How it works

![Pipeline from video frame to detector, distance, tracker, time to collision and warning, with what each stage was measured on](docs/assets/architecture.png)

**Distance comes from geometry.** A single image has no absolute scale, so a depth network can
only guess it. The road supplies it instead. An object standing on a flat road touches it at image
row `y`, and its distance follows from the focal length `f`, the camera height `h` and the horizon
row `v`:

```
Z = f · h / (y − v)
```

**The camera calibrates itself.** Cars have a known typical height, so each detected car links its box
height to its position below the horizon. A robust line fit through many cars gives the horizon, the
camera height and how far the camera is tilted sideways, without a calibration target. The horizon then
follows the cars in view from frame to frame, as the car brakes or crosses a bump. Wide-angle lenses bend
straight lines, so the bend is measured first, from the kerbs, lane markings and poles in a few frames of
the video.

**Time to collision is measured twice.** One estimate divides distance by closing speed, from a
Kalman filter on each object's position. The other uses only how fast the object's box grows, which
needs no camera calibration. The system warns only when both are short, and not about an object that
will have crossed the lane by then.

**Distances come with calibrated intervals.** Split conformal prediction turns errors measured on
KITTI and Cityscapes into 90% intervals, which are then checked on cities left out of the calibration.

## What the evaluation revealed

- **Nearby cars read about 15% too far.** A detector's box ends at the lowest *visible* point,
  which sits behind the bumper. The gap turned out to be a fixed distance per vehicle class (0.69 m
  for cars). Correcting for it, with values fitted on training cities only, cut the error under
  10 m from 14.5% to 6.8% on validation cities.
- **Dashcams are not mounted level.** On a sample clip, far cars on one side came out 0.8 m tall at
  the distance shown, because the camera was tilted by 2.3°. Fitting the tilt from the same car boxes
  cut the error beyond 40 m on KITTI from 15.2% to 11.7%. Against KITTI's 3D labels, the fitted tilt had
  the right sign in 19 of the 21 drives where it could be checked, with a median error of 0.4°.
- **The horizon moves with every bump.** On KITTI it typically shifts by two image rows within a second, and at
  40 m each row is 5% of the distance. Letting the horizon follow the cars of the last 0.2 s, with settings chosen on
  half of the drives, cut the error beyond 40 m from 9.8% to 6.4% on the other half, and the error of the time to
  collision from 11% to 8%. It did not help the warning itself: over all drives, false warnings went from 14 to 15.
- **Intervals calibrated on one camera fail on another.** Calibrated on KITTI alone, the 90%
  intervals covered only 80% of vehicles on Cityscapes. Calibrating on both cameras, and keeping
  the wider of the two results, brought that to 91.2%.
- **Box growth beats distance for time to collision.** On labelled boxes its median error is 4–5%
  below 4 s, against 15–19% for distance over closing speed. Requiring both cues still pays off:
  with detector-like noise, false warnings fall to 16, from 29 with distance alone and 19 with box
  growth alone, and all three catch 11 of the 12 events.
- **Most real crashes do not look like the textbook case.** On Nexar's dashcam videos of crashes and close calls, the
  warning was only somewhat better than a guess. In 39% of the events it missed, nothing was in the lane half a second before.
  Weighing the tracker's measurements in a small model, trained on 1,500 other videos, raised the average precision from 0.64 to
  0.85. Nexar's own video transformer, trained on the same videos, reports 0.86. The most used measurement is geometric: a
  vehicle that grows without drifting sideways is on a collision course, whichever lane it is in.
- **A car that crosses the lane is not on a collision course.** The first version of the warning, and the first
  version of its test, counted any object in the lane. In 14 of the 26 events this gave on KITTI, the
  object was only passing through. Taking its sideways speed into account leaves 12 events and cuts false
  warnings from 17 to 15, with the same 11 events caught.
- **Two of the three sample clips were filmed through lenses that bend the picture.** A car crossing at a
  constant distance then grows on its way to the middle, which looks like an approach. On Cityscapes
  images bent in the same way, distances within 40 m were 22% off, and 10% once the bend was
  measured and undone, the same as in the original images.
- **The real detector adds false warnings.** The largest group in its first run on KITTI, nine of 22, were cars
  or people partly hidden behind something else: the box holds only the visible part, so it ends too
  high and grows as more comes into view. Setting such boxes aside, with thresholds chosen on
  Cityscapes, now avoids 3 false warnings.
- **Weak detections kept false tracks alive.** ByteTrack uses low-score boxes to carry a track through
  gaps. Here they often kept it on a road sign, a beacon or a shop display instead of a person. Leaving
  them out was chosen on half of the KITTI drives. On the other half it raised pedestrian MOTA from 31 to 47,
  with one false warning fewer.
- **Hidden wheels break the geometry.** When a wall or hedge hides a car's wheels, its box ends too
  high and the car reads too far away. These are 2.2% of vehicles, with a median error of 25%
  against 11% for the rest. Segmentation now flags them, and the tracker ignores their distance.

![Estimated against true time to collision on KITTI tracking, for distance over closing speed, box growth, and both combined](docs/assets/ttc_kitti.png)

*"Range rate" is distance over closing speed and "box expansion" is box growth. The dashed line is a perfect estimate.*

## Pretrained parts and original work

| Pretrained, used as is | Built in this repository |
|---|---|
| D-FINE-M (detection) | Road-plane distance, online self-calibration, contact-point correction |
| SegFormer-B2 (segmentation) | Tracker with Kalman filters on position and box size |
| MiDaS-small (depth view, display only) | Two-cue time to collision and the warning logic |
| | Conformal distance intervals |
| | Crash-risk model on the tracker's measurements |
| | Evaluation on Cityscapes, Cityscapes 3D, KITTI, KITTI tracking and Nexar |
| | Web demo (canvas drawing and 3D view in plain JavaScript), and a FastAPI + Celery + Postgres [batch service](platform/README.md) |

A custom EfficientNet-B3 + FPN network was also trained here on Cityscapes, jointly for
segmentation and detection. It reaches 58.5 mIoU and 8.6 AP. The pretrained detector scored
31.4 AP on the same test, so the pipeline uses that one and keeps the custom model as a baseline.

## Limitations

- **False warnings are far too frequent for a product.** 15 in 13.3 minutes is about 67 an hour, and
  over half of the warnings shown are false.
- **The warning in the demo misses more than half of real crashes.** On the Nexar clips it was on before 39–49% of the events, and also in
  22% of the normal clips. KITTI's 12 events are only moments in normal traffic. The crash-risk model catches more, but it was
  tested on clips that are half crashes. It still raises false alarms in normal driving, so the demo does not use it.
- **Without the field of view, distances are only relative.** The default guess of 90° reads 13%
  short on KITTI and 55% short on Cityscapes, so the demo hides the intervals until it is given.
- **Intervals can fall short on a new camera.** Coverage ranged from 70% to 97% across held-out
  KITTI recording days.
- **The road is assumed flat.** Where it rises or falls ahead, distances are off. With no other car in view,
  braking and bumps shift them too.
- **People are tracked much less reliably than cars.** About three in ten of the person boxes match no
  labelled pedestrian.
- **It runs offline**, at about 0.23 s per frame for 1080p video on an Apple M3 Pro.

## Try it

The [live demo](https://huggingface.co/spaces/saksham-seth/neuraldrive) runs on a free shared GPU and
may need a minute to wake up. To run it yourself:

```bash
git clone https://github.com/saksham-seth/NeuralDrive.git
cd NeuralDrive
pip install -e ".[demo]"
python demo/app.py          # http://localhost:7860
```

Pretrained weights download on the first run. Switch between the footage and its
segmentation, depth or uncertainty, point at a car for its distance and speed, and drag the 3D road to
look around:

![A suburban street in the demo, coloured by its segmentation, with the same road in 3D beside it](docs/assets/demo.jpg)

*The sample clips come without camera data. The motorway clip's field of view, 60°, was worked out from its lane
markings, which repeat every 9 m in the UK. The other two assume 90°.*

From Python:

```python
from inference.engine import DriveEngine

engine = DriveEngine(hfov_deg=90)           # horizontal field of view, or None
engine.reset(frame_dt=1 / 10)               # once per video: seconds between frames
result = engine.process_frame(rgb_frame)    # H×W×3 uint8 RGB
print(result["fcw"]["level"], result["fcw"]["ttc_s"])
for d in result["detections"]:
    print(d["class_name"], d["world_z"], d["range_interval_m"], d["ttc_s"])
```

## Batch service

[`platform/`](platform/README.md) runs the same pipeline as a service for many clips: a FastAPI server takes the
uploads, a Celery worker processes them one at a time from a Redis queue, and Postgres stores every frame, object
and warning. One command starts all of it, and a client sends a clip and prints what was found:

```bash
docker compose -f platform/docker-compose.yml up --build
python platform/client.py demo/sample_clips/vid2.mp4     # in a second terminal; needs httpx
```

It is meant for your own machine and is separate from the live demo.

## Reproduce the results

Every accuracy figure above comes from a script in [`scripts/`](scripts) whose output is saved in
[`results/`](results). After [downloading the datasets](docs/EVALUATION.md#reproducing):

```bash
python scripts/evaluate_cityscapes3d.py       # distance, end to end
python scripts/evaluate_kitti.py              # distance, KITTI
python scripts/evaluate_lens.py               # the lens correction
python scripts/calibrate_range_intervals.py   # distance intervals
python scripts/evaluate_kitti_ttc.py          # time to collision and warning, labelled boxes
python scripts/evaluate_kitti_fcw.py          # the same with the detector
python scripts/evaluate_kitti_tracking.py     # tracking (after the line above)
python scripts/evaluate_nexar.py              # real crashes (after its --prepare steps)
python scripts/evaluate.py                    # detection and segmentation
```

Tests run on every push: `pip install -e ".[demo,platform,dev]" && pytest`. The batch
service is also tested against a real Postgres, and its containers are built, started and sent a clip.

## Repository

| Folder | Contents |
|---|---|
| `models/` | Geometry, tracker, intervals, model wrappers, custom network |
| `inference/` | Per-frame pipeline, collision warning, video processing |
| `evaluation/`, `scripts/`, `results/` | Metrics, evaluation scripts and their saved outputs |
| `training/`, `data/` | Training of the custom network, Cityscapes loading |
| `demo/`, `visualization/` | Web app and rendering |
| `platform/` | Batch service: API, worker, database, Docker files |
| `tests/` | Tests |

## License

Code is under the [MIT license](LICENSE). The pretrained weights keep their own: SegFormer's is NVIDIA's
non-commercial license, D-FINE's is Apache 2.0 and MiDaS's is MIT. The datasets have their own terms. References are listed in
[docs/EVALUATION.md](docs/EVALUATION.md#references).
