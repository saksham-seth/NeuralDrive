# Method and evaluation

The details behind the [README](../README.md): how each part works, how it was tested, full tables,
and how to reproduce them. Every table names the script that produced it, and the raw outputs are in
[`results/`](../results).

Contents: [Method](#method), [Distance](#distance), [Distance intervals](#distance-intervals),
[Time to collision and the warning](#time-to-collision-and-the-warning),
[Detection and segmentation](#detection-and-segmentation), [Tracking](#tracking-1),
[Limitations in detail](#limitations-in-detail), [Reproducing](#reproducing),
[References](#references)

## Method

### Distance from the road plane

A monocular network cannot recover metric scale on its own, so distance comes from geometry, the
approach of [Stein et al. 2003](https://ieeexplore.ieee.org/document/1212895). For an object
standing on a flat road, the image row of its contact point `y_b` gives

```
Z = f · h_cam / (y_b − v_horizon)          X = (u − c_x) · Z / f
σ_Z ≈ Z² · σ_v / (f · h_cam)                (error grows quadratically with range)
```

- **Horizon and camera height** are self-calibrated online from car boxes
  ([Hoiem et al. 2006](https://dhoiem.cs.illinois.edu/projects/pop/)). A car of height `H` with
  box height `h_px` satisfies `y_b = v_horizon + h_cam · h_px / H`, so a robust (Theil–Sen) line
  through many cars gives the horizon as the intercept and the camera height as the slope. The
  focal length cancels. Run on each KITTI drive as a video, it lands a median 1.6 px (in the
  256-row frame) and 10 cm from the road plane fitted to that drive's 3D labels. The worst tenth of
  drives are off by 8.2 px and 44 cm or more. Fitting the height matters: with it fixed at
  a wrong prior, the horizon lands 6.4 px off and the distance bias changes with distance (−23%
  under 10 m, 0% beyond 40 m, with the field of view guessed).
- **Sideways tilt.** A dashcam is rarely mounted level. If the horizon falls by `m` rows per column,
  cars on one side of the picture sit lower than cars just as far away on the other. `m` is fitted
  together with the line above, and used only if it brings the cars at least 15% closer to it. See
  [Camera tilt](#camera-tilt).
- **Pitch.** The nose of a car dips when it brakes and rises on a bump, and the horizon moves with it. In a
  video, the horizon therefore also follows the cars seen in the last 0.2 s: with the camera height known,
  each car's box height says where the horizon has to be. Their weighted median is averaged with the
  horizon of the long fit. See [Pitch](#pitch).
- **Contact offset.** The bottom of a detector's box is the lowest visible point (tyre contact,
  bumper underside), which lies behind the nearest corner. The distance is shortened by a fixed
  amount per class, fitted on Cityscapes 3D train: 0.69 m for cars, 1.04 m for trucks, 1.56 m for
  buses, 0.24–0.28 m for two-wheelers, none for pedestrians.
- **Lens.** A wide-angle lens bends straight lines, and the equations above need them straight. One number
  describes the bend ([Fitzgibbon 2001](https://doi.org/10.1109/CVPR.2001.990465)): a point `r`
  half-widths from the centre of the picture belongs at `r / (1 + b·r²)`. It is measured once per video, from
  eight frames: most long edges in a street are straight, so `b` is the value that makes them straightest.
  The edges of vehicles and of the camera car's hood are left out. Every box is then moved to
  where a camera without distortion would have seen it. See [Lens distortion](#lens-distortion).
- **The first frames.** The demo has the whole clip, so the eight frames looked at for the lens also give a first
  horizon and camera height, and the outline of the hood. The evaluations on KITTI start with nothing known.
- **Focal length** is the one quantity that must be supplied, as a horizontal field of view. Without
  it, 90° is assumed. A wrong value scales every distance by the same factor: −13% on KITTI's
  81.5° lens, −55% on Cityscapes' 48.7° lens.

### Tracking

Detections scoring at least 0.5 are matched to the tracks by the overlap with each track's predicted
box, with buffered IoU for small, distant boxes ([Yang et al. 2023](https://arxiv.org/abs/2211.14317)). A
new track is shown from its second sighting, and a lost one is remembered for 1.5 s. The second step of
ByteTrack ([Zhang et al. 2022](https://arxiv.org/abs/2110.06864)), which also uses weaker detections, was
tried and dropped (see [Tracking](#tracking-1)). Each object has
three Kalman filters: on its box, on its ground-plane position, and on its box scale. The position
filter takes its measurement noise from `σ_Z` above, down-weights outliers, and gives closing speed
with an uncertainty. If it drifts to a point behind the camera while the object is still in view, it
starts again from the current box.

It uses no distance from a box whose bottom is not a visible ground point: one cut by an image side,
by the frame's bottom or by the camera car's hood, or one that ends on a wall, fence, pole, hedge,
person or bicycle in the segmentation, which hides the wheels. An object never seen otherwise
shows its distance as an upper bound ("<4m").

### The warning

[`inference/fcw.py`](../inference/fcw.py). In each frame the warning is about one object: the tracked
object in the lane (centre within 1.8 m of the camera axis) with the shortest time to collision (TTC),
or the nearest one while nothing is within 4 s.
The level is *warning* at TTC ≤ 2.5 s and *caution* at ≤ 4 s, held for 1 s so that it does not
flicker. These thresholds are a design choice, not fitted to data.

- **Two TTCs that must agree.** One comes from the position filter: distance over closing speed. The
  other comes from the box's growth. Box height goes as 1/distance, so `h / (dh/dt)` is the same
  TTC with no horizon, camera height or focal length in it. It is estimated by a Kalman filter on
  `K/h`, which falls linearly at a constant closing speed. The warning uses the later of the two,
  and only when the box is growing by at least 2σ.
- **Why both.** Boxes about 5 px tall, 20–60 m ahead, jump by metres in ground-plane distance between
  frames without growing. Using distance alone, that raised warnings in 25–45% of the sample clips'
  frames.
- **Boxes cut by the image side** never count as in the lane unless they cover the image centre. The
  visible part is nearer the middle, so a parked car being passed would otherwise slide into the lane.
- **Objects that only cross.** An object gives no warning if, at its present sideways speed, its centre will be more than
  3.2 m from the camera's axis when the time is up, by at least 2σ. That is half the camera car's width
  (0.9 m) plus half the length of a car seen from the side (2.3 m).
- **What it does not model.** The lane is a straight 3.6 m corridor, so an oncoming car on a bend can
  count as in the lane.

## Distance

### KITTI, labelled boxes

All 7,481 training frames, 13,749 vehicles (KITTI "moderate": box ≥ 25 px, at most partly occluded,
≤ 30% truncated) inside the pipeline's 2:1 crop. The 2D boxes are the ground-truth labels, so this
measures the geometry, not the detector. Ground truth is the distance to each vehicle's nearest
bottom corner. Self-calibration runs per drive (141 drives, each as a video). Cells: median relative
error (median bias).

`scripts/evaluate_kitti.py`, full tables in
[`results/distance/kitti_training.md`](../results/distance/kitti_training.md).

| Calibration | 0–10 m | 10–20 m | 20–40 m | 40+ m |
|---|---|---|---|---|
| Oracle: true focal length, road plane fitted to each drive's 3D labels | 3.8% (+2%) | 4.9% (+1%) | 7.0% (+1%) | 10.8% (+2%) |
| **True focal length, self-calibrated from car boxes** | **4.4% (−1%)** | **5.2% (0%)** | **7.4% (+1%)** | **11.7% (−2%)** |
| True focal length, camera assumed level at 1.65 m | 4.9% (+1%) | 7.0% (−1%) | 12.4% (−3%) | 17.8% (−9%) |
| Demo default: 90° FOV guess, self-calibrated | 14.6% (−15%) | 13.8% (−14%) | 13.4% (−13%) | 16.8% (−14%) |
| 90° FOV guess, horizon-only calibration | 22.8% (−23%) | 19.8% (−20%) | 15.7% (−12%) | 20.3% (0%) |
| 90° FOV guess, no calibration | 21.4% (−21%) | 16.2% (−16%) | 13.7% (−1%) | 32.6% (+28%) |

- Self-calibration comes within about half a point of the oracle under 40 m, and one point beyond,
  where a wrong horizon costs most. What the oracle leaves is the flat-road model itself (local slopes).
- The unknown focal length is the one error that box geometry cannot fix.
- KITTI's cameras are tilted between −1.1° and +0.3° against the road, depending on the recording
  day. Assuming a level camera is therefore worse than self-calibration, even at the true height.
- Pedestrians (2,810): 5.3% / 9.6% / 15.4% / 31.7% with the true field of view and
  self-calibration. They stand about 0.2 m above the road surface, on pavements, and drives full of
  pedestrians tend to have few cars to calibrate from.

#### Camera tilt

On two of the three sample clips, far cars came out too small for the distance shown: a car is about
1.5 m tall, but on the low side of vid3's picture they measured 0.8 m. The row of the horizon that each
car asks for fell in a straight line across the picture, and the poles in it leaned by about the same
angle. The camera was mounted 2.3° off level.

| | Before | With the tilt fitted |
|---|---|---|
| KITTI, true field of view (table above) | 4.4% / 5.8% / 8.2% / 15.2% | 4.4% / 5.2% / 7.4% / 11.7% |
| Cityscapes 3D, the pipeline (table below) | 7.6% / 7.3% / 12.4% / 17.5% | 6.8% / 7.2% / 11.7% / 18.4% |
| Height of far cars on vid3, left / right of the centre | 0.80 m / 1.28 m | 1.22 m / 1.30 m |

KITTI's 3D labels can check the fit. In the 37 drives with enough vehicles spread across the road, the
road slopes sideways against the camera by a median of 1.3°. The calibration, which sees only 2D boxes,
fitted a tilt in 21 of them, with the right sign in 19 and a median error of 0.4°. Taking those
roads as level would be 1.4° off. The row of the horizon at the image centre is no better than before
(1.5 px from the road plane, against 1.4). Cityscapes, whose camera is level, changes by a point at most.

A tilt is used only if it brings the car boxes at least 15% closer to the fitted line, and is then kept
until a level horizon fits them better. Without the second part it was switched off and on whenever the
cars in view happened to fit both. The rule was chosen on the Cityscapes training cities with the boxes
tilted by up to 2.4° on purpose, where it cut the error from 17.5% to 10.6% and the switching to under a
third.

#### Pitch

At 40 m, one row of the 256-row frame is 5% of the distance on KITTI. The line fitted to the last 200 car boxes
gives the average horizon. The real one, by KITTI's 3D labels, typically moves by 2 rows within a second, and in a
tenth of all seconds by more than 5. All distances in the picture then shift together, which also looks like speed.

How fast old boxes fade, and how much car heights are assumed to vary, were chosen on the even-numbered drives of
KITTI tracking by the error of the distance: 0.2 s and 5%, out of ten settings. The odd-numbered
drives are the check. Detector boxes, true field of view:

| Drives | Horizon | Distance error, 0–10 / 10–20 / 20–40 / 40+ m | More than 25% off | Speed error at 40+ m | TTC error | Events | False warnings |
|---|---|---|---|---|---|---|---|
| Even (chosen on) | long fit only | 8.9% / 5.6% / 5.1% / 6.8% | 8.2% | 2.5 m/s | 14% | 2 of 2 | 5 |
| | follows the pitch | 8.5% / 4.9% / 4.6% / 6.0% | 4.8% | 1.6 m/s | 13% | 2 of 2 | 3 |
| **Odd (tested on)** | long fit only | 7.2% / 6.6% / 7.8% / 9.8% | 9.3% | 3.6 m/s | 11% | 9 of 10 | 9 |
| | **follows the pitch** | **6.4% / 6.1% / 6.2% / 6.4%** | **5.4%** | **2.0 m/s** | **8%** | **9 of 10** | **12** |

Distances, speeds and times are better on both halves. False warnings went down on one and up on
the other, from 14 to 15 in all. Two things limit it: with no car in view the horizon stays where the long fit
has it, and single images, as in the two tables of distances here, show no motion to follow.

`scripts/study_pitch.py`, with every setting, in [`results/distance/pitch.md`](../results/distance/pitch.md).

#### Lens distortion

KITTI and Cityscapes are published with the distortion of their lenses removed, so the tables above say nothing
about it. Dashcams are not corrected. A bend of −0.1 moves what is at the side of the picture by a tenth of half
its width, and a fisheye lens that sees 115° has −0.36.

**Finding the bend.** Twelve pictures from each Cityscapes city were bent on purpose by a known amount. KITTI
also publishes its original pictures, as its wide-angle lens took them, with their calibration: six were used from
each of 20 drives.

| Pictures | True bend | Median error | Largest error | Bend reported |
|---|---|---|---|---|
| Cityscapes as published (21 cities) | 0 | 0.00 | 0.00 | in none |
| Cityscapes, bent (3–21 cities) | −0.1 / −0.2 / −0.3 | 0.00 / 0.02 / 0.02 | 0.08 / 0.06 / 0.04 | in all |
| KITTI originals (20 drives) | −0.11 | 0.03 | 0.11 | in 14 |

**What it does to distances.** The detector's boxes on Cityscapes val, moved to where the bent lens would have
shown them. Median error (bias) for vehicles within 40 m, with everything else as in the pipeline.

| Bend | Not corrected: middle / sides of the picture | Corrected with the bend found |
|---|---|---|
| 0 | 10% (+4%) / 10% (+3%) | the same |
| −0.1 | 9% (−4%) / 9% (−5%) | 10% (+2%) / 9% (−1%) |
| −0.2 | 14% (−13%) / 13% (−11%) | 10% (+2%) / 9% (0%) |
| −0.3 | 22% (−21%) / 19% (−18%) | 10% (+4%) / 9% (+1%) |

A mild bend costs nothing, as the calibration of height and horizon absorbs it. A strong one costs as much as a
wrong field of view, and the correction brings the error back to that of the original pictures.

`scripts/evaluate_lens.py`, in [`results/distance/lens.md`](../results/distance/lens.md).

### Cityscapes 3D, the detector's own boxes

A different camera (48.7° lens, 1.2 m high, pitched 2–3° down) in other cities. The
[Cityscapes 3D](https://arxiv.org/abs/2006.07864) labels give 3D vehicle boxes on the 500 validation
images, of which 1,470 pass the same moderate filter. The detector finds 95% of them (98–99% under
40 m, 85% beyond) at IoU ≥ 0.5, and the errors below are over those it finds. Only the contact offset
was fitted on Cityscapes, on the training split.

`scripts/evaluate_cityscapes3d.py`, full tables in
[`results/distance/cityscapes3d_val.md`](../results/distance/cityscapes3d_val.md).

| Boxes and calibration | 0–10 m | 10–20 m | 20–40 m | 40+ m |
|---|---|---|---|---|
| Ground-truth full boxes (the projected 3D box), Cityscapes' own calibration | 5.4% (−2%) | 7.5% (−3%) | 12.3% (−5%) | 22.0% (−9%) |
| Ground-truth visible boxes, same calibration, no offset | 7.1% (+7%) | 6.8% (+2%) | 12.2% (−2%) | 21.4% (−5%) |
| Ground-truth visible boxes, same calibration, contact offset | 5.5% (−1%) | 7.4% (−2%) | 12.7% (−4%) | 22.3% (−7%) |
| D-FINE boxes, true FOV, self-calibrated from the detections, no offset | 14.5% (+15%) | 10.5% (+9%) | 11.6% (+6%) | 18.3% (+3%) |
| **D-FINE boxes, true FOV, self-calibrated, contact offset (the pipeline)** | **6.8% (+5%)** | **7.2% (+4%)** | **11.7% (+3%)** | **18.4% (+2%)** |
| D-FINE boxes, 90° FOV guess (the demo as is) | 56.6% (−57%) | 55.4% (−55%) | 54.4% (−54%) | 55.5% (−55%) |

- The detector's boxes cost little accuracy against ground-truth boxes. Self-calibration
  finds the horizon within 1–4 px of the camera's own calibration. Its camera height is rougher
  (1.05–1.31 m against 1.18–1.22 m).
- **Contact offset.** Near cars read 0.6 m too far under 10 m even with ground-truth visible boxes and
  the true calibration, but not when measured from the full box outline. On Cityscapes train the gap
  between the two is a fixed distance per class, the same under 20 m as beyond, and 0.64–0.82 m for
  cars whether the rear, front or side is in view
  ([`contact_offset_train.md`](../results/distance/contact_offset_train.md)). Subtracting it halves the
  end-to-end error under 10 m on validation cities, from 14.5% to 6.8%, and cuts the bias from +15%
  to +5%. The rest comes with self-calibration. KITTI's 2D labels are projected 3D boxes, so the
  KITTI numbers never showed this.
- **Hidden wheels.** A box that ends on something in front of the wheels ends above the hidden ground
  contact and reads too far. On Cityscapes train these are 2.3% of vehicles, with a median error of
  26% (bias +21%) against 11% for the rest. On val they are 2.4%, with 25% against 11%. The rule was
  proposed on val and checked on train (`scripts/study_contact_occlusion.py`,
  [`contact_occlusion_train.md`](../results/distance/contact_occlusion_train.md)). The table above
  still scores every matched box.
- **Hidden behind another car or person.** Segmentation cannot see this case, because a car in front
  of a car carries the same label. The boxes can: if nearer boxes cover at least 90% of a box's lower
  edge, only the upper part of the object is in view. On Cityscapes train, at any occlusion, these are
  1.8% of vehicles, with a median error of 33% (bias +23%) against 15% for the rest. On val they are
  1.6%, with 29% against 14%. A looser rule does harm: a box that is only partly covered still shows
  its wheels, and is as accurate as any other. For people the rule is right in about two of three
  cases, checked against the pixel labels (`scripts/study_hidden_objects.py`,
  [`hidden_objects_val.md`](../results/distance/hidden_objects_val.md)). The tracker takes neither the
  distance nor the growth of such a box.

## Distance intervals

The filter's `σ_Z` covers box noise only. The error that matters for an interval persists over a
whole drive: the road surface under the object (a roughly constant relative error) and the horizon (an
error that grows with distance). The interval is `Z · exp(±q · sqrt(1 + (Z/z0)²))`, with `z0` and `q`
from split conformal prediction ([`evaluation/conformal.py`](../evaluation/conformal.py)).

Vehicles are calibrated on two cameras: KITTI's labelled boxes, and Cityscapes 3D train run end to end
with the detector. Each camera gets its own quantile and the larger is used, so that KITTI's 13,744
vehicles do not outvote Cityscapes' 8,035. Cityscapes sets the width (q = 0.176 against KITTI's
0.121). The 90% interval is 8.2–12.2 m at 10 m, 15.5–25.8 m at 20 m and 27–60 m at 40 m.

`scripts/calibrate_range_intervals.py`, full tables in
[`results/intervals/range_intervals.md`](../results/intervals/range_intervals.md). Coverage of the 90%
interval for vehicles:

| Calibrated on → tested on | Coverage | Notes |
|---|---|---|
| **KITTI + Cityscapes train → Cityscapes val** (3 cities in neither) | **91.2%** | 89.6–95.9% per range bin; frankfurt 90.6%, lindau 79.2%, munster 94.1% |
| KITTI + Cityscapes train → KITTI drives held out (10-fold) | 96.5% | wider than KITTI needs |
| KITTI → KITTI drives held out | 90.1% | 26% of drives individually fall below 80% |
| KITTI → a held-out KITTI recording day (new camera) | 70–97% (89% pooled) | one day's roads are harder than the other three predict |
| KITTI → Cityscapes val | 79.8% | why the second camera is in the calibration |
| Cityscapes train → KITTI | 96.5% | |
| KITTI, FOV guessed | 61% | intervals assume the lens FOV is known |

A third camera is not guaranteed 90%. The spread over KITTI days and Cityscapes cities (70–97%) is the
realistic expectation. Pedestrian intervals are calibrated on KITTI alone and cover 85% on held-out
drives. Two-wheelers get none.

## Time to collision and the warning

The KITTI tracking labels follow each object through 21 drives (7,987 frames at 10 Hz, 13.3 minutes)
with a 3D box per frame, which gives a true closing speed: a line fitted to the box centre's forward
position over 0.7 s. Ground-truth TTC is the distance to the nearest corner over that speed, i.e.
constant velocity, the quantity the pipeline estimates.

### Labelled boxes

The labelled 2D boxes stand in for the detector, so this measures geometry, tracking and warning
logic. A second run adds noise to every box edge at the level the filters assume (0.5 px + 4% of box
height, fitted to the detector's jitter on the sample clips). Self-calibration runs per drive.

`scripts/evaluate_kitti_ttc.py`, with pedestrians and other calibrations, in
[`results/time_to_collision/ttc_kitti_tracking.md`](../results/time_to_collision/ttc_kitti_tracking.md).

Vehicles closing faster than 0.5 m/s, true field of view, self-calibrated. Cells: share of
object-frames with a TTC / median relative error / median bias (+ = later than the truth), with the
number of object-frames in brackets.

| TTC from | Truth 0–2 s (3,425) | 2–4 s (3,499) | 4–8 s (3,132) |
|---|---|---|---|
| Range rate (range filter) | 94% / 15% / +1% | 87% / 19% / +6% | 75% / 25% / −2% |
| Box expansion (scale filter) | 90% / 4% / +1% | 80% / 5% / +2% | 53% / 8% / +1% |
| **Both, the later one (what the warning uses)** | **89% / 8% / +5%** | **77% / 10% / +8%** | **51% / 15% / +7%** |
| Same, with box noise | 88% / 12% / +8% | 75% / 18% / +12% | 47% / 23% / +10% |
| Both, vehicles in the lane only | 97% / 11% / +1% (87) | 81% / 16% / +13% (225) | 49% / 14% / 0% (495) |

![Estimated against true time to collision on KITTI tracking, for distance over closing speed, box growth and both](assets/ttc_kitti.png)

*"Range rate" is distance over closing speed and "box expansion" is box growth. The dashed line is a perfect estimate.*

- **TTC does not need the field of view.** Box growth gives identical numbers with any calibration, and the
  combined TTC moves by at most 1 point when the field of view is guessed. With the road plane fitted to a
  drive's 3D labels it is 2–4 points worse, as that plane stays fixed while the car pitches.
- **Box growth is the better cue**, by about 4 times at short TTC. Taking the later of the two makes the
  combined TTC 5–8% late on average.
- **Vehicles in the lane** are fewer and harder: the error at 0–2 s is 11% rather than 8%.
- **Objects that are not closing** (4,599 vehicle frames) got a TTC under 4 s in 0% of frames. With box noise
  it is 1% for distance over closing speed alone, and still 0% for both together.

The warning is scored against the same rule applied to ground truth: an object whose centre is within
1.8 m of the camera's axis with a true TTC ≤ 2.5 s, and which will not have crossed the lane by then
(centre within 3.2 m). KITTI has no near-collisions. Its 12 such events
(7 with vehicles, 3 with pedestrians, 2 with a cyclist) are ordinary traffic that a constant-velocity model briefly
puts 2.5 s away. So this checks that the estimates reach the rule's decision, not that the rule
predicts crashes. Hit = a warning within the event (± 0.5 s). False = a warning while ground truth
stays clear (± 0.5 s).

| Warning from | Hits (of 12) | Median delay | False warnings (in 13.3 min) | Same, with box noise |
|---|---|---|---|---|
| **Both cues (shipped)** | **11** | **−0.2 s** | **9** | **11 hits, 16 false** |
| Range rate alone | 12 | −0.3 s | 16 | 11 hits, 29 false |
| Box expansion alone | 11 | −0.5 s | 8 | 11 hits, 19 false |

Two more warnings (three with noise) came while the truth was at caution level, and count as neither. Most
false warnings are about cars just outside the lane edge, or people beside the road whom the calibration placed
in the lane. With the true road plane there were 3 (9 with noise).

#### Objects that only cross

Until 22 December 2026 the warning and its test counted every object in the lane, including cars crossing a
junction ahead. That gave 26 events, and in 14 of them the labels show the object leaving the lane again
before the 2.5 s are up. This came to light on a sample clip: it warned about a car crossing at
9 m/s that was long gone when the time ran out. Both now leave such objects out.

This changes the numbers in two ways, so both are given, for the detector's boxes and today's pipeline. The
3.2 m follow from the size of a car. No threshold was fitted on KITTI.

| | Events caught | False warnings |
|---|---|---|
| Warning about every object in the lane, scored that way | 20 of 26 | 14 |
| The same, scored without crossing objects | 11 of 12 | 17 |
| **No warning for crossing objects, scored without them** | **11 of 12** | **15** |
| The same, scored with them | 14 of 26 | 13 |

### With the detector

The same 21 drives again, now from the images: D-FINE finds the objects, SegFormer flags hidden
wheels, and the code after the networks is the demo's own. The labels are used only for scoring, and
events, hits and false warnings are defined as above.

The first run gave 22 false warnings, and sorting them by eye showed that partly hidden objects were
the largest group. The rule for objects hidden behind others (see [Hidden behind another car or
person](#cityscapes-3d-the-detectors-own-boxes)) was added because of that. Its thresholds were chosen
on Cityscapes train, checked on Cityscapes val and not adjusted on KITTI, but the idea came from these
drives, so the second run is not a fully independent test. It gave 18.

Scoring the tracker then showed that low-score detections cost more than they gave. They were left
out by a choice made on half of these drives and tested on the other half (see
[Low-score detections](#low-score-detections)), which gave 14. Fitting the camera's sideways tilt (see
[Camera tilt](#camera-tilt)), done for the distances, left 13. These counts are by the earlier definition of an event.
The change for [objects that only cross](#objects-that-only-cross) made six of the warnings that had
counted as right false, and left 14. Letting the horizon follow the car's pitch, again chosen on half of
the drives for the distances (see [Pitch](#pitch)), gives the 15 below. No other rule or threshold changed.

`scripts/evaluate_kitti_fcw.py`, with every false warning and missed event listed, in
[`results/time_to_collision/warning_end_to_end.md`](../results/time_to_collision/warning_end_to_end.md).

| Boxes | Field of view | Hits (of 12) | Median delay | Warnings shown | False warnings (in 13.3 min) |
|---|---|---|---|---|---|
| **Detector (the pipeline)** | given | **11** | **0.0 s** | 28 | **15** |
| Detector | guessed (90°) | 11 | −0.1 s | 30 | 17 |
| Without following the pitch | given | 11 | +0.1 s | 27 | 14 |
| Without fitting the tilt | given | 11 | −0.2 s | 26 | 13 |
| With low-score detections | given | 11 | 0.0 s | 30 | 17 |
| Without the hidden-object rule | given | 11 | 0.0 s | 32 | 18 |
| Warning about crossing objects too | given | 11 | 0.0 s | 30 | 17 |
| Labelled | given | 11 | −0.2 s | 22 | 9 |
| Labelled, with box noise | given | 11 | −0.3 s | 29 | 16 |

The five rows in the middle each undo one choice and keep the others. Pitch and tilt are there for the
distances, and each costs a false warning or two. Two of the 28 warnings came while the truth was at caution
level, and count as neither.

Time to collision, field of view given. A missed detection counts as no estimate.

| Closing objects | Truth 0–2 s | 2–4 s | 4–8 s |
|---|---|---|---|
| Vehicles | 93% / 8% / +6% (3,488) | 85% / 12% / +7% (3,580) | 62% / 15% / +7% (3,180) |
| Vehicles in the lane | 100% / 16% / +13% (88) | 90% / 18% / +15% (228) | 61% / 13% / +4% (499) |
| People and cyclists | 64% / 20% / +19% (671) | 60% / 17% / +14% (1,388) | 27% / 22% / +4% (2,030) |

Without the hidden-object rule the errors are 8% / 12% / 16% for vehicles and 22% / 21% / 14% in the
lane, with estimates for 95% / 87% / 67% of vehicles. Part of the gain comes from giving no estimate for
the objects it sets aside.

The tracked distance to vehicles has a median error of 7% / 6% / 5% / 6% at 0–10 / 10–20 / 20–40 /
40+ m, with 95–100% of labelled vehicles found.

**Where the 15 false warnings come from**, sorted by eye from the frame where each one starts:

| Cause | Warnings |
|---|---|
| Really within 2.5 s, but 2.1–2.5 m from the centre instead of under 1.8 m | 6 |
| A bicycle parked at the roadside | 5 |
| A car or person partly hidden behind something else, so its box ends well above the road | 3 |
| Not a road user: a road-works beacon | 1 |

Partly hidden objects were at least nine of the 22 in the first run. Those that remain were covered too little for
the rule, or came into view just before the warning. The labelled boxes never show this kind, as KITTI
outlines the whole of a partly hidden car.

A second rule was tried and dropped: no warning about an object that the segmentation does not see in
most of its frames. It removed none of the 22. For its first 32 frames the segmentation also took the
garage wall for a vehicle, and the beacon was too small to judge. The rule was not adjusted, as that
would have meant tuning on this test.

An earlier version of this page listed one of the 22 as café chairs. KITTI's labels and a closer look show
people seated at the table with their legs hidden, so it is counted as partly hidden.

**The missed event** is a pedestrian 1.7 m from the centre, at the edge of the lane, for 4 frames.

**A bug this test found.** When an object's distance changed abruptly, the position filter could treat
every new measurement as an outlier and carry on past the camera, giving warnings about cars at −4 m.
It now restarts from the current box. This made the output sensible, but it barely changed the score:
false warnings went from 23 to 22 with the field of view given, and from 22 to 23 with it guessed.

### Real crashes and close calls

KITTI has no collisions, so the warning was also tested on Nexar's [collision prediction
dataset](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction) ([Moura et al.
2025](https://arxiv.org/abs/2503.03848)): dashcam videos saved when the car braked hard or sped up suddenly.
Half end in a collision or a close call with another vehicle, half are normal driving. The 1,344 test clips
are about 10 s long and stop 0.5, 1 or 1.5 s before the event. Each clip gets a score, and the result is the
average precision (AP), averaged over the three times. A guess gets 0.50.

The lenses and mounting positions are unknown and differ from video to video. The pipeline calibrates itself
on each clip, with the default field of view.

**The plan was fixed before any test clip was scored.** Changes are chosen on the 1,500 training videos
only, the test clips are scored once, and both results are reported: the warning as it is, and the improved
version.

| Test clips, scored once | Mean AP | 95% interval | 0.5 s before | 1 s | 1.5 s | All clips together |
|---|---|---|---|---|---|---|
| The warning as it is | 0.643 | 0.60–0.68 | 0.663 | 0.637 | 0.629 | 0.645 |
| Height of the tallest vehicle, alone | 0.702 | 0.66–0.75 | 0.744 | 0.688 | 0.674 | 0.704 |
| **Crash-risk model on the tracker** | **0.851** | 0.82–0.88 | 0.879 | 0.846 | 0.828 | 0.854 |

For comparison, the [BADAS paper](https://arxiv.org/abs/2510.14876) reports a single AP on the same clips:
0.86 for BADAS-Open, a video transformer trained by Nexar on the same 1,500 videos, and 0.58 for an
open-source rule-based collision warning. The last column is the closest match.

**As it is, the warning is not far above a guess.** On the training videos it came on in the last 3 s before
44% of the events, measured 0.5 s before them, but also in 19% of the normal clips. Of the events it missed,
39% had nothing in the lane at that point, in 42% something was in the lane but not clearly closing, and in
19% the time to collision was still above 2.5 s. The rule looks for a car ahead that gets closer. Many
crashes start from the side, at junctions or with a car cutting in.

**A small model on top of the tracker.** Gradient-boosted trees
([`inference/crash_risk.py`](../inference/crash_risk.py)) weigh 57 measurements together: size, growth and
sideways drift of the nearest vehicles, their distances and times to collision, and how much of the picture
is vehicle or road. It sees no pixels and takes under 1 ms a frame. The measurement it uses most follows
from the geometry: a vehicle whose box grows without drifting sideways is on a collision course, whichever
lane it is in. The type and size of the model were chosen from eleven candidates by five-fold
cross-validation over whole videos:

| Training videos, cross-validated | Mean AP |
|---|---|
| The warning as it is | 0.623 |
| Height of the tallest vehicle, alone | 0.716 |
| Logistic regression | 0.812 |
| Random forest | 0.846 |
| **Boosted trees, depth 3, 250 trees** | **0.847** |

On the test clips, with thresholds set on the training videos:

| | Normal clips set off | Events caught 0.5 s before | 1 s | 1.5 s |
|---|---|---|---|---|
| The warning, on in the last 3 s | 22% | 49% | 43% | 39% |
| Crash risk, as often as the warning | 21% | 87% | 76% | 66% |
| Crash risk, one training clip in ten | 12% | 74% | 59% | 45% |
| Crash risk, one training clip in twenty | 6% | 61% | 39% | 28% |

Correcting the lens does not help here. Half of the training videos bend the picture noticeably, yet taking
every lens as straight gives the same 0.623.

**What this does not show.** The test is half events and half normal clips, which is nothing like ordinary
driving, and the normal clips were saved because the car braked hard or sped up. In those the warning came
on about 160 times an hour. The model ranks moments well, but its output is not the chance of a crash: on
the three sample clips of the demo, where nothing happens, it still peaks at 0.6–0.8, and on the motorway
clip it would set off an alarm. The demo therefore shows the warning alone.

`scripts/evaluate_nexar.py` and `scripts/train_crash_risk.py`, tables in
[`results/crash_prediction/`](../results/crash_prediction). The videos are not redistributed here.

### Sample clips

These have no ground truth. The motorway clip vid1 never warns. On the highway in vid2, the car closes on a
slower one and gets a caution, down to just over 2.5 s. The suburban street in vid3 stays clear.

vid2 and vid3 were filmed through lenses that bend the picture (−0.24 and −0.38). Without the correction,
vid2 gives a 1.3 s warning as well. Without it and the rule for crossing objects, vid3 gives two false warnings, for
two cars that crossed the junction 7–8 m ahead while the camera car was standing or moving off at under 1 m/s. The second
car's box grows from 27 to 44 px on its way to the middle and shrinks again after it, which is what this lens
gives at a constant distance, to within 3 px. Either correction alone, the lens or leaving out crossing objects,
keeps the clip clear.

Lane markings give a rough check of the distances. In vid1 they repeat every 9 m (UK, 6 m mark and 3 m gap), which
puts the field of view at 58–61°. With the default guess of 90° its distances came out over 40% short, so the
demo's copy uses 60°. In vid2 they repeat every 40 ft (US) and agree with its distances to within 5%.

## Detection and segmentation

Cityscapes val, 500 images. `scripts/evaluate.py`, per-class tables in
[`results/segmentation_detection/cityscapes_val.md`](../results/segmentation_detection/cityscapes_val.md).

| Model | Result | Notes |
|---|---|---|
| D-FINE-M (used) | 31.4 AP / 47.9 AP50 | zero-shot; 7 classes, rider counted as person |
| Custom FCOS head | 8.6 AP / 19.0 AP50 | trained here on Cityscapes |
| SegFormer-B2 at 256×512 (used) | 64.2% mIoU | 94 ms per image |
| SegFormer-B2 at 1024×2048 | 79.9% mIoU | 2.1 s per image; NVIDIA reports about 81% |
| Custom EfficientNet-B3 + FPN at 256×512 | 58.5% mIoU | trained here on Cityscapes |

- AP is COCO-style (IoU 0.50:0.95, 101-point interpolation) against boxes taken from the instance
  masks. mIoU uses one confusion matrix over the whole split, on full-resolution labels.
- Reproducing close to NVIDIA's reported number at native resolution checks the evaluation. Running at
  256×512 for speed costs 15.7 points, mostly on thin and small classes (pole, traffic light).
- At its operating threshold the detector finds 90% of objects at least 48 px tall, 75% at 16–48 px
  and 31% under 16 px. Its weak classes are train (15.8 AP50, 23 boxes) and truck (29.2).
- The benchmark exposed a silent bug. The checkpoint names COCO's motorcycle class "motorbike", so no
  motorcycle was ever reported (AP50 0.0). Fixed, it scores 45.0 AP50, and the detector now refuses to
  load if any class is unmapped.

## Tracking

### Against KITTI's labels

The detector's boxes on the 21 KITTI tracking drives go through the demo's tracker, and the result is
scored for KITTI's two classes. HOTA ([Luiten et al. 2021](https://arxiv.org/abs/2009.07736)) combines
how many objects are found (DetA) with how well each keeps one identity (AssA). MOTA counts misses,
false boxes and identity changes, and IDF1 scores the best pairing of true and tracked identities.

`scripts/evaluate_kitti_tracking.py`, with every drive, in
[`results/tracking/kitti_tracking.md`](../results/tracking/kitti_tracking.md).

| | HOTA | DetA | AssA | MOTA | IDF1 | Identity changes | Tracked for over 80% of their time |
|---|---|---|---|---|---|---|---|
| Cars (18,689 boxes) | 70.3 | 67.2 | 74.5 | 79.6 | 85.3 | 132 | 366 of 489 |
| Pedestrians (8,485 boxes) | 48.3 | 43.9 | 54.8 | 41.7 | 65.2 | 96 | 87 of 152 |

**These are not comparable with the KITTI leaderboard.** Only the middle 2:1 part of the image is scored,
as the demo sees no more. The detector also calls riders people, so a person box on a cyclist counts
neither way; counted as false, pedestrians get 47.6 HOTA and 38.1 MOTA. Otherwise the rules are KITTI's
([`evaluation/kitti_mot.py`](../evaluation/kitti_mot.py)). The metrics are implemented here from the
published definitions and tested on cases worked out by hand and against a brute-force version. They have
not been compared with the output of the official scorer, TrackEval; `--export` writes files it can read.

The same detections through other versions of the tracker:

| | Cars: HOTA / MOTA / identity changes | Pedestrians |
|---|---|---|
| **The tracker** | **70.3 / 79.6 / 132** | **48.3 / 41.7 / 96** |
| With low-score detections, as before | 69.9 / 78.0 / 140 | 45.7 / 25.4 / 105 |
| Without enlarging small boxes to match them | 69.9 / 79.5 / 166 | 48.3 / 42.4 / 101 |
| Without predicting where a box will be | 70.3 / 79.1 / 194 | 46.0 / 40.5 / 151 |
| Without picking up objects lost for up to 1.5 s | 69.9 / 79.6 / 156 | 47.6 / 42.9 / 114 |
| Without the last three | 69.2 / 79.1 / 243 | 45.0 / 43.3 / 179 |
| The tracker's boxes with perfect identities | 72.8 / 80.4 / 0 | 50.4 / 42.9 / 0 |

- **Detection limits the score more than association does.** Perfect identities would add only 2.5
  points of HOTA for cars and 2.1 for pedestrians.
- **Predicting motion helps most with identities**, with 62 fewer changes for cars and 55 for pedestrians.
- **Identities change mostly behind other objects and between neighbours.** Of the 132 changes for cars,
  45 came after the car was mostly hidden and 40 with the old identity moving to a neighbour. For
  pedestrians it was 35 and 33 of 96, and 39 of the 96 were in the crowded drive 0019.

### Low-score detections

ByteTrack keeps a track going on detections the network is unsure about, which bridges short gaps. In the
first score of the tracker this cost more than it gave, mainly for people: 4,172 person boxes matched no
pedestrian, and about 1,700 of those had nothing labelled near them. The 12 longest such tracks were
mostly road signs, beacons, shop displays and a parked scooter, with a few that may be people KITTI did
not label.

`scripts/study_unsure_detections.py` compares 13 settings: the lowest score used (0.1 to 0.5) and how long
weak detections alone may carry a track. The rule was fixed first: take the highest HOTA, averaged over
the two classes, on the even-numbered drives, as long as no warning event is lost there, and test it on the
odd-numbered ones. Leaving weak detections out entirely came first. With the halves swapped it came first
again. Every setting is in
[`results/tracking/unsure_detections.md`](../results/tracking/unsure_detections.md).

| Drives | Low-score detections | Cars: HOTA / MOTA | Pedestrians | False warnings | Events caught |
|---|---|---|---|---|---|
| Even (chosen on) | used | 72.6 / 84.4 | 43.3 / 2.5 | 4 | 2 of 2 |
| | left out | 73.1 / 85.0 | 44.6 / 23.2 | 3 | 2 of 2 |
| **Odd (tested on)** | used | 67.3 / 71.6 | 46.3 / 31.4 | 13 | 9 of 10 |
| | **left out** | **67.7 / 74.3** | **49.3 / 46.5** | **12** | **9 of 10** |

The idea to look at this setting came from a score over all 21 drives, so the odd half was not entirely
unseen. The tracker's other settings were not chosen on KITTI.

### Filter consistency on the sample clips

The sample clips have no tracking ground truth, so these are proxies for fragmentation and filter
consistency, not accuracy. NIS (normalised innovation squared) compares the position filter's
surprises with the noise it expects; for a consistent filter its mean is 2.

`scripts/tracking_report.py`, saved in
[`results/tracking/tracking_report.md`](../results/tracking/tracking_report.md).

| Clip | Track IDs | Mean track lifetime | Tracks ≥ 2 s | Range-filter NIS, mean (ideal 2) |
|---|---|---|---|---|
| vid1 (highway, 10 Hz) | 56 | 2.5 s | 23% | 1.00 |
| vid2 (highway, hood in view, 12 Hz) | 34 | 1.7 s | 26% | 1.88 |
| vid3 (suburban, 10 Hz) | 27 | 4.7 s | 59% | 1.12 |

The hidden-wheels rule matters here. Before it, vid2's mean NIS was 5.7 (10.2 under 20 m). The excess
came from four oncoming cars behind a concrete median, whose boxes ended at the top of the wall. With
it, the mean was 3.1 (1.7 under 20 m). Setting aside objects hidden behind others brought it to 2.7,
and from 2.8 to 2.0 on vid1. Leaving out low-score detections gave 1.4, 2.1 and 1.0, fitting the
tilt 1.4, 2.4 and 1.3, correcting the lens 1.5, 2.3 and 1.3, and letting the horizon follow the car's pitch
the values above. They are now below 2 on all three, so the filter expects more noise than it sees. This check also caught a bug in the first version of the tilt, which no benchmark showed: when the tilt
was switched on, a far car close to the horizon was moved to 500 m, and its filter then took every
measurement for an outlier (13.6 on vid1). Such a track now starts again from its next box.

The price of leaving out low-score detections is shorter tracks: the mean
lifetime was 3.2, 2.4 and 4.9 s with low-score detections.

## Limitations in detail

- **Detection.** The detector has not been fine-tuned on dashcam video. COCO has no "rider" class, so
  a cyclist is a person plus a bicycle.
- **Flat road.** Where the road rises or falls ahead, distances are off. The horizon follows the car's pitch only
  while other cars are in view.
- **The lens** is described by one number, measured from the video. With few straight edges in view, a mild bend
  goes unnoticed (6 of KITTI's 20 original drives), and it is taken to be centred in the picture.
- **Contact offset is one number per class.** Individual cars vary around it (the middle half of cars:
  0.3–1.2 m). Pedestrians get none, as there are no 3D pedestrian labels to fit it on.
- **Hidden wheels** are caught only when segmentation labels the occluder. Behind another car
  the boxes are compared instead, which needs both objects to be detected and most of the lower edge
  to be covered. Partly hidden cars and people still cause a fifth of the false warnings.
- **Field of view.** With it guessed, the 90% intervals cover only 61%, so they are switched off. The
  contact offset, in true metres, then also over-corrects (−48% to −57% under 10 m on Cityscapes).
- **Real crashes** are recognised only about half a second to a second and a half ahead, on clips chosen for the purpose.
  How often the crash-risk model would be wrong in ordinary driving has not been measured.
- **Lane position depends on distance**, so a badly calibrated camera can put bystanders in the lane
  (drive 0019 above).
- **Predicted trajectories** assume constant velocity and do not compensate for the camera car's own
  motion.

## Reproducing

Install with `pip install -e ".[demo,platform,dev]"`. The datasets need free accounts and cannot be
redistributed, so they are not in this repository.

| Data | Files | Folder | Script |
|---|---|---|---|
| [Cityscapes](https://www.cityscapes-dataset.com/downloads/) | `gtFine_trainvaltest.zip`, `leftImg8bit_trainvaltest.zip` | `data/cityscapes/` | `evaluate.py` |
| Cityscapes 3D (same site) | `gtBbox3d_trainvaltest.zip` | `data/cityscapes/gtBbox3d/` | `evaluate_cityscapes3d.py`, `fit_contact_offset.py`, `study_contact_occlusion.py`, `study_hidden_objects.py`, `evaluate_lens.py` (after the last one) |
| [KITTI object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) | training labels, calibration, development kit (21 MB, no images) | `data/kitti/training/{label_2,calib}/`, `data/kitti/devkit_object/mapping/` | `evaluate_kitti.py`, `calibrate_range_intervals.py` |
| [KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) (optional) | calibration files, and a few pictures from any `_extract` drives | see the script | `evaluate_lens.py --kitti-raw` |
| [Nexar collision prediction](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction) | fetched by the script a few videos at a time, analysed and deleted (about 12 hours); needs a Hugging Face login with access to the dataset | `data/nexar/` | `evaluate_nexar.py --prepare train` and `--prepare test`, then `train_crash_risk.py`, then `evaluate_nexar.py` |
| [KITTI tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) | training labels, calibration (10 MB); left colour images (16 GB) for `evaluate_kitti_fcw.py`, whose saved detections the last three read | `data/kitti/tracking/training/{label_02,calib,image_02}/` | `evaluate_kitti_ttc.py`, `evaluate_kitti_fcw.py`, `evaluate_kitti_tracking.py`, `study_unsure_detections.py`, `study_pitch.py` |

Each script writes a Markdown and a JSON file to `results/`, and most accept `--limit N` for a
quick check. The distance, time-to-collision and tracking evaluations take about a minute each on an Apple
M3 Pro, the interval calibration about 10, and the segmentation benchmark about 25. The warning test
with the detector takes about an hour the first time. It saves the networks' output, so scoring it
again takes under a minute.

The geometry is also unit-tested against synthetic projections
([`test_geometry.py`](../tests/test_geometry.py), [`test_kitti.py`](../tests/test_kitti.py)): exact
distance recovery under true calibration, and joint recovery of horizon, camera height and sideways
tilt from wrong priors.

**Training the custom network.** Cityscapes train (2,975 images) at 256×512 on an Apple M3 Pro, in two
stages: segmentation first (`python scripts/train.py --stage seg`), then segmentation and detection
together from there (`--stage joint`). The settings are in [`training/config.py`](../training/config.py).
The joint loss learns its task weights ([Kendall et al. 2018](https://arxiv.org/abs/1705.07115)).

**Hosting the demo.** `python scripts/build_space.py --out ../neuraldrive-space` writes a folder ready
to upload as a Hugging Face Space; the [live demo](https://huggingface.co/spaces/saksham-seth/neuraldrive) is built
this way.

## References

- SegFormer: [Xie et al., NeurIPS 2021](https://arxiv.org/abs/2105.15203)
- D-FINE: [Peng et al., ICLR 2025](https://arxiv.org/abs/2410.13842)
- FCOS: [Tian et al., ICCV 2019](https://arxiv.org/abs/1904.01355)
- MiDaS: [Ranftl et al., TPAMI 2022](https://arxiv.org/abs/1907.01341)
- Monocular range for FCW: [Stein, Mano & Shashua, IV 2003](https://ieeexplore.ieee.org/document/1212895)
- Cityscapes 3D: [Gählert et al., CVPRW 2020](https://arxiv.org/abs/2006.07864)
- Split conformal prediction: [Lei et al., JASA 2018](https://arxiv.org/abs/1604.04173)
- Lens distortion with one parameter: [Fitzgibbon, CVPR 2001](https://doi.org/10.1109/CVPR.2001.990465)
- Putting objects in perspective: [Hoiem, Efros & Hebert, CVPR 2006](https://dhoiem.cs.illinois.edu/projects/pop/)
- ByteTrack: [Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)
- C-BIoU tracker: [Yang et al., WACV 2023](https://arxiv.org/abs/2211.14317)
- HOTA: [Luiten et al., IJCV 2021](https://arxiv.org/abs/2009.07736)
- Nexar crash videos: [Moura, Zhu & Zvitia 2025](https://arxiv.org/abs/2503.03848), and Moura & Zvitia, "Nexar Collision
  Dataset", [Hugging Face 2025](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction)
- BADAS: [Goldshmidt et al. 2025](https://arxiv.org/abs/2510.14876)
- KITTI: [Geiger, Lenz & Urtasun, CVPR 2012](https://www.cvlibs.net/datasets/kitti/)
- Multi-task loss weighting: [Kendall, Gal & Cipolla, CVPR 2018](https://arxiv.org/abs/1705.07115)
- Cityscapes: [Cordts et al., CVPR 2016](https://www.cityscapes-dataset.com)
