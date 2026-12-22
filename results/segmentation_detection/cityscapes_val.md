# Segmentation and detection: Cityscapes val (500 images)

Run 2026-12-21T10:34:35+00:00 on mps (macOS-26.3-arm64-arm-64bit). Checkpoint: `checkpoints/best_model.pt`. Re-run 2026-12-21T10:37:25+00:00: dfine.

## Segmentation (19 classes)

| Model | mIoU (standard, full-res labels) | mIoU (legacy, 256x512 labels) | ms / image |
|---|---|---|---|
| segformer_256x512 | **64.2** | 64.1 | 94 |
| segformer_1024x2048 | **79.9** | 79.5 | 2090 |
| custom_256x512 | **58.5** | 58.5 | 63 |

Per-class IoU (standard protocol):

| Class | segformer_256x512 | segformer_1024x2048 | custom_256x512 |
|---|---|---|---|
| road | 96.1 | 98.3 | 95.5 |
| sidewalk | 73.8 | 86.2 | 67.9 |
| building | 87.1 | 93.0 | 85.6 |
| wall | 51.8 | 59.1 | 45.9 |
| fence | 47.7 | 58.5 | 40.9 |
| pole | 41.6 | 68.5 | 29.8 |
| traffic light | 45.4 | 75.1 | 29.9 |
| traffic sign | 56.2 | 81.2 | 45.7 |
| vegetation | 86.7 | 93.1 | 85.4 |
| terrain | 56.1 | 64.6 | 51.6 |
| sky | 90.4 | 95.3 | 88.7 |
| person | 62.3 | 83.6 | 56.6 |
| rider | 43.3 | 64.2 | 32.5 |
| car | 87.8 | 95.3 | 85.8 |
| truck | 71.5 | 81.3 | 68.5 |
| bus | 71.2 | 86.8 | 67.9 |
| train | 54.4 | 83.6 | 51.3 |
| motorcycle | 38.9 | 71.8 | 29.4 |
| bicycle | 58.3 | 79.3 | 53.0 |

## Detection (boxes in the 256x512 model frame)

| Detector | AP (7 cls) | AP50 | AP75 | AP (8 cls, strict) | ms / image |
|---|---|---|---|---|---|
| fcos | **8.6** | **19.0** | 6.6 | 8.0 | 99 |
| dfine | **31.4** | **47.9** | 32.0 | 26.7 | 90 |

Per-class AP50 (7 classes, rider merged into person):

| Class | GT boxes | fcos | dfine |
|---|---|---|---|
| person | 3822 | 20.5 | 58.9 |
| car | 4578 | 37.5 | 74.1 |
| truck | 93 | 21.1 | 29.2 |
| bus | 98 | 27.5 | 61.8 |
| train | 23 | 11.9 | 15.8 |
| motorcycle | 148 | 4.4 | 45.0 |
| bicycle | 1133 | 10.0 | 50.5 |

Recall at each detector's operating threshold, IoU >= 0.5, by GT box height:

| GT height | GT boxes | fcos (thr 0.38) | dfine (thr 0.5) |
|---|---|---|---|
| h<16px | 4684 | 0.0% | 30.6% |
| 16-48px | 4059 | 10.5% | 74.5% |
| h>=48px | 1152 | 43.5% | 89.8% |

GT boxes come from instance masks (visible extent), ignoring boxes under 8 px at full resolution, matching training. Crowd/group regions are not treated as ignore, so AP is slightly pessimistic versus the official instance-level protocol. FCOS was trained on Cityscapes train; D-FINE never saw Cityscapes, so its numbers are zero-shot.
