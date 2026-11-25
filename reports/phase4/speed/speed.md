# Detector speed (CPU, batch 1)

Written by `scripts/39_detector_story.py`. Same predict settings as `scripts/31_detect_video.py` (1088 px, retina masks, conf 0.05). Wall time per frame incl. pre- and post-processing; models interleaved per frame in random order. Accuracy = val F1 / AP50, mean of 2 seeds (seed range in brackets). Video hours: CPU hours to process every frame. Network / masks: Ultralytics' own split of the time (median ms): the network itself vs. post-processing (full-resolution masks for ~60 bees), which costs the same for every model.

## 4 thread(s): arm (Apple M4 Pro), n = 156 frames per model (52 frames x 3), 2026-11-18 12:17

| model | params (M) | p50 s | p90 s | p99 s | network / masks ms | F1 val | AP50 val | CPU h for our 48 min | CPU h per 12-h day |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26n-seg | 3.1 | 0.077 | 0.092 | 0.109 | 37 / 39 | 0.951 (0.950–0.952) | 0.981 (0.980–0.982) | 3.7 | 56 |
| YOLO26s-seg (v1) | 11.4 | 0.102 | 0.119 | 0.223 | 68 / 33 | 0.958 (0.957–0.959) | 0.981 (0.977–0.984) | 4.9 | 74 |
| YOLO26m-seg | 27.0 | 0.176 | 0.195 | 0.206 | 143 / 31 | 0.957 (0.951–0.962) | 0.981 (0.979–0.982) | 8.5 | 127 |
| YOLO11s-seg | 10.1 | 0.103 | 0.118 | 0.129 | 63 / 38 | 0.958 (0.957–0.958) | 0.978 (0.977–0.978) | 4.9 | 74 |
| YOLOv8s-seg | 11.8 | 0.113 | 0.130 | 0.163 | 62 / 48 | 0.947 (0.944–0.951) | 0.976 (0.976–0.977) | 5.4 | 81 |
