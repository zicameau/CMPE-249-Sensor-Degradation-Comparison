# LiDAR lane: slide content

Numbers as of 2026-11-18: full-val sweep 28 / 41 runs finished (missing_sweeps still running). Figures are in `figures/`.

---

## Slide 1: LiDAR-only baseline, reproduced

**Title:** LiDAR-only 3-D detection: reproduced, then stressed

- Model: BEVFusion LiDAR-only (TransFusion-L, 0.075 m voxels), nuScenes val, 10 sweeps
- Reproduction check on the full val set (6,019 samples, laptop RTX 4050):

| | mAP | NDS |
|---|---|---|
| Published | 64.68 | 69.28 |
| Ours | **64.69** | **69.25** |

- Four corruptions, 5 severities each, 41 evaluations: **point drop, beam reduction, range limit, missing sweeps**
  (applied to each raw sweep before merging; 3 seeds for the random ones)
- Metrics: nuScenes mAP / NDS, retention vs clean (RR), scene-bootstrap CIs

*Speaker note:* nothing else ran until the published number reproduced. The deterministic-sweep protocol I use for the
sweep gives 64.66 on clean, so it does not change the baseline.

---

## Slide 2: What breaks LiDAR-only (full val set)

**Title:** Range and beam loss hurt most; point loss and history loss are survivable

Retention = mAP / clean mAP (0.6466), full val, severity 1 to 5:

| Corruption | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| Range limit (50/40/30/20/10 m) | 100% | 95% | **78%** | 45% | 8% |
| Beam reduction (24/16/12/8/4 of 32) | 88% | 72% | 51% | 28% | 8% |
| Point drop (10/25/40/60/80 %) | 99% | 98% | 96% | 90% | 74% |
| Missing sweeps (20 to 100 %) | S1: 99% | running | | | |

- Losing geometry (range, beams) is far worse than losing a random share of points
- Point drop is almost free up to 40 %: the model has redundant points
- Visual: `figures/fig1_lidar_degradations.png`

*Speaker note:* mean of 3 seeds for point drop; seed spread is under 0.003 mAP. The full-val CIs and failure thresholds come
when the sweep finishes.

---

## Slide 3: Versus camera and fusion (same 81 mini-val samples)

**Title:** The sensors fail in different places

| Same corruption | Camera (YOLO11s) | Fusion (C+L) | LiDAR-only |
|---|---|---|---|
| Darkening x0.1 | 59% | 90% | **100%** |
| Blur 10 px | 37% | 90% | **100%** |
| Range 30 m | n/a | 84% | 84% |
| 75 to 80 % points dropped | n/a | 92% | 79% |

- LiDAR is immune to lighting and blur; the camera loses the most
- Range loss hurts fusion exactly as much as LiDAR-only: **cameras do not recover range**
- Cameras rescue density loss (point drop, missing sweeps), not range
- Recall by distance on the same 1,310 objects: LiDAR **89 / 67 / 10 %** at 0-20 / 20-40 / 40+ m vs camera
  **60 / 44 / 33 %**; LiDAR sees nothing beyond 54 m
- Visuals: `figures/fig2_camera_degradations.png`, `figures/fig3_recall_by_distance.png`

*Speaker note:* camera is 2-D AP50, the others 3-D mAP, so compare retention, not absolute numbers.

---

## Slide 4: Takeaways and caveats

**Takeaways**
- LiDAR-only is the robust choice for lighting and image quality, the fragile one for range and beam loss
- Fusion's real benefit here: it fills in sparse LiDAR and sees beyond 54 m. It does not extend range
- ROS 2 LiDAR node works (matches offline output); about 0.3 to 0.5 s per frame on the laptop GPU, not real time

**Caveats (say them out loud)**
- Mini-val has 2 scenes, so cross-lane numbers are indicative; mini retains up to 6 points more than full val
- Beam-reduction implementations differ between lanes, so the 4-beam comparison is not valid yet
- Severity levels differ per lane; only matched conditions are compared
- Full-val sweep not finished; run on a laptop GPU, not the A40

**Next:** finish the sweep, add bootstrap CIs, mRR and failure thresholds; align the beam definition; CenterPoint
(converted weights already work on mini) and Sonata probe if time allows
