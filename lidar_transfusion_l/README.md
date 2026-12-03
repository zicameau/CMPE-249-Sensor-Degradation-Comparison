# LiDAR-only lane: TransFusion-L

Owner: Trevor O'neil. The released BEVFusion LiDAR-only checkpoint (TransFusion-L), evaluated under LiDAR corruptions on nuScenes mini-val and the full validation set, plus ROS 2 corruption and detector nodes.

| Where | What |
|---|---|
| [`lidar/README.md`](lidar/README.md) | Lane status, corruption definitions, full runbook (Docker, data, reproduction gate, sweep, bootstrap) |
| [`lidar/report/CROSS_LANE_REPORT.md`](lidar/report/CROSS_LANE_REPORT.md) | Cross-lane comparison: LiDAR-only vs. camera vs. fusion |
| [`lidar/results/`](lidar/results/) | Full-val reproduction gate, mini-val sweep CSVs, distance recall, partial full-val sweep |
| [`lidar/sdc_lidar/`](lidar/sdc_lidar/) | Corruptions, multi-sweep accumulation, BEVFusion pipeline plugin, ROS helpers |
| [`lidar/scripts/`](lidar/scripts/) | Sweep driver, info-file builder, CenterPoint converter, exporter Z-offset check, ROS checks |
| [`lidar/ros2/`](lidar/ros2/) | ROS 2 packages: `lidar_corruption` and `lidar_detector` |
| [`lidar/docker/`](lidar/docker/) | Dockerfile (CUDA 11.3), `Dockerfile.ros` (ROS 2 Foxy), `Dockerfile.sonata` |
| [`common/`](common/) | Shared nuScenes evaluation with scene-bootstrap CIs, robustness ratios, shared results-CSV writer, recall tools |

Commands in the lane docs run from this folder (it is mounted as `/workspace/sdc` in the container). Unit tests: `pip install numpy scipy pytest && python -m pytest`.
