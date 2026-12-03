# Fusion lane: BEVFusion (camera + LiDAR)

Owner: Christian Oh. The model code (degradation pipeline, sweep script, ROS 2 replay/node/evaluator) is in the [`bevfusion/`](bevfusion/) submodule, which points to the fork [christiankso/bevfusion](https://github.com/christiankso/bevfusion) (branch `cmpe249-fixes`). Fetch it with `git submodule update --init` from the repository root. The final report is in [`../paper/`](../paper/).

- [Setup and replication guide](docs/bevfusion_setup.md): from a fresh Windows PC to the baseline and degradation results
- [Degradation tests](docs/degradation.md): options, what each simulates, and how to run the sweep
- [Clean baseline results](results/baseline_fusion.md): nuScenes-mini mAP / NDS and the fixes needed to run upstream BEVFusion
- [Degradation results](results/degradation_fusion.md): accuracy under 23 LiDAR and camera stress conditions, and where each one breaks down
- [Fusion robustness](results/degradation_combined.md): how much the camera rescues degraded LiDAR, and combined weather/hardware scenarios
- [ROS 2 pipeline](docs/ros2_pipeline.md): replay publisher and BEVFusion node, how they work and how to run them
- [ROS 2 baseline](results/ros2_baseline.md): correctness check against offline results, real-time latency and throughput
- [ROS 2 timing stress](results/ros2_timing_stress.md): faster replay, camera clock offset and delay, speed under degradation, real-time accuracy, CPU/GPU/memory
- [ROS 2 live demo video](results/ros2_live_demo.mp4): bird's-eye LiDAR view with BEVFusion boxes, front camera, and live rate/latency stats while replaying both mini-val scenes
- [Notes.md](Notes.md): raw setup notes (Docker build edits, dataset download/unzip commands)
