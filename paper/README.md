# Final report (IEEE conference format, 8 pages max)

`main.pdf` is the compiled report. Edit the `.tex` files, then rebuild.

## Who writes what

| File | Content | Owner |
|---|---|---|
| `sections/method_camera.tex`, `exp_camera.tex`, `failure_camera.tex` | Camera-only detector (YOLO11): method, results, failure analysis | camera teammate |
| `sections/method_lidar.tex`, `exp_lidar.tex`, `failure_lidar.tex` | LiDAR-only detector: method, results, failure analysis | LiDAR teammate |
| `sections/method_fusion.tex`, `exp_fusion.tex`, `failure_fusion.tex`, `figures/arch.tex` | Camera+LiDAR fusion (BEVFusion) and ROS 2 deployment | Christian |
| `main.tex` (abstract, intro, related work, conclusion), `method_common.tex`, `exp_common.tex`, `exp_comparison.tex` | Shared sections | everyone |

Red `[TODO: ...]` text and gray "To be written" boxes mark what is still missing. Replace each gray `\placeholder{...}` box with your text.

## Build

Overleaf: upload the whole `paper/` folder and compile `main.tex` (pdfLaTeX).

Locally (MiKTeX or TeX Live):

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## Rules from the assignment

- 8 pages maximum including references. The updated camera-inclusive draft is 7 pages including references. LiDAR sections remain placeholders; recompile and condense as needed after adding them. If space runs out, the fusion ablation table (Table IV) or the demo figure can be shrunk.
- Diagrams and plots must be vector graphics: draw them in TikZ/pgfplots (see `figures/arch.tex` and the plots in `sections/exp_fusion.tex`) or include `.pdf`/`.eps` files. Photos and screenshots (like `figures/demo_frame.png`) may be raster.
- Add references to `refs.bib` and cite them with `\cite{key}`.

## Remaining before submission

- LiDAR teammate: complete the three LiDAR sections and add native findings to abstract, introduction, setup, comparison and conclusion.
- Confirm exporter Z conventions and LiDAR camera-use metadata; retain provisional labels until verified.
- Confirm camera CPU model, offline hardware, and final team demo URL.
- Verify inherited bibliography and fusion claims with their author; confirm final page count.
- Repository organization is not assumed; code link remains the existing repository URL.
