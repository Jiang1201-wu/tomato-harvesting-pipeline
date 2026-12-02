# Event-Triggered Replanning for a Tomato Harvesting Pipeline (YOLO11n + RRT)

Code and result files for the paper:

> **Event-Triggered Replanning under Visual Uncertainty for a Tomato Harvesting
> Pipeline with YOLO11n and RRT**

The pipeline couples YOLO11n maturity detection, field-of-view coordinate
mapping, and RRT/RRT* planning with an event-triggered replanning rule based on
a distance-adaptive deadband (8 mm far from the goal, 1 mm near it).

## Repository layout

```
code/                     experiment and analysis scripts
dataset/split_manifest.csv  per-image split and target counts (578/65/161)
weights/tomato_laboro_best.pt  seed-0 YOLO11n weights (5.2 MB)
results/                  CSV/PNG outputs used in the paper
results/figures_ieee/     the three paper figures
results/citation_support_table.csv  per-reference support audit
```

Raw Laboro images are **not** included; see [DATASET.md](DATASET.md) for the
download link, license (CC BY-NC-SA 4.0), and conversion steps.

## Environment

Tested with Python 3.10.22 on Windows, CPU only:

```bash
python -m pip install -r requirements.txt
```

Key versions: `torch==2.14.1` (CPU), `torchvision==0.29.1`,
`ultralytics==8.4.183`, `opencv-python==5.0.0.93`.

## Data preparation

```bash
python code/laboro_to_yolo.py --src data/laboro_raw --dst data/laboro_yolo
```

This writes 578/65/161 train/val/test images in YOLO format with three merged
maturity classes. `dataset/split_manifest.csv` records the exact split used in
the paper.

## Reproduction

All commands are run from the repository root. Seeds are fixed in the scripts;
path lengths and detection metrics are reproducible, while wall-clock times
depend on the machine.

### Detection

| Paper item | Command | Output |
|---|---|---|
| Seed-0 model | `python code/train_yolo_laboro.py --seed 0` | `runs/detect/laboro_yolo11n/` |
| Seeds 1 and 2 | `python code/train_yolo_laboro.py --seed 1` (then `2`) | separate run directories |
| Test metrics | `python code/evaluate_yolo_laboro.py` | `results/laboro_eval_metrics.csv` |
| Three-seed variance | `python code/evaluate_yolo_seeds.py` | `results/yolo_seed_variance.csv` |
| PR arrays / Fig. 1 | `python code/export_pr_arrays.py` | `results/pr_arrays.*` |
| Confusion matrix | `python code/plot_confusion_matrix.py` | `results/yolo_confusion_matrix.csv` |

### Traditional CV baseline

| Paper item | Command | Output |
|---|---|---|
| 640 x 640 timing | `python code/measure_cv_640.py` | `results/cv_640_timing.csv` |
| YOLO vs CV (161 + 9 images) | `python code/compare_yolo_vs_cv.py` | `results/vision_comparison_stats.csv` |
| 169-config sweep (validation) | `python code/cv_param_sweep.py` | `results/cv_param_sweep_val.csv` |
| Global best + test evaluation | `python code/cv_param_sweep_finalize.py` | `results/cv_param_sweep_test.csv` |

### Planning

| Paper item | Command | Output |
|---|---|---|
| 500 RRT trials / Fig. 2 | `python code/rrt_with_vision.py` | `results/rrt_500_runs.csv` |
| Timing plots | `python code/plot_distribution.py` | `results/rrt_time_*.png` |
| RRT vs RRT* (single map) | `python code/rrt_vs_rrt_star.py` | `results/rrt_vs_rrt_star_dense50.png` |
| 12-map RRT* benchmark | `python code/rrt_star_map_set.py` | `results/rrt_star_map_set_*.csv` |
| Informed-RRT* | `python code/informed_rrt_star.py` | `results/informed_*.csv` |
| Anytime thresholds | `python code/anytime_informed_rrt.py` | `results/anytime_*.csv` |

### Closed loop, multi-target, and pseudo-3D

| Paper item | Command | Output |
|---|---|---|
| Deadband / periodic baselines (Table I) | `python code/deadband_periodic_experiments.py` | `results/deadband_sweep.csv`, `results/periodic_baseline.csv` |
| Adaptive trigger | `python code/adaptive_trigger_experiments.py` | `results/adaptive_trigger_*.csv` |
| Adaptive validation | `python code/adaptive_validation.py` | `results/adaptive_validation.csv` |
| Estimator ablation | `python code/estimator_ablation.py` | `results/estimator_ablation.csv` |
| Target-clustered bootstrap | `python code/cluster_bootstrap.py` | `results/cluster_bootstrap.csv` |
| Closed-loop simulation | `python code/visual_servo_closed_loop.py` | `results/cl_sim_*.csv` |
| Multi-target ordering | `python code/multi_target_harvest.py` | `results/mt_sim_*.csv` |
| Scan-order baseline | `python code/scan_order_baseline.py` | `results/scan_order_baseline.csv` |
| 2-opt sequence | `python code/two_opt_sequence.py` | `results/two_opt_*.csv` |
| 2-opt breakdown | `python code/two_opt_breakdown.py` | `results/two_opt_breakdown_*.csv` |
| Pseudo-3D closed loop (Table II) | `python code/rrt_3d_pseudo.py` | `results/cl_sim_3d_*.csv` |
| Blocked-height pseudo-3D | `python code/m6_blocked_3d.py` | `results/cl_sim_3d_*_z*.csv` |
| Detection jitter calibration | `python code/visual_jitter_calibration.py` | `results/visual_jitter_*.csv` |

`results/result_manifest.csv` maps each released artifact to its producing
script and the paper element it supports.

## License

- **Code:** GNU Affero General Public License v3.0 (AGPL-3.0). The project
  depends on Ultralytics YOLO, which is distributed under AGPL-3.0.
- **Dataset:** Laboro Tomato is CC BY-NC-SA 4.0 and is not redistributed here.
- **Weights:** `weights/tomato_laboro_best.pt` is a fine-tuned Ultralytics
  YOLO11n model and is released under the same AGPL-3.0 terms.

## Citation

If you use this repository, please cite the paper and the archived release:

- Repository: https://github.com/Jiang1201-wu/tomato-harvesting-pipeline
- Release: https://github.com/Jiang1201-wu/tomato-harvesting-pipeline/releases/tag/v1.0.0
- Commit: `cd6bfbe`

No DOI is assigned; the release tag and commit hash identify the exact snapshot.

```bibtex
@article{tomato_replanning_2026,
  title   = {Event-Triggered Replanning under Visual Uncertainty for a Tomato
             Harvesting Pipeline with YOLO11n and RRT},
  author  = {Anonymous},
  year    = {2026},
  note    = {Code: https://github.com/Jiang1201-wu/tomato-harvesting-pipeline,
             tag v1.0.0, commit cd6bfbe}
}
```
