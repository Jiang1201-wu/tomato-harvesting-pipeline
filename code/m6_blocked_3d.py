# -*- coding: utf-8 -*-
"""
M6 伪 3D 障碍加压实验。

两组压力场景：
    1) z_max in (150, 450) mm：按审稿意见原始范围；
    2) z_max in (400, 500) mm：所有圆柱都覆盖 400 mm 起点高度，
       真正迫使 RRT 横向绕行，不能从冠层上方飞越。

每组均为 8 目标 × 3 噪声档 × 2 策略 × 15 次 = 720 次试验。

输出：
    results/cl_sim_3d_summary_z150_450.csv
    results/cl_sim_3d_summary_z400_500.csv
    results/cl_sim_3d_trials_z150_450.csv
    results/cl_sim_3d_trials_z400_500.csv

运行：
    python code/m6_blocked_3d.py
"""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import rrt_3d_pseudo as R  # noqa: E402


def main():
    print("=" * 72)
    print("M6-A: z_max in (150, 450) mm")
    print("=" * 72)
    R.run_closed_loop_experiment(R.CL_TRIALS_FULL,
                                 z_range=(150.0, 450.0),
                                 suffix="_z150_450")

    print("\n" + "=" * 72)
    print("M6-B: z_max in (400, 500) mm (all cylinders block z = 400 mm)")
    print("=" * 72)
    R.run_closed_loop_experiment(R.CL_TRIALS_FULL,
                                 z_range=(400.0, 500.0),
                                 suffix="_z400_500")


if __name__ == "__main__":
    main()
