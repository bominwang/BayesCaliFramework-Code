# -*- coding: utf-8 -*-
"""
RAE2822 SST 校准 — DOE 生成脚本 (在 HPC 上运行)

用法:
  1. 将本脚本上传到 HPC 的 RAE2822_DOE 目录
  2. python generate_doe.py
  3. sbatch run_doe.slurm

自由流条件 (EUROVAL 修正值, Haase et al. 1993):
  原始风洞条件 (AGARD AR-138): Ma=0.730, AoA=3.19, Re=6.5E6
  Cook et al. (1979) 修正:      Ma=0.729, AoA=2.31  <-- 已知不准确
  EUROVAL 等效自由飞行修正:     Ma=0.734, AoA=2.79  <-- 本脚本采用
  注: Cook 修正低估了风洞壁干扰, 导致上表面吸力峰偏弱, DOE 无法覆盖实验 Cp.
      EUROVAL 修正是 16 个合作伙伴的 CFD 结果与实验对比优化得到的, 已被广泛采用.

SST 参数先验范围 (Li et al. 2023, Table 4, RAE2822 列):
┌─────────┬──────────┬─────────┬─────────┬─────────┬───────┐
│ Symbol  │ SU2 Name │ Default │  Lower  │  Upper  │ Range │
├─────────┼──────────┼─────────┼─────────┼─────────┼───────┤
│ σ_k1    │ sigma_k1 │  0.85   │ 0.51    │ 1.19    │ ±40%  │
│ σ_k2    │ sigma_k2 │  1.0    │ 0.6     │ 1.4     │ ±40%  │
│ σ_ω1    │ sigma_w1 │  0.5    │ 0.3     │ 0.7     │ ±40%  │
│ σ_ω2    │ sigma_w2 │  0.856  │ 0.5136  │ 1.1984  │ ±40%  │
│ β₁      │ beta_1   │  0.075  │ 0.045   │ 0.105   │ ±40%  │
│ β₂      │ beta_2   │  0.0828 │ 0.04968 │ 0.11592 │ ±40%  │
│ β*      │ beta_star│  0.09   │ 0.054   │ 0.126   │ ±40%  │
│ a₁      │ a1       │  0.31   │ 0.2325  │ 0.3875  │ ±25%  │
│ κ       │ kappa    │  0.41   │ 0.3075  │ 0.5125  │ ±25%  │
└─────────┴──────────┴─────────┴─────────┴─────────┴───────┘

SU2 SST_COEFFICIENTS 顺序:
  (sigma_k1, sigma_k2, sigma_w1, sigma_w2, beta_1, beta_2, beta_star, a1, kappa)

生成后的 HPC 目录结构:
  RAE2822_DOE/
  ├── generate_doe.py            # 本脚本
  ├── rae2822_sst_base.cfg       # 基准配置模板 (自动生成)
  ├── RAE2822_fine.su2     →     # 符号链接: 网格 (158k)
  ├── restart_fine.dat     →     # 符号链接: Roe+MUSCL 默认参数收敛解 (只读)
  ├── lhs_samples_600.csv        # LHS 采样结果
  ├── lhs_samples_600.npy
  ├── run_doe.slurm              # Slurm 提交脚本
  ├── run_batch.py               # 批量运行脚本
  ├── logs/                      # Slurm 日志
  └── cases/
      ├── case_0000.cfg ... case_0599.cfg

每个 case 的输出文件 (不覆盖热启动文件):
  - surface_XXXX.csv     壁面数据
  - history_XXXX.csv     收敛历史
  - restart_XXXX.dat     场解 (可用于后续分析或重启)
"""

import os
import argparse
import numpy as np
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
#  参数定义 (与 SU2 SST_COEFFICIENTS 顺序严格一致)
#  来源: Li et al. (2023), Table 4, RAE2822 列
#  前 7 个参数 ±40%, a1/kappa ±25%
# ═══════════════════════════════════════════════════════════════
PARAMS = [
    # (name,       default,  lower,    upper)
    ("sigma_k1",   0.85,     0.51,     1.19),
    ("sigma_k2",   1.0,      0.6,      1.4),
    ("sigma_w1",   0.5,      0.3,      0.7),
    ("sigma_w2",   0.856,    0.5136,   1.1984),
    ("beta_1",     0.075,    0.045,    0.105),
    ("beta_2",     0.0828,   0.04968,  0.11592),
    ("beta_star",  0.09,     0.054,    0.126),
    ("a1",         0.31,     0.2325,   0.3875),
    ("kappa",      0.41,     0.3075,   0.5125),
]

N_DIM    = len(PARAMS)
NAMES    = [p[0] for p in PARAMS]
DEFAULTS = np.array([p[1] for p in PARAMS])
LOWERS   = np.array([p[2] for p in PARAMS])
UPPERS   = np.array([p[3] for p in PARAMS])

# ═══════════════════════════════════════════════════════════════
#  HPC 路径 (相对于 RAE2822_DOE 工作目录)
# ═══════════════════════════════════════════════════════════════
MESH_SRC    = "../RAE2822_GCI_C9/RAE2822_extrafine.su2"
RESTART_SRC = "../RAE2822_GCI_C9/extrafine_roe/restart_flow.dat"


def generate_lhs(n_samples, seed=42):
    """LHS 采样, 返回 (n_samples, N_DIM) 物理空间数组
    兼容 Python 3.6 / scipy < 1.7 (不依赖 scipy.stats.qmc)
    """
    rng = np.random.RandomState(seed)
    unit = np.zeros((n_samples, N_DIM))
    for j in range(N_DIM):
        perm = rng.permutation(n_samples)
        unit[:, j] = (perm + rng.uniform(size=n_samples)) / n_samples
    return LOWERS + unit * (UPPERS - LOWERS)


def create_symlinks(work_dir):
    """创建网格和基准解的符号链接 (仅 Linux/HPC)"""
    links = [
        ("RAE2822_fine.su2",   MESH_SRC),
        ("restart_fine.dat",   RESTART_SRC),
    ]
    for name, target in links:
        link_path = os.path.join(work_dir, name)
        if os.path.exists(link_path):
            print(f"  Exists:  {name}")
            continue
        try:
            os.symlink(target, link_path)
            print(f"  Symlink: {name} -> {target}")
        except OSError:
            print(f"  SKIP:    {name} (symlink not supported, create manually on HPC)")


def write_case_cfg(base_cfg_text, sample, case_id, out_dir):
    """为单个样本生成 cfg
    - SOLUTION_FILENAME 指向共享基准解 (只读, 不会被覆盖)
    - RESTART/SURFACE/CONV 都用唯一名称
    """
    tag = f"{case_id:04d}"
    coeff_str = ", ".join(f"{v:.8f}" for v in sample)

    appendix = (
        f"\n"
        f"% ── DOE Case {tag} ──\n"
        f"SST_COEFFICIENTS= ( {coeff_str} )\n"
        f"SOLUTION_FILENAME= restart_fine\n"
        f"RESTART_FILENAME= restart_{tag}\n"
        f"VOLUME_FILENAME= flow_{tag}\n"
        f"SURFACE_FILENAME= surface_{tag}\n"
        f"CONV_FILENAME= history_{tag}\n"
    )
    cfg_path = os.path.join(out_dir, f"case_{tag}.cfg")
    with open(cfg_path, 'w', encoding='utf-8') as f:
        f.write(base_cfg_text)
        f.write(appendix)


def write_slurm_script(work_dir, n_jobs=10, cores_per_job=128,
                       partition="amd_512", wall_time="12:00:00"):
    """生成 Slurm array job 脚本"""
    script = f"""\
#!/bin/bash
#SBATCH --job-name=rae_doe
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={cores_per_job}
#SBATCH --time={wall_time}
#SBATCH --array=0-{n_jobs - 1}
#SBATCH --output=logs/job_%a.out
#SBATCH --error=logs/job_%a.err

export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$HOME/su2-turbcalib/bin:$PATH

cd $SLURM_SUBMIT_DIR

echo "=============================="
echo "Job Array ID: ${{SLURM_ARRAY_TASK_ID}}"
echo "Node:         $(hostname)"
echo "Cores:        ${{SLURM_NTASKS}}"
echo "Time:         $(date)"
echo "=============================="

python3 run_batch.py
"""
    slurm_path = os.path.join(work_dir, "run_doe.slurm")
    with open(slurm_path, 'w', newline='\n', encoding='utf-8') as f:
        f.write(script)
    return slurm_path


def write_batch_script(work_dir, n_samples, n_jobs=10, cores=64, concurrent=2):
    """生成 run_batch.py, 每个 Slurm job 同时跑 concurrent 个 case (各用 cores 个核)"""
    script = f"""\
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
\"\"\"
RAE2822 SST DOE — 批量运行脚本 (由 generate_doe.py 生成)
每个 Slurm array job 调用此脚本, 同时运行 {concurrent} 个 case (各 {cores} 核).
\"\"\"
import os
import subprocess
import time

N_TOTAL    = {n_samples}
N_JOBS     = {n_jobs}
CORES      = {cores}
CONCURRENT = {concurrent}


def run_case(case_id):
    \"\"\"运行单个 case, 返回 (case_id, success, elapsed)\"\"\"
    tag = f"{{case_id:04d}}"
    cfg = f"cases/case_{{tag}}.cfg"

    if not os.path.exists(cfg):
        print(f"[SKIP] {{cfg}} not found", flush=True)
        return (case_id, False, 0)

    surface_file = f"surface_{{tag}}.csv"
    if os.path.exists(surface_file):
        print(f"[DONE] Case {{tag}} already completed, skipping", flush=True)
        return (case_id, True, 0)

    print(f"Case {{tag}}  Start: {{time.strftime('%Y-%m-%d %H:%M:%S')}}", flush=True)

    t0 = time.time()
    result = subprocess.run(
        ["mpirun", "-np", str(CORES), "SU2_CFD", cfg]
    )
    elapsed = time.time() - t0

    ok = (result.returncode == 0)
    status = "OK" if ok else f"FAIL(rc={{result.returncode}})"
    print(f"Case {{tag}}  End: {{time.strftime('%Y-%m-%d %H:%M:%S')}}  "
          f"Elapsed: {{elapsed/60:.1f}} min  Status: {{status}}", flush=True)
    return (case_id, ok, elapsed)


def main():
    job_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    n_per_job = N_TOTAL // N_JOBS
    start = job_id * n_per_job
    end = start + n_per_job
    if job_id == N_JOBS - 1:
        end = N_TOTAL

    my_cases = list(range(start, end))
    print(f"Job {{job_id}}: cases {{start:04d}}-{{end-1:04d}} ({{len(my_cases)}} cases, "
          f"{{CONCURRENT}} concurrent x {{CORES}} cores)")
    print(flush=True)

    n_ok = 0
    n_fail = 0

    # 每次同时启动 CONCURRENT 个 case
    for batch_start in range(0, len(my_cases), CONCURRENT):
        batch = my_cases[batch_start:batch_start + CONCURRENT]
        procs = {{}}

        # 启动并行 mpirun
        for cid in batch:
            tag = f"{{cid:04d}}"
            cfg = f"cases/case_{{tag}}.cfg"
            surface_file = f"surface_{{tag}}.csv"

            if not os.path.exists(cfg):
                print(f"[SKIP] {{cfg}} not found", flush=True)
                n_fail += 1
                continue
            if os.path.exists(surface_file):
                print(f"[DONE] Case {{tag}} already completed", flush=True)
                n_ok += 1
                continue

            print(f"Case {{tag}}  Start: {{time.strftime('%Y-%m-%d %H:%M:%S')}}", flush=True)
            proc = subprocess.Popen(
                ["mpirun", "-np", str(CORES), "SU2_CFD", cfg],
                stdout=open(f"logs/case_{{tag}}.log", "w"),
                stderr=subprocess.STDOUT
            )
            procs[cid] = (proc, time.time())

        # 等待全部完成
        for cid, (proc, t0) in procs.items():
            tag = f"{{cid:04d}}"
            proc.wait()
            elapsed = time.time() - t0
            ok = (proc.returncode == 0)
            if ok:
                n_ok += 1
            else:
                n_fail += 1
            status = "OK" if ok else f"FAIL(rc={{proc.returncode}})"
            print(f"Case {{tag}}  End: {{time.strftime('%Y-%m-%d %H:%M:%S')}}  "
                  f"Elapsed: {{elapsed/60:.1f}} min  Status: {{status}}", flush=True)

    print(f"{{'='*60}}")
    print(f"Job {{job_id}} finished: {{n_ok}} OK, {{n_fail}} FAIL, "
          f"{{n_ok + n_fail}}/{{end - start}} total")


if __name__ == "__main__":
    main()
"""
    batch_path = os.path.join(work_dir, "run_batch.py")
    with open(batch_path, 'w', newline='\n', encoding='utf-8') as f:
        f.write(script)
    return batch_path


def write_base_cfg(work_dir):
    """生成 RAE2822 基准配置
    - Roe+MUSCL (激波捕捉)
    - CFL 自适应 (DOE 极端参数鲁棒性)
    - Cauchy 收敛准则 (提前停止)
    - warm restart from fine solution
    """
    cfg_text = """\
% ============================================================
%   RAE2822 Case 9 — SST DOE base config
%   EUROVAL corrected: Ma=0.734, AoA=2.79, T=288.15K, Re=6.5E6
%   Warm restart from fine Roe+MUSCL default-coefficient solution
%   AGARD AR-138, Cook et al. (1979); EUROVAL, Haase et al. (1993)
% ============================================================

% --- Solver ---
SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
RESTART_SOL= YES

% --- Freestream (EUROVAL corrected) ---
MACH_NUMBER= 0.734
AOA= 2.79
FREESTREAM_TEMPERATURE= 288.15
REYNOLDS_NUMBER= 6.5E6
REYNOLDS_LENGTH= 1.0

% --- Reference ---
REF_ORIGIN_MOMENT_X= 0.25
REF_ORIGIN_MOMENT_Y= 0.00
REF_ORIGIN_MOMENT_Z= 0.00
REF_LENGTH= 1.0
REF_AREA= 1.0

% --- Boundary ---
MARKER_HEATFLUX= ( AIRFOIL, 0.0 )
MARKER_FAR= ( FARFIELD )
MARKER_PLOTTING= ( AIRFOIL )
MARKER_MONITORING= ( AIRFOIL )

% --- Numerics (Roe + MUSCL) ---
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.05
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT
CFL_REDUCTION_TURB= 1.0

% --- CFL 自适应 (DOE 极端参数鲁棒性) ---
CFL_NUMBER= 5.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.5, 1.0, 50.0 )
ITER= 5000

% --- Linear solver ---
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-10
LINEAR_SOLVER_ITER= 10

% --- Convergence (Cauchy + residual) ---
CONV_FIELD= DRAG
CONV_RESIDUAL_MINVAL= -12
CONV_STARTITER= 10
CONV_CAUCHY_ELEMS= 100
CONV_CAUCHY_EPS= 1E-6

% --- Mesh ---
MESH_FILENAME= RAE2822_fine.su2
MESH_FORMAT= SU2

% --- Output ---
TABULAR_FORMAT= CSV
OUTPUT_WRT_FREQ= 500
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_TKE, RMS_DISSIPATION, LIFT, DRAG, CFL_NUMBER)
HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, CFL_NUMBER)
OUTPUT_FILES= (RESTART, SURFACE_CSV)
"""
    cfg_path = os.path.join(work_dir, "rae2822_sst_base.cfg")
    with open(cfg_path, 'w', newline='\n', encoding='utf-8') as f:
        f.write(cfg_text)
    print(f"  -> {cfg_path}")
    return cfg_path


def main():
    parser = argparse.ArgumentParser(
        description="RAE2822 SST DOE generator (run on HPC)")
    parser.add_argument("-n", "--n-samples", type=int, default=600,
                        help="LHS sample count (default: 600)")
    parser.add_argument("-s", "--seed", type=int, default=42,
                        help="random seed (default: 42)")
    parser.add_argument("--cores", type=int, default=128,
                        help="cores per node (default: 128, split into 2x64 concurrent)")
    parser.add_argument("--concurrent", type=int, default=2,
                        help="concurrent cases per node (default: 2)")
    parser.add_argument("--n-jobs", type=int, default=10,
                        help="number of Slurm array jobs (default: 10)")
    parser.add_argument("--partition", type=str, default="amd_512",
                        help="Slurm partition (default: amd_512)")
    parser.add_argument("--wall-time", type=str, default="12:00:00",
                        help="wall time per job (default: 12:00:00)")
    args = parser.parse_args()

    work_dir = os.path.dirname(os.path.abspath(__file__))
    cases_dir = os.path.join(work_dir, "cases")
    logs_dir = os.path.join(work_dir, "logs")
    os.makedirs(cases_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print(f"Working dir: {work_dir}")

    # ── 0. 基准配置 ──
    print("\n[0/6] Base config")
    write_base_cfg(work_dir)

    # ── 1. 符号链接 ──
    print("\n[1/6] Symlinks")
    create_symlinks(work_dir)

    # ── 2. 读取基准 cfg ──
    print(f"\n[2/6] Base config: rae2822_sst_base.cfg")
    cfg_path = os.path.join(work_dir, "rae2822_sst_base.cfg")
    with open(cfg_path, 'r', encoding='utf-8') as f:
        base_cfg_text = f.read()

    # ── 3. LHS 采样 ──
    print(f"\n[3/6] LHS sampling: {args.n_samples} x {N_DIM}")
    samples = generate_lhs(args.n_samples, seed=args.seed)

    csv_path = os.path.join(work_dir, f"lhs_samples_{args.n_samples}.csv")
    npy_path = os.path.join(work_dir, f"lhs_samples_{args.n_samples}.npy")
    np.savetxt(csv_path, samples, delimiter=",",
               header=",".join(NAMES), comments="", fmt="%.8f")
    np.save(npy_path, samples)
    print(f"  -> {csv_path}")
    print(f"  -> {npy_path}")

    # ── 4. 生成 cfg ──
    print(f"\n[4/6] Generating {args.n_samples} cfg files")
    for i in range(args.n_samples):
        write_case_cfg(base_cfg_text, samples[i], i, cases_dir)
    print(f"  -> {cases_dir}/case_0000.cfg ~ case_{args.n_samples-1:04d}.cfg")

    # ── 5. Slurm 脚本 ──
    print(f"\n[5/6] Slurm script")
    slurm_path = write_slurm_script(
        work_dir, n_jobs=args.n_jobs,
        cores_per_job=args.cores,
        partition=args.partition,
        wall_time=args.wall_time)
    print(f"  -> {slurm_path}")

    # ── 6. 批量运行脚本 ──
    cores_per_case = args.cores // args.concurrent
    print(f"\n[6/6] Batch runner script ({args.concurrent} concurrent x {cores_per_case} cores)")
    batch_path = write_batch_script(
        work_dir, args.n_samples,
        n_jobs=args.n_jobs,
        cores=cores_per_case,
        concurrent=args.concurrent)
    print(f"  -> {batch_path}")

    # ── 汇总 ──
    cases_per_job = args.n_samples // args.n_jobs
    print(f"""
{'=' * 60}
  DOE generation complete!
  Samples:        {args.n_samples} x {N_DIM} params
  Cases:          {cases_dir}/
  Jobs:           {args.n_jobs} (each runs {cases_per_job} cases, {args.concurrent} concurrent)
  Cores per node: {args.cores} ({args.concurrent} x {cores_per_case})
  Wall time:      {args.wall_time} per job
  Submit:         sbatch run_doe.slurm

  Time estimate:  ~{cases_per_job * 5 // args.concurrent} min/job (~5 min/case, {args.concurrent} concurrent)
  Disk estimate:
    surface CSV: ~0.2 MB x {args.n_samples} = ~{0.2*args.n_samples:.0f} MB
    restart dat: ~10 MB x {args.n_samples} = ~{10*args.n_samples/1000:.1f} GB
    total:       ~{(0.2+10)*args.n_samples/1000:.1f} GB
{'=' * 60}
""")


if __name__ == "__main__":
    main()
