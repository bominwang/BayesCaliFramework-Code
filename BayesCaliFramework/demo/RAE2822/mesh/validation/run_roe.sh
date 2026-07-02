#!/bin/bash
#SBATCH --job-name=RAE_ROE
#SBATCH --partition=amd_512
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --time=04:00:00
#SBATCH --output=rae_roe_%j.out
#SBATCH --error=rae_roe_%j.err

export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$HOME/su2-turbcalib/bin:$PATH

BASE=$HOME/HPC_BM/RAE2822_GCI_C9

# --- Medium (warm restart from JST) ---
echo "=== Medium Roe+MUSCL START $(date) ==="
mkdir -p $BASE/medium_roe && cd $BASE/medium_roe
cp $BASE/rae2822_case9_roe.cfg case.cfg
sed -i 's|MESH_FILENAME=.*|MESH_FILENAME= ../medium/RAE2822_medium.su2|' case.cfg
cp $BASE/medium/restart_flow.dat ./restart_flow.dat
mpirun -np 64 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv $BASE/surface_medium_roe.csv
echo "=== Medium Roe+MUSCL DONE $(date) ==="

# --- Fine (warm restart from JST) ---
echo "=== Fine Roe+MUSCL START $(date) ==="
mkdir -p $BASE/fine_roe && cd $BASE/fine_roe
cp $BASE/rae2822_case9_roe.cfg case.cfg
sed -i 's|MESH_FILENAME=.*|MESH_FILENAME= ../fine/RAE2822_fine.su2|' case.cfg
cp $BASE/fine/restart_flow.dat ./restart_flow.dat
mpirun -np 128 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv $BASE/surface_fine_roe.csv
echo "=== Fine Roe+MUSCL DONE $(date) ==="

# --- Extrafine (warm restart from JST) ---
echo "=== Extrafine Roe+MUSCL START $(date) ==="
mkdir -p $BASE/extrafine_roe && cd $BASE/extrafine_roe
cp $BASE/rae2822_case9_roe.cfg case.cfg
sed -i 's|MESH_FILENAME=.*|MESH_FILENAME= ../RAE2822_extrafine.su2|' case.cfg
cp $BASE/restart_flow.dat ./restart_flow.dat
mpirun -np 128 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv $BASE/surface_extrafine_roe.csv
echo "=== Extrafine Roe+MUSCL DONE $(date) ==="

echo "=== ALL DONE $(date) ==="
