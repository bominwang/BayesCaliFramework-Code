#!/bin/bash
#SBATCH --job-name=RAE_GCI
#SBATCH --partition=amd_512
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --time=12:00:00
#SBATCH --output=gci_%j.out
#SBATCH --error=gci_%j.err

export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$HOME/su2-turbcalib/bin:$PATH

WORKDIR=$HOME/HPC_BM/RAE2822_GCI_C9
cd $WORKDIR

# --- Medium (41k nodes, 64 cores) ---
echo "=== Medium mesh START $(date) ==="
mkdir -p medium && cd medium
cp ../rae2822_case9_sst.cfg case.cfg
sed -i 's/MESH_FILENAME=.*/MESH_FILENAME= ..\/RAE2822_medium.su2/' case.cfg
sed -i 's/ITER=.*/ITER= 15000/' case.cfg
mpirun -np 64 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv ../surface_medium.csv
echo "=== Medium mesh DONE $(date) ==="
cd $WORKDIR

# --- Fine (82k nodes, 128 cores) ---
echo "=== Fine mesh START $(date) ==="
mkdir -p fine && cd fine
cp ../rae2822_case9_sst.cfg case.cfg
sed -i 's/MESH_FILENAME=.*/MESH_FILENAME= ..\/RAE2822_fine.su2/' case.cfg
sed -i 's/ITER=.*/ITER= 15000/' case.cfg
mpirun -np 128 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv ../surface_fine.csv
echo "=== Fine mesh DONE $(date) ==="
cd $WORKDIR

# --- Extrafine (158k nodes, 128 cores) ---
echo "=== Extrafine mesh START $(date) ==="
mkdir -p extrafine && cd extrafine
cp ../rae2822_case9_sst.cfg case.cfg
sed -i 's/MESH_FILENAME=.*/MESH_FILENAME= ..\/RAE2822_extrafine.su2/' case.cfg
sed -i 's/ITER=.*/ITER= 20000/' case.cfg
mpirun -np 128 SU2_CFD case.cfg > log.txt 2>&1
cp surface_flow.csv ../surface_extrafine.csv
echo "=== Extrafine mesh DONE $(date) ==="

echo "=== ALL DONE $(date) ==="
