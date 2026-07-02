#!/bin/bash
#SBATCH -J RAE2822_C9
#SBATCH -p amd_256
#SBATCH -N 1
#SBATCH -n 16
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -t 02:00:00

# Environment
export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$PATH

SU2_BIN=/public3/home/scfa0750/SU2-TurbCalib/bin
CFG=rae2822_case9_sst.cfg
WORK_DIR=$(pwd)

echo "=== RAE2822 Case 9 GCI Study ==="
echo "Start: $(date)"

# Coarse mesh (15k cells, 4 cores)
echo ""
echo "--- Coarse mesh ---"
cd ${WORK_DIR}/coarse
cp ${WORK_DIR}/${CFG} .
sed -i "s/MESH_FILENAME=.*/MESH_FILENAME= RAE2822_coarse.su2/" ${CFG}
mpirun -np 4 ${SU2_BIN}/SU2_CFD ${CFG}
echo "Coarse done: $(date)"

# Medium mesh (41k cells, 8 cores)
echo ""
echo "--- Medium mesh ---"
cd ${WORK_DIR}/medium
cp ${WORK_DIR}/${CFG} .
sed -i "s/MESH_FILENAME=.*/MESH_FILENAME= RAE2822_medium.su2/" ${CFG}
mpirun -np 8 ${SU2_BIN}/SU2_CFD ${CFG}
echo "Medium done: $(date)"

# Fine mesh (81k cells, 16 cores)
echo ""
echo "--- Fine mesh ---"
cd ${WORK_DIR}/fine
cp ${WORK_DIR}/${CFG} .
sed -i "s/MESH_FILENAME=.*/MESH_FILENAME= RAE2822_fine.su2/" ${CFG}
mpirun -np 16 ${SU2_BIN}/SU2_CFD ${CFG}
echo "Fine done: $(date)"

echo ""
echo "=== All done ==="
