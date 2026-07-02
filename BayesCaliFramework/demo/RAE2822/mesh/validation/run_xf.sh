#!/bin/bash
#SBATCH --job-name=RAE_XF
#SBATCH --partition=amd_512
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --time=06:00:00
#SBATCH --output=rae_xf_%j.out
#SBATCH --error=rae_xf_%j.err

export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$HOME/su2-turbcalib/bin:$PATH

cd $HOME/HPC_BM/RAE2822_GCI_C9

echo "=== Extrafine mesh START $(date) ==="
mpirun -np 64 SU2_CFD rae2822_case9_xf.cfg > log_xf.txt 2>&1
echo "=== Extrafine mesh DONE $(date) ==="
