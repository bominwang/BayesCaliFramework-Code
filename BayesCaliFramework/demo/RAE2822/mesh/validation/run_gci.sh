#!/bin/bash
#SBATCH --job-name=rae2822_gci
#SBATCH --partition=amd_512
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --time=02:00:00
#SBATCH --output=rae2822_gci_%j.log

# Environment setup (no module system on compute nodes)
export LD_LIBRARY_PATH=/public3/soft/gcc/12.2/lib64:/public3/soft/openmpi/4.1.5-gcc12.2/lib:$LD_LIBRARY_PATH
export PATH=/public3/soft/openmpi/4.1.5-gcc12.2/bin:$PATH
export SU2_RUN=$HOME/su2-turbcalib/bin
export PATH=$SU2_RUN:$PATH

WORKDIR=$HOME/HPC_BM/RAE2822_GCI

cd $WORKDIR

# Run three mesh levels sequentially
for LEVEL in coarse medium fine; do
    echo "============================================"
    echo "  Running RAE2822 Case 10 SST - ${LEVEL}"
    echo "  $(date)"
    echo "============================================"

    RUNDIR=$WORKDIR/${LEVEL}
    mkdir -p $RUNDIR
    cp rae2822_case10_sst.cfg $RUNDIR/
    cp RAE2822_${LEVEL}.su2 $RUNDIR/

    cd $RUNDIR

    # Set mesh filename in config
    sed -i "s/^MESH_FILENAME=.*/MESH_FILENAME= RAE2822_${LEVEL}.su2/" rae2822_case10_sst.cfg

    # Coarse: 4 cores; medium: 8 cores; fine: 16 cores
    case $LEVEL in
        coarse) NP=4 ;;
        medium) NP=8 ;;
        fine)   NP=16 ;;
    esac

    mpirun -n $NP SU2_CFD rae2822_case10_sst.cfg > su2_${LEVEL}.log 2>&1

    echo "  ${LEVEL} done, exit code: $?"
    echo "  $(date)"

    cd $WORKDIR
done

echo ""
echo "All three mesh levels completed."
echo "$(date)"
