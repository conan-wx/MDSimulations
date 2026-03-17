#!/bin/bash
#PBS -N two_lammps_run
#PBS -o o.out
#PBS -e e.err 
#PBS -l nodes=1:ppn=60
#PBS -l walltime=3600:00:00
source /opt/intel/oneapi/setvars.sh  --force
NP=$(cat ${PBS_NODEFILE} | wc -l)
#export OMP_NUM_THREADS=${NP}

cd $PBS_O_WORKDIR

mpirun -np $NP /home/cjlu/lammps-29Aug2024/src/lmp_cjlu < two_lammps_run.in
