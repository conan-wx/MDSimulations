@echo off
setlocal

cd /d "%~dp0"

set "OMP_NUM_THREADS=6"

echo Running optimized GPU contact-angle smoke test in: %CD%
echo OMP_NUM_THREADS=%OMP_NUM_THREADS%

"D:\MDSoftware\LAMMPS\29Aug2024_update3\bin\lmp.exe" ^
  -nonbuf ^
  -in two_lammps_run_gpu_smoketest.in ^
  -log log.contact_angle_gpu_omp6_opt_smoketest.lammps ^
  -screen screen.contact_angle_gpu_omp6_opt_smoketest.txt

echo.
echo Finished. Output files are in: %CD%
pause
