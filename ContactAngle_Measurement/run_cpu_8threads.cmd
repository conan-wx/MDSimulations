@echo off
setlocal

cd /d "%~dp0"

set "OMP_NUM_THREADS=8"

echo Running LAMMPS in: %CD%
echo OMP_NUM_THREADS=%OMP_NUM_THREADS%

"D:\MDSoftware\LAMMPS\29Aug2024_update3\bin\lmp.exe" ^
  -sf omp ^
  -pk omp 8 ^
  -in two_lammps_run.in ^
  -log log.contact_angle_8cpu.lammps ^
  -screen screen.contact_angle_8cpu.txt

echo.
echo Finished. Output files are in: %CD%
pause
