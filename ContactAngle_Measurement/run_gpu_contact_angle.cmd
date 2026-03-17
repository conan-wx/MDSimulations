@echo off
setlocal

cd /d "%~dp0"

set "OMP_NUM_THREADS=1"

echo Running GPU contact-angle model in: %CD%
echo OMP_NUM_THREADS=%OMP_NUM_THREADS%

"D:\MDSoftware\LAMMPS\29Aug2024_update3\bin\lmp.exe" ^
  -in two_lammps_run_gpu.in ^
  -log log.contact_angle_gpu.lammps ^
  -screen screen.contact_angle_gpu.txt

echo.
echo Finished. Output files are in: %CD%
pause
