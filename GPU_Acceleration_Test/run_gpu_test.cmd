@echo off
setlocal

cd /d "%~dp0"

set "OMP_NUM_THREADS=1"

echo Running GPU test in: %CD%
echo OMP_NUM_THREADS=%OMP_NUM_THREADS%

"D:\MDSoftware\LAMMPS\29Aug2024_update3\bin\lmp.exe" ^
  -in in.gpu_lj_test.lmp ^
  -log log.gpu_lj_test.lammps ^
  -screen screen.gpu_lj_test.txt

echo.
echo Finished. Output files are in: %CD%
pause
