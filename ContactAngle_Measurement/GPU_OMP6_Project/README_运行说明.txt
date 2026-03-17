这个文件夹是独立的 GPU + OMP6 项目。

运行正式任务：
- 双击 run_gpu_contact_angle_omp6.cmd

先做短测试：
- 双击 run_gpu_contact_angle_omp6_smoketest.cmd

输入文件：
- two_lammps_run_gpu.in
- two_lammps_run_gpu_smoketest.in

依赖文件：
- H2O.txt
- SiO.tersoff

运行时会在本文件夹生成：
- log.contact_angle_gpu_omp6.lammps
- screen.contact_angle_gpu_omp6.txt
- eq_O_gpu.lammpstrj
- droplet_O_gpu.lammpstrj
- dens_O_xz_gpu.txt
- droplet_meas_O_gpu.lammpstrj
- final_fast_condense_meas_gpu.data

短测试输出：
- log.contact_angle_gpu_omp6_smoketest.lammps
- screen.contact_angle_gpu_omp6_smoketest.txt
- final_fast_condense_meas_gpu_smoketest.data
