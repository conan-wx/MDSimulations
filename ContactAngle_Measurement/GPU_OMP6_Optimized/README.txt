Optimized GPU attempt for the contact-angle model.

Changes compared with GPU_OMP6_Project:
- package gpu 1 neigh no
- thermo_modify flush yes
- launcher uses -nonbuf

Note:
- GPU neighbor lists (neigh yes) are not allowed here because this model uses a hybrid GPU pair style.

Start with:
- run_gpu_contact_angle_omp6_opt_smoketest.cmd

Then run:
- run_gpu_contact_angle_omp6_opt.cmd
