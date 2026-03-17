Files in this folder:

- in.gpu_lj_test.lmp
  A simple LAMMPS input that enables the GPU package.

- run_gpu_test.cmd
  Starts the test from this folder so all output stays here.

Notes:

- This official Windows LAMMPS build reports "GPU package API: OpenCL".
- On this machine, the NVIDIA GeForce RTX 5060 can be used through that OpenCL backend.
- If you want to benchmark performance, run this folder as-is first, then increase the model size.
