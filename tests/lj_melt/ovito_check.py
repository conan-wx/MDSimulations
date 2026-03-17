from ovito.io import import_file

pipeline = import_file("dump.lj")
data = pipeline.compute()

num_particles = data.particles.count
cell_matrix = data.cell[:, :3]

lines = [
    f"frames={pipeline.num_frames}",
    f"particles={num_particles}",
    "cell=",
]

for row in cell_matrix:
    lines.append(" ".join(f"{value:.6f}" for value in row))

text = "\n".join(lines) + "\n"
print(text)

with open("ovito_summary.txt", "w", encoding="utf-8") as handle:
    handle.write(text)
