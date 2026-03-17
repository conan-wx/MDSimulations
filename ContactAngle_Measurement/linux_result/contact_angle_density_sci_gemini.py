import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.ndimage import gaussian_filter
from skimage import measure
import math
from pathlib import Path

# =========================================================
# SCI-style contact angle measurement from atom coordinates
# =========================================================

# -----------------------------
# A. USER CONFIGURATION
# -----------------------------
CONFIG = {
    "TRJ_FILE": r"D:/MDSimulations/ContactAngle_Measurement/linux_result/droplet_bottom_Ow.lammpstrj",
    "DATA_FILE": r"D:/MDSimulations/ContactAngle_Measurement/linux_result/final_fast_condense_meas.data",

    "SUBSTRATE_TYPES": (1, 2),
    "FIT_SIDE": "right",  # "right" or "left"
    "FIT_METHOD": "circle",  # "circle" or "line"
    "SURFACE_TOP_FRACTION": 0.002,

    "DR": 0.5,
    "DZ": 0.5,
    "R_MARGIN": 4.0,
    "Z_MARGIN": 4.0,

    "GAUSS_SIGMA_R": 2.0,
    "GAUSS_SIGMA_Z": 2.0,

    "BULK_R_MIN": 2.0,
    "BULK_Z_EXCLUDE": 4.0,
    "BULK_QUANTILE": 0.95,
    "CONTOUR_RATIO": 0.5,

    "FIT_Z_LOW": 3.0,
    "FIT_Z_HIGH": 20.0,

    "SHOW_FIG": True,
    "SAVE_FIG": True,
    "OUTPUT_DIR": r"D:/MDSimulations/ContactAngle_Measurement/linux_result/contact_angle_output",
    "FIG_DPI": 600,
    "FIG_BASENAME": "contact_angle_density_sci_final",

    "FONT_FAMILY": "Times New Roman", 
    "BASE_FONT_SIZE": 13,
    "LINE_WIDTH": 2.0,
    "AXES_LINE_WIDTH": 1.2,
}

# -----------------------------
# B. PLOT STYLE
# -----------------------------
def set_sci_plot_style(cfg):
    plt.rcParams.update({
        "font.family": cfg["FONT_FAMILY"],
        "font.size": cfg["BASE_FONT_SIZE"],
        "axes.linewidth": cfg["AXES_LINE_WIDTH"],
        "xtick.direction": "in",  
        "ytick.direction": "in",
        "xtick.top": True,        
        "ytick.right": True,      
        "xtick.major.width": cfg["AXES_LINE_WIDTH"],
        "ytick.major.width": cfg["AXES_LINE_WIDTH"],
        "xtick.minor.width": cfg["AXES_LINE_WIDTH"] * 0.8,
        "ytick.minor.width": cfg["AXES_LINE_WIDTH"] * 0.8,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "legend.frameon": False,  
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "mathtext.fontset": "stix", # 让数学公式字体也匹配新罗马风格
    })

# -----------------------------
# C. DATA READING (恢复了关键的边界读取判断！)
# -----------------------------
def read_substrate_z_from_data(data_file, substrate_types=(1, 2)):
    with open(data_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Atoms"):
            start = i + 2
            break
    if start is None:
        raise RuntimeError("Cannot find 'Atoms' section in DATA file.")

    z_list = []
    for line in lines[start:]:
        s = line.strip()
        if not s: continue
        if s.startswith(("Bonds", "Velocities", "Angles", "Dihedrals", "Impropers")): break

        parts = s.split()
        if len(parts) < 7: continue

        atom_type = int(parts[2])
        if atom_type in substrate_types:
            z_list.append(float(parts[6]))

    return np.array(z_list, dtype=float)

def estimate_surface_plane(z_sub, top_fraction=0.002):
    q = 1.0 - top_fraction
    z_thr = np.quantile(z_sub, q)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr, z_top

def parse_box_from_lines(bounds_header, bound_lines):
    # 彻底恢复原版的抗扭曲读取逻辑！
    header = bounds_header.strip()
    vals = [list(map(float, x.split())) for x in bound_lines]

    if "abc origin" in header:
        a = np.array(vals[0][:3], dtype=float)
        b = np.array(vals[1][:3], dtype=float)
        c = np.array(vals[2][:3], dtype=float)
        return np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    else:
        xlo, xhi = vals[0][0], vals[0][1]
        ylo, yhi = vals[1][0], vals[1][1]
        zlo, zhi = vals[2][0], vals[2][1]
        return xhi - xlo, yhi - ylo, zhi - zlo

def read_lammpstrj_frames(trj_file):
    frames = []
    with open(trj_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    nline = len(lines)
    while i < nline:
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1; continue

        timestep = int(lines[i + 1].strip())
        natoms = int(lines[i + 3].strip())
        Lx, Ly, Lz = parse_box_from_lines(lines[i + 4], lines[i + 5:i + 8])

        atoms_header = lines[i + 8].strip()
        cols = atoms_header.replace("ITEM: ATOMS", "").strip().split()
        col_index = {c: j for j, c in enumerate(cols)}

        atom_lines = lines[i + 9:i + 9 + natoms]
        data = np.array([[float(x) for x in ln.split()] for ln in atom_lines], dtype=float)
        x, y, z = data[:, col_index["x"]], data[:, col_index["y"]], data[:, col_index["z"]]

        frames.append({"timestep": timestep, "Lx": Lx, "Ly": Ly, "Lz": Lz, "x": x, "y": y, "z": z})
        i = i + 9 + natoms
    return frames

# -----------------------------
# D. PERIODICITY + RADIALIZATION
# -----------------------------
def circular_mean(coord, L):
    theta = 2.0 * np.pi * coord / L
    c = np.mean(np.exp(1j * theta))
    ang = np.angle(c)
    if ang < 0: ang += 2.0 * np.pi
    return ang * L / (2.0 * np.pi)

def unwrap_around_center(coord, center, L):
    d = coord - center
    d[d >  L / 2.0] -= L; d[d < -L / 2.0] += L
    return center + d

def radialize_frame(frame):
    x, y, z = frame["x"], frame["y"], frame["z"]
    Lx, Ly = frame["Lx"], frame["Ly"]

    cx0, cy0 = circular_mean(x, Lx), circular_mean(y, Ly)
    xu, yu = unwrap_around_center(x, cx0, Lx), unwrap_around_center(y, cy0, Ly)
    cx, cy = np.mean(xu), np.mean(yu)

    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z

# -----------------------------
# E. DENSITY MAP + CONTOUR
# -----------------------------
def build_density_map(frames, z_surface, dr=0.5, dz=0.5, r_margin=4.0, z_margin=4.0):
    all_r, all_z = [], []
    for fr in frames:
        r, z = radialize_frame(fr)
        all_r.append(r); all_z.append(z)
    all_r = np.concatenate(all_r); all_z = np.concatenate(all_z)

    r_max = np.quantile(all_r, 0.999) + r_margin
    z_max = np.quantile(all_z, 0.999) + z_margin
    r_edges = np.arange(0.0, r_max + dr, dr)
    z_edges = np.arange(z_surface, z_max + dz, dz)

    H_sum = np.zeros((len(r_edges) - 1, len(z_edges) - 1), dtype=float)
    
    for fr in frames:
        r, z = radialize_frame(fr)
        H, _, _ = np.histogram2d(r, z, bins=[r_edges, z_edges])
        H_sum += H

    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_cent = 0.5 * (z_edges[:-1] + z_edges[1:])

    vol = 2.0 * np.pi * r_cent[:, None] * dr * dz
    vol[0, :] = np.pi * (dr ** 2) * dz
    rho = H_sum / (len(frames) * vol)
    return rho, r_edges, z_edges, r_cent, z_cent

def extract_main_contour(rho_s, r_cent, z_cent, level):
    contours = measure.find_contours(rho_s.T, level=level)
    cont = max(contours, key=lambda c: c.shape[0])
    zi, ri = cont[:, 0], cont[:, 1]
    r_cont = np.interp(ri, np.arange(len(r_cent)), r_cent)
    z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)
    return r_cont, z_cont

def build_branch_profile(r_cont, z_cont, side="right"):
    if side.lower() == "right": mask = r_cont > np.quantile(r_cont, 0.60)
    else: mask = r_cont < np.quantile(r_cont, 0.40)

    r1, z1 = r_cont[mask], z_cont[mask]
    z_round = np.round(z1, 2)
    prof = []
    for zv in np.unique(z_round):
        rr = r1[z_round == zv]
        prof.append((rr.max() if side.lower() == "right" else rr.min(), zv))
    prof = np.array(prof, dtype=float)
    prof = prof[np.argsort(prof[:, 1])]
    return prof[:, 0], prof[:, 1]

# -----------------------------
# F. ANGLE / FITTING 
# -----------------------------
def robust_contact_angle(drdz, side="right"):
    if side.lower() == "right": cos_theta = -drdz / np.sqrt(drdz**2 + 1.0)
    else: cos_theta = drdz / np.sqrt(drdz**2 + 1.0)
    return np.degrees(np.arccos(cos_theta))

def fit_circle_2d(x, y):
    A = np.c_[2.0 * x, 2.0 * y, np.ones_like(x)]
    b = x**2 + y**2
    xc, yc, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    R = math.sqrt(c0 + xc**2 + yc**2)
    return xc, yc, R

def fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=12.0, side="right"):
    mask = (z_prof >= z_surface + fit_z_low) & (z_prof <= z_surface + fit_z_high)
    x, y = r_prof[mask], z_prof[mask]

    if len(x) < 3:
        raise RuntimeError("Too few contour points in fit window.")

    xc, yc, R = fit_circle_2d(x, y)
    c = z_surface - yc

    radicand = R**2 - c**2
    if radicand < 0:
        radicand = 0.0

    side = side.lower()
    if side == "right": r_int = xc + math.sqrt(radicand)
    else: r_int = xc - math.sqrt(radicand)

    dx = r_int - xc
    if abs(dx) < 1e-12:
        drdz = 1e12 * np.sign(-c) if c != 0 else 1e12 
    else:
        drdz = -c / dx

    theta = robust_contact_angle(drdz, side=side)

    return {"theta": theta, "xc": xc, "yc": yc, "R": R, "r_int": r_int, "drdz": drdz, "fit_r": x, "fit_z": y}

# -----------------------------
# G. ANALYSIS PIPELINE
# -----------------------------
def analyze_contact_angle(cfg):
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], substrate_types=cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr, z_top = estimate_surface_plane(z_sub, top_fraction=cfg["SURFACE_TOP_FRACTION"])

    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])
    rho, r_edges, z_edges, r_cent, z_cent = build_density_map(
        frames, z_surface, dr=cfg["DR"], dz=cfg["DZ"],
        r_margin=cfg["R_MARGIN"], z_margin=cfg["Z_MARGIN"]
    )

    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    R_grid, Z_grid = np.meshgrid(r_cent, z_cent, indexing="ij")
    bulk_mask = (R_grid >= cfg["BULK_R_MIN"]) & (Z_grid >= z_surface + cfg["BULK_Z_EXCLUDE"])
    rho_bulk = np.quantile(rho_s[bulk_mask][rho_s[bulk_mask] > 0], cfg["BULK_QUANTILE"])
    level = cfg["CONTOUR_RATIO"] * rho_bulk

    r_cont, z_cont = extract_main_contour(rho_s, r_cent, z_cent, level=level)
    r_prof, z_prof = build_branch_profile(r_cont, z_cont, side=cfg["FIT_SIDE"])

    fit = fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=cfg["FIT_Z_LOW"], fit_z_high=cfg["FIT_Z_HIGH"], side=cfg["FIT_SIDE"])

    return {"z_surface": z_surface, "rho_s": rho_s, "r_edges": r_edges, "z_edges": z_edges, 
            "r_cont": r_cont, "z_cont": z_cont, "r_prof": r_prof, "z_prof": z_prof, "fit": fit}

# -----------------------------
# H. FIGURE CREATION 
# -----------------------------
def apply_axis_style(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

def plot_results(result, cfg):
    z_surface = result["z_surface"]
    r_cont, z_cont = result["r_cont"], result["z_cont"]
    r_prof, z_prof = result["r_prof"], result["z_prof"]
    fit = result["fit"]
    rho_s = result["rho_s"]
    r_edges, z_edges = result["r_edges"], result["z_edges"]

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=cfg["FIG_DPI"])

    # ----- Left Panel: Density Map -----
    im = ax[0].imshow(
        rho_s.T, origin="lower", aspect="auto",
        extent=[r_edges[0], r_edges[-1], z_edges[0], z_edges[-1]],
        cmap="viridis", interpolation="bilinear" 
    )
    cbar = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)
    cbar.set_label(r"Number density ($\mathrm{\AA}^{-3}$)")
    cbar.ax.minorticks_on()

    ax[0].plot(r_cont, z_cont, color="red", lw=cfg["LINE_WIDTH"], label=r"Isocontour ($0.5\rho_\mathrm{bulk}$)")
    ax[0].axhline(z_surface, color="white", ls="--", lw=cfg["LINE_WIDTH"]*0.8)
    
    ax[0].set_xlabel(r"$r$ ($\mathrm{\AA}$)")
    ax[0].set_ylabel(r"$z$ ($\mathrm{\AA}$)")
    ax[0].legend(loc="upper right")
    apply_axis_style(ax[0])

    # ----- Right Panel: Fitting Profile -----
    ax[1].plot(r_prof, z_prof, "o", mec="none", mfc="dodgerblue", ms=4, alpha=0.6, label="Extracted contour")
    
    fit_mask = (z_prof >= z_surface + cfg["FIT_Z_LOW"]) & (z_prof <= z_surface + cfg["FIT_Z_HIGH"])
    ax[1].plot(r_prof[fit_mask], z_prof[fit_mask], "o", mec="firebrick", mfc="none", ms=5, mew=1.5, label="Fit window")

    ax[1].axhline(z_surface, color="black", ls="--", lw=1.5, alpha=0.7)

    theta = fit["theta"]
    R, xc, yc = fit["R"], fit["xc"], fit["yc"]
    
    z_start = z_surface - 2.0
    z_end = z_surface + cfg["FIT_Z_HIGH"] + 10.0
    zz = np.linspace(z_start, z_end, 300)
    zz = zz[(zz - yc)**2 <= R**2]
    
    if cfg["FIT_SIDE"].lower() == "right":
        rr = xc + np.sqrt(R**2 - (zz - yc)**2)
    else:
        rr = xc - np.sqrt(R**2 - (zz - yc)**2)
        
    ax[1].plot(rr, zz, color="black", lw=cfg["LINE_WIDTH"], label=fr"Fit arc: $\theta={theta:.1f}^\circ$")
    
    # 画精确切线，基于归一化向量，绝不出错
    drdz = fit["drdz"]
    line_len = 15.0 # 切线显示长度
    norm = np.sqrt(drdz**2 + 1.0)
    dr_step = (line_len / 2.0) * drdz / norm
    dz_step = (line_len / 2.0) * 1.0 / norm
    
    r_line = np.array([fit["r_int"] - dr_step, fit["r_int"] + dr_step])
    z_line = np.array([z_surface - dz_step, z_surface + dz_step])
    
    ax[1].plot(r_line, z_line, color="red", ls="-", lw=1.8, zorder=4)
    ax[1].plot([fit["r_int"]], [z_surface], "D", color="red", ms=6, zorder=5)

    ax[1].set_xlabel(r"$r$ ($\mathrm{\AA}$)")
    
    r_min = np.min(r_prof) - 5
    r_max = np.max(r_prof) + 15 if cfg["FIT_SIDE"].lower() == "right" else np.max(r_prof) + 5
    if cfg["FIT_SIDE"].lower() == "left": r_min = np.min(r_prof) - 15
    z_min_plot = z_surface - 5
    z_max_plot = z_surface + cfg["FIT_Z_HIGH"] + 15
    
    ax[1].set_xlim(r_min, r_max)
    ax[1].set_ylim(z_min_plot, z_max_plot)

    ax[1].legend(loc="upper right")
    apply_axis_style(ax[1])

    plt.tight_layout()
    return fig, ax

# -----------------------------
# J. MAIN
# -----------------------------
def main():
    cfg = CONFIG.copy()
    set_sci_plot_style(cfg)
    outdir = Path(cfg["OUTPUT_DIR"])
    outdir.mkdir(parents=True, exist_ok=True)

    result = analyze_contact_angle(cfg)
    
    print("=" * 78)
    print(f"拟合结果 -> 接触角: {result['fit']['theta']:.2f} deg")
    print("=" * 78)
    
    fig, ax = plot_results(result, cfg)

    if cfg["SAVE_FIG"]:
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.png", dpi=cfg["FIG_DPI"])
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.pdf")
    
    if cfg["SHOW_FIG"]: plt.show()
    else: plt.close(fig)

if __name__ == "__main__":
    main()