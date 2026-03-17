
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import measure
import math
from pathlib import Path

# =========================================================
# Apparent/macroscopic contact-angle measurement from atom coordinates
# Method:
#   multi-frame average -> coarse 2D axisymmetric density map rho(r,z)
#   -> substrate-attached isodensity contour
#   -> remove precursor-film region automatically
#   -> fit the MACROSCOPIC cap (not the microscopic contact-line neighborhood)
#   -> extrapolate fitted cap to z_surface to obtain apparent contact angle
#
# This version is intended for strongly wetting / precursor-film cases,
# where near-wall local fitting is too microscopic and too noisy.
# =========================================================

CONFIG = {
    # ---------- input ----------
    "TRJ_FILE":  r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/droplet_meas_O.lammpstrj",
    "DATA_FILE": r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/final_fast_condense_meas065.data",

    # ---------- output ----------
    "OUTPUT_DIR":  r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/contact_angle_output",
    "FIG_BASENAME": "contact_angle_apparent_macro",

    # ---------- substrate ----------
    "SUBSTRATE_TYPES": (1, 2),
    "SURFACE_TOP_FRACTION": 0.002,

    # ---------- frames ----------
    # None means use all frames in the lammpstrj file.
    "USE_LAST_N_FRAMES": None,

    # ---------- density-map coarse graining ----------
    # Use coarser bins than microscopic/local-fit scripts.
    "DR": 1.0,
    "DZ": 1.0,
    "R_MARGIN": 6.0,
    "Z_MARGIN": 6.0,
    "GAUSS_SIGMA_R": 2.5,
    "GAUSS_SIGMA_Z": 2.5,

    # ---------- isodensity contour ----------
    "BULK_R_MIN": 3.0,
    "BULK_Z_EXCLUDE": 10.0,
    "BULK_QUANTILE": 0.90,
    "CONTOUR_RATIO": 0.50,

    # ---------- attached component selection ----------
    # contour must come within z_surface + ATTACH_TOL_Z
    "ATTACH_TOL_Z": 6.0,

    # ---------- branch ----------
    "FIT_SIDE": "right",      # "right" or "left"
    "BRANCH_QUANTILE": 0.55,  # use outer half when building branch profile

    # ---------- precursor-film removal / macroscopic cap fitting ----------
    # First find the branch point of maximum radius (film edge / apparent CL height).
    # Then fit the cap only ABOVE that point.
    "CAP_FIT_OFFSET_LOW": 1.0,    # Å above z_at_max_r
    "CAP_FIT_OFFSET_HIGH": 12.0,  # Å above z_at_max_r
    "CAP_MIN_POINTS": 8,

    # ---------- optional comparison line-fit on cap segment ----------
    "DO_LINE_CROSSCHECK": True,

    # ---------- plotting ----------
    "FIGSIZE": (13, 5),
    "DPI": 600,
    "SAVE_PNG": True,
    "SAVE_PDF": True,
    "SHOW_FIG": True,

    # ---------- style ----------
    "FONT_FAMILY": "Times New Roman",
    "AXES_LABEL_SIZE": 12,
    "TITLE_SIZE": 13,
    "TICK_SIZE": 11,
    "LEGEND_SIZE": 10,
    "LINE_WIDTH": 2.0,
}

# -------------------- style --------------------
plt.rcParams["font.family"] = CONFIG["FONT_FAMILY"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130


# =========================================================
# I/O
# =========================================================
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
        if not s:
            continue
        if s.startswith(("Bonds", "Velocities", "Angles")):
            break
        parts = s.split()
        if len(parts) < 7:
            continue
        try:
            atom_type = int(parts[2])
            z = float(parts[6])
        except Exception:
            continue
        if atom_type in substrate_types:
            z_list.append(z)

    if len(z_list) == 0:
        raise RuntimeError("No substrate atoms found in DATA file.")
    return np.array(z_list, dtype=float)


def estimate_surface_plane(z_sub, top_fraction=0.002):
    z_thr = np.quantile(z_sub, 1.0 - top_fraction)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr


def parse_box_from_lines(bounds_header, bound_lines):
    vals = [list(map(float, x.split())) for x in bound_lines]
    xlo, xhi = vals[0][0], vals[0][1]
    ylo, yhi = vals[1][0], vals[1][1]
    zlo, zhi = vals[2][0], vals[2][1]
    return (xhi - xlo), (yhi - ylo), (zhi - zlo)


def read_lammpstrj_frames(trj_file):
    frames = []
    with open(trj_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    nline = len(lines)

    while i < nline:
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue

        timestep = int(lines[i + 1].strip())
        natoms = int(lines[i + 3].strip())
        bounds_header = lines[i + 4]
        bound_lines = lines[i + 5:i + 8]
        Lx, Ly, Lz = parse_box_from_lines(bounds_header, bound_lines)

        atoms_header = lines[i + 8].strip()
        cols = atoms_header.replace("ITEM: ATOMS", "").strip().split()
        col_index = {c: j for j, c in enumerate(cols)}

        atom_lines = lines[i + 9:i + 9 + natoms]
        data = np.array([[float(x) for x in ln.split()] for ln in atom_lines], dtype=float)

        x = data[:, col_index["x"]]
        y = data[:, col_index["y"]]
        z = data[:, col_index["z"]]

        frames.append({"timestep": timestep, "Lx": Lx, "Ly": Ly, "Lz": Lz, "x": x, "y": y, "z": z})
        i = i + 9 + natoms

    if len(frames) == 0:
        raise RuntimeError("No frames found in lammpstrj file.")
    return frames


# =========================================================
# Geometry + density
# =========================================================
def circular_mean(coord, L):
    theta = 2.0 * np.pi * coord / L
    c = np.mean(np.exp(1j * theta))
    ang = np.angle(c)
    if ang < 0:
        ang += 2.0 * np.pi
    return ang * L / (2.0 * np.pi)


def unwrap_around_center(coord, center, L):
    d = coord - center
    d[d >  L / 2.0] -= L
    d[d < -L / 2.0] += L
    return center + d


def radialize_frame(frame):
    x, y, z = frame["x"], frame["y"], frame["z"]
    Lx, Ly = frame["Lx"], frame["Ly"]

    cx0 = circular_mean(x, Lx)
    cy0 = circular_mean(y, Ly)

    xu = unwrap_around_center(x, cx0, Lx)
    yu = unwrap_around_center(y, cy0, Ly)

    cx = np.mean(xu)
    cy = np.mean(yu)
    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z


def build_density_map(frames, z_surface, dr, dz, r_margin, z_margin):
    all_r = []
    all_z = []
    rz_frames = []

    for fr in frames:
        r, z = radialize_frame(fr)
        rz_frames.append((r, z))
        all_r.append(r)
        all_z.append(z)

    all_r = np.concatenate(all_r)
    all_z = np.concatenate(all_z)

    r_max = np.quantile(all_r, 0.999) + r_margin
    z_min = z_surface
    z_max = np.quantile(all_z, 0.999) + z_margin

    r_edges = np.arange(0.0, r_max + dr, dr)
    z_edges = np.arange(z_min, z_max + dz, dz)

    H_sum = np.zeros((len(r_edges) - 1, len(z_edges) - 1), dtype=float)
    for r, z in rz_frames:
        H, _, _ = np.histogram2d(r, z, bins=[r_edges, z_edges])
        H_sum += H

    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_cent = 0.5 * (z_edges[:-1] + z_edges[1:])

    vol = 2.0 * np.pi * r_cent[:, None] * dr * dz
    vol[0, :] = np.pi * (dr ** 2) * dz

    rho = H_sum / (len(frames) * vol)
    return rho, r_edges, z_edges, r_cent, z_cent


# =========================================================
# Contour selection
# =========================================================
def contour_to_phys(cont, r_cent, z_cent):
    zi = cont[:, 0]
    ri = cont[:, 1]
    r_cont = np.interp(ri, np.arange(len(r_cent)), r_cent)
    z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)
    return r_cont, z_cont


def choose_attached_contour(contours, r_cent, z_cent, z_surface, attach_tol_z=6.0):
    candidates = []
    for cont in contours:
        r_cont, z_cont = contour_to_phys(cont, r_cent, z_cent)
        if np.min(z_cont) <= z_surface + attach_tol_z:
            score = np.max(r_cont)   # prefer the broader attached component
            candidates.append((score, r_cont, z_cont))

    if len(candidates) == 0:
        raise RuntimeError("No substrate-attached contour found. Increase ATTACH_TOL_Z or check contour level.")

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][2]


def build_outer_branch_profile(r_cont, z_cont, side="right", branch_quantile=0.55):
    if side.lower() == "right":
        mask = r_cont > np.quantile(r_cont, branch_quantile)
    else:
        mask = r_cont < np.quantile(r_cont, 1.0 - branch_quantile)

    rr = r_cont[mask]
    zz = z_cont[mask]

    z_round = np.round(zz, 2)
    prof = []

    for zv in np.unique(z_round):
        xs = rr[z_round == zv]
        x_pick = xs.max() if side.lower() == "right" else xs.min()
        prof.append((x_pick, zv))

    prof = np.array(prof, dtype=float)
    prof = prof[np.argsort(prof[:, 1])]
    return prof[:, 0], prof[:, 1]


# =========================================================
# Macroscopic fitting
# =========================================================
def fit_circle_2d(x, y):
    A = np.c_[2.0 * x, 2.0 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    xc, yc, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    R = math.sqrt(c0 + xc ** 2 + yc ** 2)
    return xc, yc, R


def line_theta_from_dzdr(m, side="right"):
    # m = dz/dr
    if side.lower() == "right":
        # right branch:
        # m < 0  -> theta < 90
        # m > 0  -> theta > 90
        if m < 0:
            theta = np.degrees(np.arctan(abs(m)))
        else:
            theta = 180.0 - np.degrees(np.arctan(abs(m)))
    else:
        if m > 0:
            theta = np.degrees(np.arctan(abs(m)))
        else:
            theta = 180.0 - np.degrees(np.arctan(abs(m)))
    return theta


def fit_macroscopic_cap(r_prof, z_prof, z_surface, side, offset_low, offset_high, min_points=8, do_line_crosscheck=True):
    # 1) apparent film edge / branch turning point = max radius for right branch
    if side.lower() == "right":
        i_turn = np.argmax(r_prof)
    else:
        i_turn = np.argmin(r_prof)

    r_turn = r_prof[i_turn]
    z_turn = z_prof[i_turn]

    # 2) fit only ABOVE the turning point => macroscopic cap segment
    z_low = z_turn + offset_low
    z_high = z_turn + offset_high
    fit_mask = (z_prof >= z_low) & (z_prof <= z_high)

    x = r_prof[fit_mask]
    y = z_prof[fit_mask]

    if len(x) < min_points:
        raise RuntimeError(
            f"Too few cap points for macroscopic fit: {len(x)} points. "
            f"Try smaller CAP_FIT_OFFSET_LOW or larger CAP_FIT_OFFSET_HIGH."
        )

    # 3) circle fit to cap
    xc, yc, R = fit_circle_2d(x, y)
    c = z_surface - yc
    if abs(c) >= R:
        raise RuntimeError("Macroscopic fitted circle does not intersect z_surface. Adjust cap-fit window.")

    if side.lower() == "right":
        r_int = xc + math.sqrt(R ** 2 - c ** 2)
    else:
        r_int = xc - math.sqrt(R ** 2 - c ** 2)

    m_circle = -(r_int - xc) / (z_surface - yc)  # dz/dr
    theta_circle = line_theta_from_dzdr(m_circle, side=side)

    result = {
        "i_turn": i_turn,
        "r_turn": r_turn,
        "z_turn": z_turn,
        "fit_mask": fit_mask,
        "x_fit": x,
        "y_fit": y,
        "xc": xc,
        "yc": yc,
        "R": R,
        "r_int": r_int,
        "m_circle": m_circle,
        "theta_circle": theta_circle,
    }

    if do_line_crosscheck:
        # also fit a line to the same macroscopic cap segment for comparison
        # fit z = m*r + b
        m_line, b_line = np.polyfit(x, y, 1)
        theta_line = line_theta_from_dzdr(m_line, side=side)
        result["m_line"] = m_line
        result["b_line"] = b_line
        result["theta_line"] = theta_line

    return result


# =========================================================
# Main analysis
# =========================================================
def analyze_contact_angle(cfg):
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr = estimate_surface_plane(z_sub, cfg["SURFACE_TOP_FRACTION"])

    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])
    if cfg["USE_LAST_N_FRAMES"] is not None:
        frames = frames[-int(cfg["USE_LAST_N_FRAMES"]):]

    rho, r_edges, z_edges, r_cent, z_cent = build_density_map(
        frames=frames,
        z_surface=z_surface,
        dr=cfg["DR"],
        dz=cfg["DZ"],
        r_margin=cfg["R_MARGIN"],
        z_margin=cfg["Z_MARGIN"],
    )

    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    R_grid, Z_grid = np.meshgrid(r_cent, z_cent, indexing="ij")
    bulk_mask = (R_grid >= cfg["BULK_R_MIN"]) & (Z_grid >= z_surface + cfg["BULK_Z_EXCLUDE"])
    rho_candidates = rho_s[bulk_mask]
    rho_candidates = rho_candidates[rho_candidates > 0]
    if len(rho_candidates) == 0:
        raise RuntimeError("No valid bulk-density candidates. Check density-map parameters.")

    rho_bulk = np.quantile(rho_candidates, cfg["BULK_QUANTILE"])
    level = cfg["CONTOUR_RATIO"] * rho_bulk

    contours = measure.find_contours(rho_s.T, level=level)
    if len(contours) == 0:
        raise RuntimeError("No contour found at selected isodensity level.")

    r_cont, z_cont = choose_attached_contour(
        contours, r_cent, z_cent, z_surface, attach_tol_z=cfg["ATTACH_TOL_Z"]
    )

    r_prof, z_prof = build_outer_branch_profile(
        r_cont, z_cont, side=cfg["FIT_SIDE"], branch_quantile=cfg["BRANCH_QUANTILE"]
    )

    fit = fit_macroscopic_cap(
        r_prof=r_prof,
        z_prof=z_prof,
        z_surface=z_surface,
        side=cfg["FIT_SIDE"],
        offset_low=cfg["CAP_FIT_OFFSET_LOW"],
        offset_high=cfg["CAP_FIT_OFFSET_HIGH"],
        min_points=cfg["CAP_MIN_POINTS"],
        do_line_crosscheck=cfg["DO_LINE_CROSSCHECK"],
    )

    return {
        "z_surface": z_surface,
        "z_thr": z_thr,
        "n_frames": len(frames),
        "timesteps": [fr["timestep"] for fr in frames],
        "rho": rho,
        "rho_s": rho_s,
        "r_edges": r_edges,
        "z_edges": z_edges,
        "r_cent": r_cent,
        "z_cent": z_cent,
        "rho_bulk": rho_bulk,
        "level": level,
        "r_cont": r_cont,
        "z_cont": z_cont,
        "r_prof": r_prof,
        "z_prof": z_prof,
        "fit": fit,
    }


# =========================================================
# Plotting
# =========================================================
def make_figure(res, cfg):
    Path(cfg["OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=cfg["FIGSIZE"])

    # ---- left: density map ----
    im = ax[0].imshow(
        res["rho_s"].T,
        origin="lower",
        aspect="auto",
        extent=[res["r_edges"][0], res["r_edges"][-1], res["z_edges"][0], res["z_edges"][-1]],
        cmap="viridis"
    )
    cbar = plt.colorbar(im, ax=ax[0])
    cbar.set_label(r"Number density of Ow ($\AA^{-3}$)", fontsize=cfg["AXES_LABEL_SIZE"])
    cbar.ax.tick_params(labelsize=cfg["TICK_SIZE"])

    ax[0].plot(res["r_cont"], res["z_cont"], color="red", lw=cfg["LINE_WIDTH"],
               label=rf"$0.5\,\rho_{{\mathrm{{bulk}}}}$ contour")
    ax[0].axhline(res["z_surface"], color="white", ls="--", lw=1.4,
                  label=rf"$z_{{\mathrm{{surface}}}} = {res['z_surface']:.2f}\ \AA$")
    ax[0].set_xlabel(r"$r\,(\AA)$", fontsize=cfg["AXES_LABEL_SIZE"])
    ax[0].set_ylabel(r"$z\,(\AA)$", fontsize=cfg["AXES_LABEL_SIZE"])
    ax[0].set_title("Time-averaged coarse-grained density map", fontsize=cfg["TITLE_SIZE"])
    ax[0].tick_params(labelsize=cfg["TICK_SIZE"])
    ax[0].legend(loc="upper right", fontsize=cfg["LEGEND_SIZE"], frameon=True)

    # ---- right: macroscopic cap fit ----
    fit = res["fit"]
    ax[1].plot(res["r_prof"], res["z_prof"], ".", ms=3, color="dodgerblue", alpha=0.75,
               label="Selected contour branch")
    ax[1].plot(res["r_prof"][fit["fit_mask"]], res["z_prof"][fit["fit_mask"]],
               "o", ms=3.5, color="red", label="Macroscopic cap segment")
    ax[1].plot([fit["r_turn"]], [fit["z_turn"]], "ks", ms=4.5, label="Film-edge / turning point")
    ax[1].axhline(res["z_surface"], color="black", ls="--", lw=1.2)

    # circle
    tt = np.linspace(0, 2 * np.pi, 600)
    rr = fit["xc"] + fit["R"] * np.cos(tt)
    zz = fit["yc"] + fit["R"] * np.sin(tt)
    ax[1].plot(rr, zz, "k-", lw=cfg["LINE_WIDTH"],
               label=rf"Macroscopic circle fit, $\theta_{{\mathrm{{app}}}} = {fit['theta_circle']:.2f}^\circ$")

    # line cross-check
    if cfg["DO_LINE_CROSSCHECK"] and ("m_line" in fit):
        rr2 = np.linspace(np.min(res["r_prof"]), np.max(res["r_prof"]), 200)
        zz2 = fit["m_line"] * rr2 + fit["b_line"]
        ax[1].plot(rr2, zz2, color="orange", lw=1.5, ls="--",
                   label=rf"Line cross-check, $\theta = {fit['theta_line']:.2f}^\circ$")

    ax[1].set_xlabel(r"$r\,(\AA)$", fontsize=cfg["AXES_LABEL_SIZE"])
    ax[1].set_ylabel(r"$z\,(\AA)$", fontsize=cfg["AXES_LABEL_SIZE"])
    ax[1].set_title("Apparent/macroscopic fit above precursor film", fontsize=cfg["TITLE_SIZE"])
    ax[1].tick_params(labelsize=cfg["TICK_SIZE"])
    ax[1].legend(loc="best", fontsize=cfg["LEGEND_SIZE"], frameon=True)

    fig.tight_layout()

    base = Path(cfg["OUTPUT_DIR"]) / cfg["FIG_BASENAME"]
    if cfg["SAVE_PNG"]:
        fig.savefig(str(base) + ".png", dpi=cfg["DPI"], bbox_inches="tight")
    if cfg["SAVE_PDF"]:
        fig.savefig(str(base) + ".pdf", bbox_inches="tight")

    if cfg["SHOW_FIG"]:
        plt.show()
    else:
        plt.close(fig)


# =========================================================
# Main
# =========================================================
def main():
    res = analyze_contact_angle(CONFIG)

    print("=" * 72)
    print(f"Frames used = {res['n_frames']}")
    print(f"First timestep = {res['timesteps'][0]}, last timestep = {res['timesteps'][-1]}")
    print(f"z_surface = {res['z_surface']:.4f} Å")
    print(f"rho_bulk = {res['rho_bulk']:.6f} Å^-3")
    print(f"Contour level = {res['level']:.6f} Å^-3")
    print("-" * 72)
    print("Apparent/macroscopic measurement (recommended for strong wetting / precursor film):")
    print(f"Turning point (film edge): r_turn = {res['fit']['r_turn']:.4f} Å, z_turn = {res['fit']['z_turn']:.4f} Å")
    print(f"Macroscopic circle-fit apparent contact angle theta_app = {res['fit']['theta_circle']:.2f} deg")
    print(f"Circle center = ({res['fit']['xc']:.4f}, {res['fit']['yc']:.4f}), R = {res['fit']['R']:.4f} Å")
    print(f"Extrapolated contact radius at z_surface: r_int = {res['fit']['r_int']:.4f} Å")
    if "theta_line" in res["fit"]:
        print(f"Line cross-check theta_line = {res['fit']['theta_line']:.2f} deg")
    print("=" * 72)

    make_figure(res, CONFIG)


if __name__ == "__main__":
    main()
