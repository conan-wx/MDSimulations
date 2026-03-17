import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage import measure
import math
from pathlib import Path

# =========================================================
#  SCI-style contact angle measurement from atom coordinates
#  Method:
#    atom coordinates -> time-averaged axisymmetric density rho(r,z)
#    -> attached isodensity contour -> right/left branch extraction
#    -> turning point (film edge) detection -> LINEAR fit window
#    -> apparent contact angle from line extrapolation to z_surface
#
#  This version is intended for cases with precursor film / strong wetting,
#  where the user wants a line fit like the example in your Fig.2.
#
#  IMPORTANT:
#  1) theta here is the acute apparent/macroscopic contact angle:
#         theta = arctan(|dz/dr|)
#     This matches the common line-fit plotting style for wetting droplets.
#  2) For difficult cases, use MANUAL_RELATIVE fit window first.
# =========================================================

CONFIG = {
    # ---------- input files ----------
    "TRJ_FILE":  r"droplet_meas_O.lammpstrj",
    "DATA_FILE": r"final_fast_condense_meas065.data",

    # ---------- output ----------
    "OUTPUT_DIR":  r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/contact_angle_output_gpt",
    "FIG_BASENAME": "contact_angle_linefit_manual",
    "SAVE_PNG": True,
    "SAVE_PDF": True,
    "DPI": 600,

    # ---------- substrate ----------
    "SUBSTRATE_TYPES": (1, 2),
    "SURFACE_TOP_FRACTION": 0.002,

    # ---------- density map ----------
    "DR": 1.0,
    "DZ": 1.0,
    "R_MARGIN": 5.0,
    "Z_MARGIN": 5.0,
    "GAUSS_SIGMA_R": 2.4,
    "GAUSS_SIGMA_Z": 2.4,
    "BULK_R_MIN": 3.0,
    "BULK_Z_EXCLUDE": 8.0,
    "BULK_QUANTILE": 0.97,
    "CONTOUR_RATIO": 0.50,
    "ATTACH_TOL_Z": 4.0,

    # ---------- branch extraction ----------
    "FIT_SIDE": "right",          # "right" or "left"
    "PROFILE_Z_ROUND": 1,          # rounding precision for branch profile
    "PROFILE_SMOOTH_SIGMA": 1.0,   # 1D smoothing of r(z)

    # ---------- fit window mode ----------
    # options:
    #   "manual_relative" : z in [z_turn + REL_LOW, z_turn + REL_HIGH]
    #   "manual_absolute" : z in [ABS_LOW, ABS_HIGH]
    #   "auto"            : scan many windows and choose best linear one
    "FIT_WINDOW_MODE": "manual_relative",

    # ---- recommended for your wetfac=0.65 case (Fig.2-like line fit) ----
    "FIT_Z_REL_LOW":  -1.0,
    "FIT_Z_REL_HIGH":  8.5,

    # ---- only used if FIT_WINDOW_MODE == "manual_absolute" ----
    "FIT_Z_ABS_LOW":  27.0,
    "FIT_Z_ABS_HIGH": 36.8,

    # ---- only used if FIT_WINDOW_MODE == "auto" ----
    "AUTO_REL_LOW_LIST":  [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0],
    "AUTO_REL_HIGH_LIST": [7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0],
    "AUTO_MIN_POINTS": 10,
    "AUTO_MIN_MONOTONIC_FRACTION": 0.80,
    "AUTO_PREFERRED_REL_LOW": -1.0,
    "AUTO_PREFERRED_SPAN": 8.5,

    # ---------- plotting ----------
    "FIGSIZE": (12.0, 5.2),
    "TITLE_SIZE": 12,
    "LABEL_SIZE": 12,
    "TICK_SIZE": 11,
    "LEGEND_SIZE": 10,
    "LINEWIDTH": 1.8,
    "AXES_LINEWIDTH": 1.2,
    "MARKER_SIZE": 18,
    "CONTOUR_COLOR": "red",
    "FIT_POINTS_COLOR": "#c62828",
    "BRANCH_COLOR": "#6fb6ff",
    "LINE_COLOR": "black",
    "SURFACE_COLOR": "#555555",
}


# ============================== plotting style ==============================
def setup_mpl_style(cfg):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix",
        "axes.linewidth": cfg["AXES_LINEWIDTH"],
        "axes.labelsize": cfg["LABEL_SIZE"],
        "axes.titlesize": cfg["TITLE_SIZE"],
        "xtick.labelsize": cfg["TICK_SIZE"],
        "ytick.labelsize": cfg["TICK_SIZE"],
        "legend.fontsize": cfg["LEGEND_SIZE"],
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": cfg["AXES_LINEWIDTH"],
        "ytick.major.width": cfg["AXES_LINEWIDTH"],
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ============================== I/O helpers ================================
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
        if s.startswith(("Bonds", "Velocities", "Angles", "Dihedrals", "Impropers")):
            break
        parts = s.split()
        if len(parts) < 7:
            continue
        atom_type = int(parts[2])
        if atom_type in substrate_types:
            z_list.append(float(parts[6]))

    if not z_list:
        raise RuntimeError("No substrate atoms were read from DATA file.")
    return np.array(z_list, dtype=float)


def estimate_surface_plane(z_sub, top_fraction=0.002):
    z_thr = np.quantile(z_sub, 1.0 - top_fraction)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr


def read_lammpstrj_frames(trj_file):
    frames = []
    with open(trj_file, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue

            timestep = int(f.readline().strip())
            if not f.readline().startswith("ITEM: NUMBER OF ATOMS"):
                raise RuntimeError("Malformed lammpstrj: missing NUMBER OF ATOMS")
            natoms = int(f.readline().strip())

            bounds_header = f.readline().strip()
            if not bounds_header.startswith("ITEM: BOX BOUNDS"):
                raise RuntimeError("Malformed lammpstrj: missing BOX BOUNDS")
            xb = list(map(float, f.readline().split()))
            yb = list(map(float, f.readline().split()))
            zb = list(map(float, f.readline().split()))
            Lx, Ly, Lz = xb[1]-xb[0], yb[1]-yb[0], zb[1]-zb[0]

            atom_header = f.readline().strip()
            if not atom_header.startswith("ITEM: ATOMS"):
                raise RuntimeError("Malformed lammpstrj: missing ATOMS header")
            cols = atom_header.replace("ITEM: ATOMS", "").strip().split()
            col_idx = {c: i for i, c in enumerate(cols)}
            for key in ("x", "y", "z"):
                if key not in col_idx:
                    raise RuntimeError(f"ATOMS section lacks column '{key}'")

            block = np.loadtxt([f.readline() for _ in range(natoms)])
            x = block[:, col_idx["x"]]
            y = block[:, col_idx["y"]]
            z = block[:, col_idx["z"]]
            frames.append({
                "timestep": timestep,
                "Lx": Lx, "Ly": Ly, "Lz": Lz,
                "x": x, "y": y, "z": z,
            })

    if not frames:
        raise RuntimeError("No frames read from lammpstrj.")
    return frames


# ============================== geometry ===================================
def circular_mean(coord, boxlen):
    theta = 2.0 * np.pi * coord / boxlen
    c = np.mean(np.exp(1j * theta))
    ang = np.angle(c)
    if ang < 0:
        ang += 2.0 * np.pi
    return ang * boxlen / (2.0 * np.pi)


def unwrap_about_center(coord, center, boxlen):
    d = coord - center
    d[d >  boxlen / 2.0] -= boxlen
    d[d < -boxlen / 2.0] += boxlen
    return center + d


def radialize_frame(frame):
    x, y, z = frame["x"], frame["y"], frame["z"]
    Lx, Ly = frame["Lx"], frame["Ly"]

    cx0 = circular_mean(x, Lx)
    cy0 = circular_mean(y, Ly)

    xu = unwrap_about_center(x, cx0, Lx)
    yu = unwrap_about_center(y, cy0, Ly)

    cx = np.mean(xu)
    cy = np.mean(yu)
    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z


# ============================== density map =================================
def build_density_map(frames, z_surface, cfg):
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

    r_max = np.quantile(all_r, 0.999) + cfg["R_MARGIN"]
    z_max = np.quantile(all_z, 0.999) + cfg["Z_MARGIN"]
    r_edges = np.arange(0.0, r_max + cfg["DR"], cfg["DR"])
    z_edges = np.arange(z_surface, z_max + cfg["DZ"], cfg["DZ"])

    H_sum = np.zeros((len(r_edges)-1, len(z_edges)-1), dtype=float)
    for r, z in rz_frames:
        H, _, _ = np.histogram2d(r, z, bins=[r_edges, z_edges])
        H_sum += H

    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_cent = 0.5 * (z_edges[:-1] + z_edges[1:])

    vol = (2.0 * np.pi * r_cent[:, None] * cfg["DR"] * cfg["DZ"])
    vol[0, :] = np.pi * (cfg["DR"] ** 2) * cfg["DZ"]
    rho = H_sum / (len(frames) * vol)
    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    return rho_s, r_edges, z_edges, r_cent, z_cent


def estimate_bulk_density(rho_s, r_cent, z_cent, z_surface, cfg):
    Rg, Zg = np.meshgrid(r_cent, z_cent, indexing="ij")
    mask = (Rg >= cfg["BULK_R_MIN"]) & (Zg >= z_surface + cfg["BULK_Z_EXCLUDE"])
    vals = rho_s[mask]
    vals = vals[vals > 0.0]
    if len(vals) == 0:
        raise RuntimeError("No valid region for rho_bulk estimation.")
    rho_bulk = np.quantile(vals, cfg["BULK_QUANTILE"])
    return rho_bulk


# ============================== contour processing ==========================
def extract_attached_contour(rho_s, r_cent, z_cent, level, z_surface, attach_tol_z):
    contours = measure.find_contours(rho_s.T, level=level)
    if not contours:
        raise RuntimeError("No isodensity contour found.")

    chosen = None
    best_score = -np.inf
    for c in contours:
        zi = c[:, 0]
        ri = c[:, 1]
        r_cont = np.interp(ri, np.arange(len(r_cent)), r_cent)
        z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)

        if z_cont.min() > z_surface + attach_tol_z:
            continue

        score = 2.0 * (r_cont.max() - r_cont.min()) + (z_cont.max() - z_cont.min()) + 0.02 * len(r_cont)
        if score > best_score:
            best_score = score
            chosen = (r_cont, z_cont)

    if chosen is None:
        raise RuntimeError("No substrate-attached contour found.")
    return chosen


def build_branch_profile(r_cont, z_cont, side="right", z_round_digits=1):
    zq = np.round(z_cont, z_round_digits)
    pts = []
    for zv in np.unique(zq):
        rr = r_cont[zq == zv]
        if side.lower() == "right":
            pts.append((rr.max(), zv))
        else:
            pts.append((rr.min(), zv))
    prof = np.array(sorted(pts, key=lambda x: x[1]), dtype=float)
    return prof[:, 0], prof[:, 1]


def find_turning_point(r_prof, z_prof, smooth_sigma=1.0, side="right"):
    rs = gaussian_filter1d(r_prof, sigma=smooth_sigma)
    idx = np.argmax(rs) if side.lower() == "right" else np.argmin(rs)
    return idx, rs


# ============================== line fitting ================================
def fit_line_z_of_r(r_fit, z_fit):
    m, b = np.polyfit(r_fit, z_fit, 1)   # z = m r + b
    pred = m * r_fit + b
    ss_res = np.sum((z_fit - pred) ** 2)
    ss_tot = np.sum((z_fit - np.mean(z_fit)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    theta = np.degrees(np.arctan(abs(m)))
    return m, b, theta, r2


def select_manual_window(r_prof, z_prof, z_turn, cfg):
    mode = cfg["FIT_WINDOW_MODE"].lower()
    if mode == "manual_relative":
        z_low = z_turn + cfg["FIT_Z_REL_LOW"]
        z_high = z_turn + cfg["FIT_Z_REL_HIGH"]
    elif mode == "manual_absolute":
        z_low = cfg["FIT_Z_ABS_LOW"]
        z_high = cfg["FIT_Z_ABS_HIGH"]
    else:
        raise ValueError("select_manual_window called with non-manual mode")

    mask = (z_prof >= z_low) & (z_prof <= z_high)
    if np.count_nonzero(mask) < 5:
        raise RuntimeError(
            f"Manual fit window contains too few points. Current window: [{z_low:.2f}, {z_high:.2f}] Å"
        )
    return mask, z_low, z_high


def select_auto_window(r_prof, z_prof, z_turn, cfg):
    candidates = []
    for low_rel in cfg["AUTO_REL_LOW_LIST"]:
        for high_rel in cfg["AUTO_REL_HIGH_LIST"]:
            z_low = z_turn + low_rel
            z_high = z_turn + high_rel
            mask = (z_prof >= z_low) & (z_prof <= z_high)
            if np.count_nonzero(mask) < cfg["AUTO_MIN_POINTS"]:
                continue

            rr = r_prof[mask]
            zz = z_prof[mask]
            frac_mono = np.mean(np.diff(rr) <= 0.0) if cfg["FIT_SIDE"].lower() == "right" else np.mean(np.diff(rr) >= 0.0)
            if frac_mono < cfg["AUTO_MIN_MONOTONIC_FRACTION"]:
                continue

            m, b, theta, r2 = fit_line_z_of_r(rr, zz)
            z_span = zz.max() - zz.min()
            score = (
                2.0 * r2
                + 0.02 * len(rr)
                - 0.05 * abs(low_rel - cfg["AUTO_PREFERRED_REL_LOW"])
                - 0.05 * abs(z_span - cfg["AUTO_PREFERRED_SPAN"])
            )
            candidates.append((score, mask, z_low, z_high, m, b, theta, r2))

    if not candidates:
        raise RuntimeError("Auto mode could not find a valid linear fit window.")

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, mask, z_low, z_high, m, b, theta, r2 = candidates[0]
    return mask, z_low, z_high, m, b, theta, r2


def analyze_contact_angle(cfg):
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], substrate_types=cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr = estimate_surface_plane(z_sub, top_fraction=cfg["SURFACE_TOP_FRACTION"])

    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])
    rho_s, r_edges, z_edges, r_cent, z_cent = build_density_map(frames, z_surface, cfg)
    rho_bulk = estimate_bulk_density(rho_s, r_cent, z_cent, z_surface, cfg)
    level = cfg["CONTOUR_RATIO"] * rho_bulk

    r_cont, z_cont = extract_attached_contour(rho_s, r_cent, z_cent, level, z_surface, cfg["ATTACH_TOL_Z"])
    r_prof, z_prof = build_branch_profile(r_cont, z_cont, side=cfg["FIT_SIDE"], z_round_digits=cfg["PROFILE_Z_ROUND"])

    i_turn, r_smooth = find_turning_point(r_prof, z_prof, smooth_sigma=cfg["PROFILE_SMOOTH_SIGMA"], side=cfg["FIT_SIDE"])
    z_turn = z_prof[i_turn]
    r_turn = r_prof[i_turn]

    mode = cfg["FIT_WINDOW_MODE"].lower()
    if mode in ("manual_relative", "manual_absolute"):
        fit_mask, z_low, z_high = select_manual_window(r_prof, z_prof, z_turn, cfg)
        r_fit = r_prof[fit_mask]
        z_fit = z_prof[fit_mask]
        m, b, theta, r2 = fit_line_z_of_r(r_fit, z_fit)
    elif mode == "auto":
        fit_mask, z_low, z_high, m, b, theta, r2 = select_auto_window(r_prof, z_prof, z_turn, cfg)
        r_fit = r_prof[fit_mask]
        z_fit = z_prof[fit_mask]
    else:
        raise ValueError("FIT_WINDOW_MODE must be manual_relative, manual_absolute, or auto")

    # intersection with substrate reference plane
    if abs(m) < 1e-12:
        r_contact = np.nan
    else:
        r_contact = (z_surface - b) / m

    result = {
        "z_surface": z_surface,
        "z_thr": z_thr,
        "n_frames": len(frames),
        "rho_bulk": rho_bulk,
        "level": level,
        "r_cont": r_cont,
        "z_cont": z_cont,
        "r_prof": r_prof,
        "z_prof": z_prof,
        "r_smooth": r_smooth,
        "i_turn": i_turn,
        "z_turn": z_turn,
        "r_turn": r_turn,
        "fit_mask": fit_mask,
        "r_fit": r_fit,
        "z_fit": z_fit,
        "line_m": m,
        "line_b": b,
        "theta_deg": theta,
        "r2": r2,
        "r_contact": r_contact,
        "rho_s": rho_s,
        "r_edges": r_edges,
        "z_edges": z_edges,
    }
    return result


# ============================== plotting ====================================
def make_figure(result, cfg):
    fig, ax = plt.subplots(1, 2, figsize=cfg["FIGSIZE"])

    # left: density map
    im = ax[0].imshow(
        result["rho_s"].T,
        origin="lower",
        aspect="auto",
        extent=[result["r_edges"][0], result["r_edges"][-1], result["z_edges"][0], result["z_edges"][-1]],
        cmap="viridis",
    )
    cb = plt.colorbar(im, ax=ax[0])
    cb.set_label(r"Number density of Ow ($\mathrm{\AA^{-3}}$)")
    ax[0].plot(result["r_cont"], result["z_cont"], color=cfg["CONTOUR_COLOR"], lw=cfg["LINEWIDTH"],
               label=rf"Isocontour ($0.5\rho_{{\mathrm{{bulk}}}}$)")
    ax[0].axhline(result["z_surface"], color=cfg["SURFACE_COLOR"], ls="--", lw=1.2)
    ax[0].set_xlabel(r"$r$ (Å)")
    ax[0].set_ylabel(r"$z$ (Å)")
    ax[0].set_title("Time-averaged coarse-grained density map")
    ax[0].legend(loc="upper right", frameon=False)

    # right: branch + fit line
    ax[1].scatter(result["r_prof"], result["z_prof"], s=cfg["MARKER_SIZE"],
                  color=cfg["BRANCH_COLOR"], edgecolors="none", label="Extracted contour")
    ax[1].scatter(result["r_fit"], result["z_fit"], s=cfg["MARKER_SIZE"]*1.2,
                  facecolors="white", edgecolors=cfg["FIT_POINTS_COLOR"], linewidths=1.4,
                  label="Fit window")

    rr_line = np.linspace(min(result["r_fit"].min(), result["r_contact"]) - 1.5,
                          max(result["r_fit"].max(), result["r_contact"]) + 6.0, 200)
    zz_line = result["line_m"] * rr_line + result["line_b"]
    ax[1].plot(rr_line, zz_line, color=cfg["LINE_COLOR"], lw=cfg["LINEWIDTH"],
               label=rf"Fit line: $\theta={result['theta_deg']:.1f}^\circ$")

    ax[1].axhline(result["z_surface"], color=cfg["SURFACE_COLOR"], ls="--", lw=1.2)
    ax[1].plot(result["r_turn"], result["z_turn"], marker="s", color="black", ms=5)
    if np.isfinite(result["r_contact"]):
        ax[1].plot(result["r_contact"], result["z_surface"], marker="D", color="red", ms=6)

    ax[1].set_xlabel(r"$r$ (Å)")
    ax[1].set_ylabel(r"$z$ (Å)")
    ax[1].set_title("Linear fitting above precursor film")
    ax[1].legend(loc="upper right", frameon=False)

    plt.tight_layout()
    return fig


# ============================== main ========================================
def main():
    setup_mpl_style(CONFIG)
    outdir = Path(CONFIG["OUTPUT_DIR"])
    outdir.mkdir(parents=True, exist_ok=True)

    result = analyze_contact_angle(CONFIG)

    print("=" * 72)
    print(f"Frames used                  = {result['n_frames']}")
    print(f"z_surface                    = {result['z_surface']:.4f} Å")
    print(f"rho_bulk                     = {result['rho_bulk']:.6f} Å^-3")
    print(f"isocontour level             = {result['level']:.6f} Å^-3")
    print(f"turning point (film edge)    = (r={result['r_turn']:.4f}, z={result['z_turn']:.4f}) Å")
    print(f"fit line                     : z = {result['line_m']:.6f} * r + {result['line_b']:.6f}")
    print(f"R^2                          = {result['r2']:.4f}")
    print(f"apparent contact angle theta = {result['theta_deg']:.2f} deg")
    print(f"line-surface intersection    = r = {result['r_contact']:.4f} Å")
    print("=" * 72)

    fig = make_figure(result, CONFIG)

    stem = outdir / CONFIG["FIG_BASENAME"]
    if CONFIG["SAVE_PNG"]:
        fig.savefig(f"{stem}.png", dpi=CONFIG["DPI"])
    if CONFIG["SAVE_PDF"]:
        fig.savefig(f"{stem}.pdf")
    plt.show()


if __name__ == "__main__":
    main()
