import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import measure

# ============================================================
# SCI-style contact-angle measurement from atom coordinates
# Robust version for different wetting states, including cases
# with adsorption layers / precursor-film-like near-wall features.
#
# Core idea:
# 1) atom coordinates -> axisymmetric density map rho(r,z)
# 2) choose the contour component attached to the substrate
# 3) on the ordered contour, pick the right-side contiguous segment
#    in several near-wall fitting windows
# 4) use weighted local line fits (default) to avoid the wrong small
#    circle / mixed-branch problem
# 5) choose the final theta from the median of valid candidate windows
#
# Default recommendation for nanodroplets and spreading cases:
#     FIT_METHOD = "weighted_line_auto"
#
# For nearly spherical droplets, you may still try:
#     FIT_METHOD = "circle"
# but weighted_line_auto is more robust in practice.
# ============================================================

CONFIG = {
    # ---------------- input files ----------------
    "TRJ_FILE":  r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/droplet_meas_O.lammpstrj",
    "DATA_FILE": r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/final_fast_condense_meas065.data",

    # substrate atom types in DATA file
    "SUBSTRATE_TYPES": (1, 2),

    # angle measured on which side of the droplet profile
    # usually use right for a sessile droplet in (r,z)
    "FIT_SIDE": "right",   # "right" or "left"

    # ---------------- density-map parameters ----------------
    "SURFACE_TOP_FRACTION": 0.002,
    "DR": 0.5,
    "DZ": 0.5,
    "R_MARGIN": 4.0,
    "Z_MARGIN": 4.0,
    "GAUSS_SIGMA_R": 2.0,
    "GAUSS_SIGMA_Z": 2.0,

    # bulk-density estimate and isodensity contour
    "BULK_R_MIN": 2.0,
    "BULK_Z_EXCLUDE": 4.0,
    "BULK_QUANTILE": 0.95,
    "CONTOUR_RATIO": 0.5,

    # ---------------- contour selection ----------------
    # choose contour component attached to substrate
    "ATTACH_TOL_Z": 5.0,

    # ---------------- fitting strategy ----------------
    # robust default:
    #   weighted_line_auto
    # optional:
    #   line, circle
    "FIT_METHOD": "weighted_line_auto",

    # candidate windows above z_surface: [low, high] in Å
    # strongly recommended not to start too low, to avoid adsorption layer
    "FIT_WINDOW_LOW_LIST":  [2.0, 3.0, 4.0],
    "FIT_WINDOW_HIGH_LIST": [8.0, 10.0, 12.0, 15.0],

    # weighted local line fit:
    # z = m*r + b, weights = 1 / (z-zmin+1)^p
    # p = 1 is a good robust default
    "LINE_WEIGHT_POWER": 1.0,

    # candidate validity checks
    "MIN_POINTS_PER_RUN": 10,
    "MIN_ABS_SLOPE": 0.05,
    "MONOTONIC_FRACTION": 0.55,

    # final-theta preference: if possible, prefer windows whose lower bound
    # is not too close to the substrate, to reduce adsorption-layer bias
    "FINAL_PREFERRED_LOW_MIN": 3.0,

    # reference: discard obviously pathological angles
    "ANGLE_MIN": 1.0,
    "ANGLE_MAX": 179.0,

    # plotting / output
    "SHOW_FIG": True,
    "SAVE_FIG": True,
    "FIG_DPI": 600,
    "OUTPUT_DIR": r"D:/MDSimulations/ContactAngle_Measurement/linux_result065/contact_angle_output",
    "FIG_BASENAME": "contact_angle_density_universal_v2",

    # Times New Roman / SCI-like figure style
    "FONT_FAMILY": "Times New Roman",
    "FONT_SIZE": 11,
    "TITLE_SIZE": 12,
    "LEGEND_SIZE": 9,
    "LINEWIDTH": 1.8,
}


# ============================================================
# 0. plotting style
# ============================================================
def set_plot_style(cfg):
    plt.rcParams["font.family"] = cfg["FONT_FAMILY"]
    plt.rcParams["font.size"] = cfg["FONT_SIZE"]
    plt.rcParams["axes.titlesize"] = cfg["TITLE_SIZE"]
    plt.rcParams["axes.labelsize"] = cfg["FONT_SIZE"]
    plt.rcParams["legend.fontsize"] = cfg["LEGEND_SIZE"]
    plt.rcParams["xtick.labelsize"] = cfg["FONT_SIZE"]
    plt.rcParams["ytick.labelsize"] = cfg["FONT_SIZE"]
    plt.rcParams["axes.linewidth"] = 1.0
    plt.rcParams["lines.linewidth"] = cfg["LINEWIDTH"]
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.transparent"] = False


# ============================================================
# 1. read substrate z from data
# ============================================================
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

    if len(z_list) == 0:
        raise RuntimeError("No substrate atoms found in DATA file.")

    return np.array(z_list, dtype=float)


def estimate_surface_plane(z_sub, top_fraction=0.002):
    q = 1.0 - top_fraction
    z_thr = np.quantile(z_sub, q)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr, z_top


# ============================================================
# 2. read lammpstrj
# ============================================================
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
        if not atoms_header.startswith("ITEM: ATOMS"):
            raise RuntimeError("Invalid lammpstrj: missing ATOMS section.")

        cols = atoms_header.replace("ITEM: ATOMS", "").strip().split()
        col_index = {c: j for j, c in enumerate(cols)}
        for c in ["x", "y", "z"]:
            if c not in col_index:
                raise RuntimeError(f"ATOMS columns missing '{c}'.")

        atom_lines = lines[i + 9:i + 9 + natoms]
        arr = np.array([[float(x) for x in ln.split()] for ln in atom_lines], dtype=float)

        frames.append({
            "timestep": timestep,
            "Lx": Lx,
            "Ly": Ly,
            "Lz": Lz,
            "x": arr[:, col_index["x"]],
            "y": arr[:, col_index["y"]],
            "z": arr[:, col_index["z"]],
        })
        i = i + 9 + natoms

    if len(frames) == 0:
        raise RuntimeError("No frames found in lammpstrj.")
    return frames


# ============================================================
# 3. PBC handling + radialization
# ============================================================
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
    x = frame["x"]
    y = frame["y"]
    z = frame["z"]
    Lx = frame["Lx"]
    Ly = frame["Ly"]

    cx0 = circular_mean(x, Lx)
    cy0 = circular_mean(y, Ly)
    xu = unwrap_around_center(x, cx0, Lx)
    yu = unwrap_around_center(y, cy0, Ly)
    cx = np.mean(xu)
    cy = np.mean(yu)
    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z


# ============================================================
# 4. build axisymmetric density map rho(r,z)
# ============================================================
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

    dr = cfg["DR"]
    dz = cfg["DZ"]
    r_edges = np.arange(0.0, np.quantile(all_r, 0.999) + cfg["R_MARGIN"] + dr, dr)
    z_edges = np.arange(z_surface, np.quantile(all_z, 0.999) + cfg["Z_MARGIN"] + dz, dz)

    H_sum = np.zeros((len(r_edges) - 1, len(z_edges) - 1), dtype=float)
    for r, z in rz_frames:
        H, _, _ = np.histogram2d(r, z, bins=[r_edges, z_edges])
        H_sum += H

    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_cent = 0.5 * (z_edges[:-1] + z_edges[1:])

    vol = 2.0 * np.pi * r_cent[:, None] * dr * dz
    vol[0, :] = np.pi * (dr ** 2) * dz

    rho = H_sum / (len(frames) * vol)
    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    return rho_s, r_edges, z_edges, r_cent, z_cent


# ============================================================
# 5. contour extraction and selection
# ============================================================
def contour_pixel_to_physical(contour, r_cent, z_cent):
    zi = contour[:, 0]
    ri = contour[:, 1]
    r = np.interp(ri, np.arange(len(r_cent)), r_cent)
    z = np.interp(zi, np.arange(len(z_cent)), z_cent)
    return r, z


def extract_contours(rho_s, r_cent, z_cent, level):
    raw = measure.find_contours(rho_s.T, level=level)
    contours = []
    for c in raw:
        r, z = contour_pixel_to_physical(c, r_cent, z_cent)
        contours.append({"r": r, "z": z})
    if not contours:
        raise RuntimeError("No isodensity contour found.")
    return contours


def select_attached_contour(contours, z_surface, attach_tol_z=5.0):
    attached = []
    for ct in contours:
        r = ct["r"]
        z = ct["z"]
        if z.min() <= z_surface + attach_tol_z:
            score = np.max(r) + 0.05 * len(r)
            attached.append((score, ct))
    if not attached:
        # fallback: the lowest contour
        return min(contours, key=lambda ct: ct["z"].min())
    return max(attached, key=lambda x: x[0])[1]


# ============================================================
# 6. ordered-contour runs in candidate windows
# ============================================================
def cyclic_true_runs(mask):
    n = len(mask)
    if n == 0:
        return []

    runs = []
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1

    if len(runs) >= 2 and runs[0][0] == 0 and runs[-1][1] == n:
        merged = (runs[-1][0], runs[0][1] + n)
        runs = [merged] + runs[1:-1]

    return runs


def get_run_points(r, z, run):
    i, j = run
    n = len(r)
    idx = np.arange(i, j) % n
    return r[idx], z[idx], idx


def choose_right_side_run(r, z, z_surface, low, high, min_points):
    mask = (z >= z_surface + low) & (z <= z_surface + high)
    runs = cyclic_true_runs(mask)
    if not runs:
        return None

    candidates = []
    for run in runs:
        rr, zz, idx = get_run_points(r, z, run)
        if len(rr) < min_points:
            continue
        # score: prefer the contiguous run farthest to the right
        score = np.mean(rr) + 0.25 * np.max(rr) + 0.001 * len(rr)
        candidates.append((score, rr, zz, idx, run))

    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])


# ============================================================
# 7. candidate validity checks and fitting
# ============================================================
def sort_by_z(rr, zz):
    order = np.argsort(zz)
    return rr[order], zz[order]


def monotonic_fraction(rr, zz):
    rr_s, zz_s = sort_by_z(rr, zz)
    if len(rr_s) < 4:
        return 0.0, 0
    dr = np.diff(rr_s)
    dr = dr[np.abs(dr) > 1e-12]
    if len(dr) == 0:
        return 0.0, 0
    pos = np.sum(dr > 0)
    neg = np.sum(dr < 0)
    if pos >= neg:
        frac = pos / len(dr)
        sign = 1
    else:
        frac = neg / len(dr)
        sign = -1
    return frac, sign


def weighted_line_fit(rr, zz, weight_power=1.0):
    rr_s, zz_s = sort_by_z(rr, zz)
    w = 1.0 / ((zz_s - zz_s.min()) + 1.0) ** weight_power
    coef = np.polyfit(rr_s, zz_s, deg=1, w=w)
    m, b = coef
    return m, b, rr_s, zz_s, w


def theta_from_line_slope(m):
    acute = math.degrees(math.atan(abs(m)))
    # For right-side profile in (r,z):
    #   m < 0 -> hydrophilic / apparent theta < 90
    #   m > 0 -> hydrophobic / apparent theta > 90
    if m < 0:
        theta = acute
    else:
        theta = 180.0 - acute
    return theta


def fit_circle(rr, zz):
    A = np.c_[2.0 * rr, 2.0 * zz, np.ones_like(rr)]
    b = rr**2 + zz**2
    xc, yc, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    R = math.sqrt(max(c0 + xc**2 + yc**2, 0.0))
    return xc, yc, R


def theta_from_circle(xc, yc, R, z_surface, side="right"):
    c = z_surface - yc
    if abs(c) >= R:
        return None, None, None

    if side.lower() == "right":
        r_int = xc + math.sqrt(R**2 - c**2)
    else:
        r_int = xc - math.sqrt(R**2 - c**2)

    # dz/dr = -(r-xc)/(z-yc)
    m = -(r_int - xc) / (z_surface - yc)
    theta = theta_from_line_slope(m)
    return theta, r_int, m


def analyze_candidates(contour, z_surface, cfg):
    r = contour["r"]
    z = contour["z"]
    candidates = []

    for low in cfg["FIT_WINDOW_LOW_LIST"]:
        for high in cfg["FIT_WINDOW_HIGH_LIST"]:
            if high <= low:
                continue

            picked = choose_right_side_run(
                r, z, z_surface,
                low=low,
                high=high,
                min_points=cfg["MIN_POINTS_PER_RUN"],
            )
            if picked is None:
                continue

            score, rr, zz, idx, run = picked
            frac, dominant_sign = monotonic_fraction(rr, zz)
            if frac < cfg["MONOTONIC_FRACTION"]:
                continue

            m, b, rr_s, zz_s, w = weighted_line_fit(rr, zz, weight_power=cfg["LINE_WEIGHT_POWER"])
            if abs(m) < cfg["MIN_ABS_SLOPE"]:
                continue
            theta = theta_from_line_slope(m)
            if not (cfg["ANGLE_MIN"] <= theta <= cfg["ANGLE_MAX"]):
                continue

            item = {
                "low": low,
                "high": high,
                "run": run,
                "rr": rr,
                "zz": zz,
                "rr_s": rr_s,
                "zz_s": zz_s,
                "w": w,
                "line_m": m,
                "line_b": b,
                "theta_line": theta,
                "monotonic_fraction": frac,
                "dominant_sign": dominant_sign,
            }

            # optional circle fit on the same contiguous segment
            try:
                xc, yc, R = fit_circle(rr, zz)
                theta_c, r_int_c, m_c = theta_from_circle(xc, yc, R, z_surface, side=cfg["FIT_SIDE"])
                item.update({
                    "circle_ok": theta_c is not None,
                    "circle_xc": xc,
                    "circle_yc": yc,
                    "circle_R": R,
                    "theta_circle": theta_c,
                    "circle_rint": r_int_c,
                    "circle_m": m_c,
                })
            except Exception:
                item.update({
                    "circle_ok": False,
                    "circle_xc": None,
                    "circle_yc": None,
                    "circle_R": None,
                    "theta_circle": None,
                    "circle_rint": None,
                    "circle_m": None,
                })

            candidates.append(item)

    if not candidates:
        raise RuntimeError(
            "No valid fitting window found.\n"
            "Try increasing FIT_WINDOW_HIGH_LIST, or decreasing MIN_ABS_SLOPE / MONOTONIC_FRACTION."
        )

    # robust final theta from the median of valid weighted-line candidates
    preferred = [c for c in candidates if c["low"] >= cfg["FINAL_PREFERRED_LOW_MIN"]]
    pool = preferred if len(preferred) > 0 else candidates

    thetas = np.array([c["theta_line"] for c in pool], dtype=float)
    theta_med = float(np.median(thetas))
    best = min(pool, key=lambda c: abs(c["theta_line"] - theta_med))

    return best, candidates, theta_med


# ============================================================
# 8. full analysis wrapper
# ============================================================
def analyze_contact_angle(cfg):
    # surface plane
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], substrate_types=cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr, z_top = estimate_surface_plane(z_sub, top_fraction=cfg["SURFACE_TOP_FRACTION"])

    # trajectory
    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])

    # density map
    rho_s, r_edges, z_edges, r_cent, z_cent = build_density_map(frames, z_surface, cfg)

    Rg, Zg = np.meshgrid(r_cent, z_cent, indexing="ij")
    bulk_mask = (Rg >= cfg["BULK_R_MIN"]) & (Zg >= z_surface + cfg["BULK_Z_EXCLUDE"])
    rho_candidates = rho_s[bulk_mask]
    rho_candidates = rho_candidates[rho_candidates > 0]
    if len(rho_candidates) == 0:
        raise RuntimeError("No valid region for bulk-density estimate.")

    rho_bulk = np.quantile(rho_candidates, cfg["BULK_QUANTILE"])
    level = cfg["CONTOUR_RATIO"] * rho_bulk

    contours = extract_contours(rho_s, r_cent, z_cent, level)
    selected = select_attached_contour(contours, z_surface, attach_tol_z=cfg["ATTACH_TOL_Z"])

    best, all_candidates, theta_med = analyze_candidates(selected, z_surface, cfg)

    result = {
        "z_surface": z_surface,
        "z_thr": z_thr,
        "n_frames": len(frames),
        "first_timestep": frames[0]["timestep"],
        "box": (frames[0]["Lx"], frames[0]["Ly"], frames[0]["Lz"]),
        "rho_s": rho_s,
        "r_edges": r_edges,
        "z_edges": z_edges,
        "r_cent": r_cent,
        "z_cent": z_cent,
        "rho_bulk": rho_bulk,
        "level": level,
        "selected_contour": selected,
        "best": best,
        "all_candidates": all_candidates,
        "theta_median": theta_med,
    }
    return result


# ============================================================
# 9. plotting
# ============================================================
def plot_result(result, cfg):
    z_surface = result["z_surface"]
    rho_s = result["rho_s"]
    r_edges = result["r_edges"]
    z_edges = result["z_edges"]
    selected = result["selected_contour"]
    best = result["best"]
    theta_med = result["theta_median"]

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # density map + selected contour
    im = ax[0].imshow(
        rho_s.T,
        origin="lower",
        aspect="auto",
        extent=[r_edges[0], r_edges[-1], z_edges[0], z_edges[-1]],
        cmap="viridis",
    )
    cbar = plt.colorbar(im, ax=ax[0], pad=0.02)
    cbar.set_label(r"Number density of Ow ($\AA^{-3}$)")
    ax[0].plot(selected["r"], selected["z"], color="red", lw=1.8,
               label=rf"$0.5\,\rho_{{\mathrm{{bulk}}}}$ contour")
    ax[0].axhline(z_surface, color="white", ls="--", lw=1.2,
                  label=rf"$z_{{\mathrm{{surface}}}}={z_surface:.2f}\ \AA$")
    ax[0].set_xlabel(r"$r$ ($\AA$)")
    ax[0].set_ylabel(r"$z$ ($\AA$)")
    ax[0].set_title("Axisymmetric density map")
    ax[0].legend(loc="upper right", frameon=True)

    # contour segment near contact line + best fit
    ax[1].plot(selected["r"], selected["z"], ".", ms=1.6, color="dodgerblue", alpha=0.7,
               label="Selected contour")
    ax[1].plot(best["rr"], best["zz"], color="orange", lw=1.4, label="Selected run")
    ax[1].plot(best["rr_s"], best["zz_s"], "o", ms=2.8, color="red", label="Fit points")
    ax[1].axhline(z_surface, color="black", ls="--", lw=1.0)

    if cfg["FIT_METHOD"].lower() in ["weighted_line_auto", "line"]:
        rr_plot = np.linspace(best["rr_s"].min() - 1.0, best["rr_s"].max() + 1.0, 200)
        zz_plot = best["line_m"] * rr_plot + best["line_b"]
        ax[1].plot(
            rr_plot,
            zz_plot,
            color="black",
            lw=1.8,
            label=f"Weighted line fit, theta={best['theta_line']:.2f}°",
        )
    else:
        if best.get("circle_ok", False):
            tt = np.linspace(0, 2*np.pi, 500)
            rr_plot = best["circle_xc"] + best["circle_R"] * np.cos(tt)
            zz_plot = best["circle_yc"] + best["circle_R"] * np.sin(tt)
            ax[1].plot(
                rr_plot,
                zz_plot,
                color="black",
                lw=1.8,
                label=f"Circle fit, theta={best['theta_circle']:.2f}°",
            )

    ax[1].set_xlabel(r"$r$ ($\AA$)")
    ax[1].set_ylabel(r"$z$ ($\AA$)")
    ax[1].set_title("Robust fitting near contact line")

    # zoom to near-wall region automatically
    rmax_zoom = max(np.max(best["rr_s"]) + 3.0, np.percentile(selected["r"], 95))
    zmin_zoom = z_surface - 1.5
    zmax_zoom = best["zz_s"].max() + 6.0
    ax[1].set_xlim(max(0.0, np.min(best["rr_s"]) - 8.0), rmax_zoom)
    ax[1].set_ylim(zmin_zoom, zmax_zoom)

    ax[1].legend(loc="best", frameon=True)

    plt.tight_layout()

    if cfg["SAVE_FIG"]:
        outdir = Path(cfg["OUTPUT_DIR"])
        outdir.mkdir(parents=True, exist_ok=True)
        png_file = outdir / f"{cfg['FIG_BASENAME']}.png"
        pdf_file = outdir / f"{cfg['FIG_BASENAME']}.pdf"
        fig.savefig(png_file, dpi=cfg["FIG_DPI"], facecolor="white")
        fig.savefig(pdf_file, dpi=cfg["FIG_DPI"], facecolor="white")
        print(f"Saved figure: {png_file}")
        print(f"Saved figure: {pdf_file}")

    if cfg["SHOW_FIG"]:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# 10. main
# ============================================================
def main():
    set_plot_style(CONFIG)
    result = analyze_contact_angle(CONFIG)
    best = result["best"]

    print("=" * 72)
    print(f"z_surface = {result['z_surface']:.4f} Å")
    print(f"surface threshold z_thr = {result['z_thr']:.4f} Å")
    print("-" * 72)
    print(f"frames = {result['n_frames']}")
    print(f"first timestep = {result['first_timestep']}")
    print(f"box = ({result['box'][0]:.3f}, {result['box'][1]:.3f}, {result['box'][2]:.3f}) Å")
    print("-" * 72)
    print(f"rho_bulk = {result['rho_bulk']:.6f} Å^-3")
    print(f"isodensity level = {result['level']:.6f} Å^-3 = {CONFIG['CONTOUR_RATIO']:.2f} * rho_bulk")
    print("-" * 72)
    print(f"valid candidate windows = {len(result['all_candidates'])}")
    print(f"median theta from valid weighted-line candidates = {result['theta_median']:.2f} deg")
    print("Best window:")
    print(f"  low = {best['low']:.2f} Å, high = {best['high']:.2f} Å")
    print(f"  monotonic fraction = {best['monotonic_fraction']:.2f}")
    print(f"  weighted-line slope m = {best['line_m']:.6f}")
    print(f"  theta (final) = {best['theta_line']:.2f} deg")
    if best.get("circle_ok", False):
        print(f"  same-run circle theta (reference only) = {best['theta_circle']:.2f} deg")
    else:
        print("  same-run circle fit: not valid / no intersection with z_surface")
    print("=" * 72)

    plot_result(result, CONFIG)


if __name__ == "__main__":
    main()
