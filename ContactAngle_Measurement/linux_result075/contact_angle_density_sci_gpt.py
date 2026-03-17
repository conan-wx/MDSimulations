import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure
import math
from pathlib import Path

# =========================================================
# Robust SCI-style contact angle measurement from atom coordinates
# 关键修正：
# 1) 先识别真正接触基底的液滴团簇
# 2) 只用该团簇构建密度图
# 3) 避免上方游离团簇/蒸汽团簇干扰等密度轮廓提取
# =========================================================

# -----------------------------
# A. USER CONFIGURATION
# -----------------------------
CONFIG = {
    # ===== 改成你的实际路径 =====
    "TRJ_FILE": "droplet_meas_O.lammpstrj",
    "DATA_FILE": "final_fast_condense_meas075.data",

    "SUBSTRATE_TYPES": (1, 2),
    "SURFACE_TOP_FRACTION": 0.002,

    # 拟合方式："line" 更适合接触线附近；"circle" 更适合较规则液滴
    "FIT_METHOD": "line",      # "line" or "circle"

    "DR": 0.5,
    "DZ": 0.5,
    "R_MARGIN": 4.0,
    "Z_MARGIN": 4.0,

    "GAUSS_SIGMA_R": 2.0,
    "GAUSS_SIGMA_Z": 2.0,
    "CONTOUR_RATIO": 0.5,

    # 拟合窗口（相对于 z_surface 往上算）
    "FIT_Z_LOW": 3.0,
    "FIT_Z_HIGH": 12.0,

    # ----- 新增：团簇识别参数 -----
    "CLUSTER_CUTOFF": 3.8,       # O-O 连通阈值 (Å)
    "MIN_CLUSTER_SIZE": 30,      # 忽略特别小的游离碎团
    "CONTACT_PAD": 10.0,         # z <= z_surface + CONTACT_PAD 认为“靠近基底”
    "CONTOUR_NEAR_SURFACE_PAD": 15.0,

    "SHOW_FIG": True,
    "SAVE_FIG": True,
    "OUTPUT_DIR": "contact_angle_output_gpt_fixed",
    "FIG_DPI": 600,
    "FIG_BASENAME": "contact_angle_density_sci_fixed",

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
        "mathtext.fontset": "stix",
    })

# -----------------------------
# C. DATA READING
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

    z_arr = np.array(z_list, dtype=float)
    if z_arr.size == 0:
        raise RuntimeError("No substrate atoms found in DATA file.")
    return z_arr

def estimate_surface_plane(z_sub, top_fraction=0.002):
    q = 1.0 - top_fraction
    z_thr = np.quantile(z_sub, q)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr, z_top

def parse_box_from_lines(bounds_header, bound_lines):
    vals = [list(map(float, x.split()[:2])) for x in bound_lines]
    xlo, xhi = vals[0]
    ylo, yhi = vals[1]
    zlo, zhi = vals[2]
    return xlo, xhi, ylo, yhi, zlo, zhi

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
        xlo, xhi, ylo, yhi, zlo, zhi = parse_box_from_lines(lines[i + 4], lines[i + 5:i + 8])
        Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo

        atoms_header = lines[i + 8].strip()
        cols = atoms_header.replace("ITEM: ATOMS", "").strip().split()
        col_index = {c: j for j, c in enumerate(cols)}

        atom_lines = lines[i + 9:i + 9 + natoms]
        data = np.array([[float(x) for x in ln.split()] for ln in atom_lines], dtype=float)

        # 兼容 x y z 或 xs ys zs
        if all(k in col_index for k in ("x", "y", "z")):
            x = data[:, col_index["x"]]
            y = data[:, col_index["y"]]
            z = data[:, col_index["z"]]
        elif all(k in col_index for k in ("xs", "ys", "zs")):
            x = xlo + data[:, col_index["xs"]] * Lx
            y = ylo + data[:, col_index["ys"]] * Ly
            z = zlo + data[:, col_index["zs"]] * Lz
        else:
            raise RuntimeError("Trajectory must contain either x y z or xs ys zs columns.")

        frames.append({
            "timestep": timestep,
            "xlo": xlo, "xhi": xhi, "Lx": Lx,
            "ylo": ylo, "yhi": yhi, "Ly": Ly,
            "zlo": zlo, "zhi": zhi, "Lz": Lz,
            "x": x, "y": y, "z": z
        })
        i = i + 9 + natoms
    return frames

# -----------------------------
# D. PERIODICITY + CLUSTERING
# -----------------------------
def wrap_coord(coord, lo, L):
    return np.mod(coord - lo, L)

def circular_mean(coord_wrapped, L):
    theta = 2.0 * np.pi * coord_wrapped / L
    c = np.mean(np.exp(1j * theta))
    ang = np.angle(c)
    if ang < 0:
        ang += 2.0 * np.pi
    return ang * L / (2.0 * np.pi)

def unwrap_around_center(coord_wrapped, center_wrapped, L):
    d = coord_wrapped - center_wrapped
    d[d >  L / 2.0] -= L
    d[d < -L / 2.0] += L
    return center_wrapped + d

def cluster_atoms_pbc(frame, cutoff):
    xw = wrap_coord(frame["x"], frame["xlo"], frame["Lx"])
    yw = wrap_coord(frame["y"], frame["ylo"], frame["Ly"])
    zw = wrap_coord(frame["z"], frame["zlo"], frame["Lz"])

    pts = np.column_stack([xw, yw, zw])
    tree = cKDTree(pts, boxsize=[frame["Lx"], frame["Ly"], frame["Lz"]])

    pairs = np.array(list(tree.query_pairs(r=cutoff, output_type="set")))
    n = len(pts)

    if pairs.size == 0:
        labels = np.arange(n, dtype=int)
        sizes = np.ones(n, dtype=int)
        return labels, sizes

    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    dat = np.ones(len(row), dtype=np.int8)
    graph = coo_matrix((dat, (row, col)), shape=(n, n))
    ncomp, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=ncomp)
    return labels, sizes

def select_contact_cluster(frame, z_surface, cutoff=3.8, min_cluster_size=30, contact_pad=10.0):
    labels, sizes = cluster_atoms_pbc(frame, cutoff)

    candidates = []
    for lab, size in enumerate(sizes):
        if size < min_cluster_size:
            continue
        idx = np.where(labels == lab)[0]
        zc = frame["z"][idx]
        contact_count = np.sum(zc <= z_surface + contact_pad)
        zmin = np.min(zc)
        zmax = np.max(zc)

        # 优先级：靠近基底的原子更多 -> zmin 更低 -> 团簇更大
        candidates.append((contact_count, -zmin, size, lab, idx, zmin, zmax))

    if not candidates:
        raise RuntimeError("No sufficiently large liquid cluster found. Try lowering MIN_CLUSTER_SIZE or increasing CLUSTER_CUTOFF.")

    candidates.sort(reverse=True, key=lambda t: (t[0], t[1], t[2]))
    contact_count, _, size, lab, idx, zmin, zmax = candidates[0]

    info = {
        "label": int(lab),
        "size": int(size),
        "contact_count": int(contact_count),
        "zmin": float(zmin),
        "zmax": float(zmax),
    }
    return idx, info

def radialize_selected_cluster(frame, idx):
    x = frame["x"][idx]
    y = frame["y"][idx]
    z = frame["z"][idx]

    xw = wrap_coord(x, frame["xlo"], frame["Lx"])
    yw = wrap_coord(y, frame["ylo"], frame["Ly"])

    cx0 = circular_mean(xw, frame["Lx"])
    cy0 = circular_mean(yw, frame["Ly"])

    xu = unwrap_around_center(xw, cx0, frame["Lx"])
    yu = unwrap_around_center(yw, cy0, frame["Ly"])

    cx = np.mean(xu)
    cy = np.mean(yu)

    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z, cx, cy

# -----------------------------
# E. DENSITY MAP + CONTOUR
# -----------------------------
def build_density_map(frames, z_surface, dr=0.5, dz=0.5, r_margin=4.0, z_margin=4.0,
                      cluster_cutoff=3.8, min_cluster_size=30, contact_pad=10.0):
    selected_frames = []
    all_r, all_z = [], []
    cluster_infos = []

    for fr in frames:
        idx, info = select_contact_cluster(
            fr, z_surface,
            cutoff=cluster_cutoff,
            min_cluster_size=min_cluster_size,
            contact_pad=contact_pad
        )
        r, z, cx, cy = radialize_selected_cluster(fr, idx)
        selected_frames.append((r, z))
        all_r.append(r)
        all_z.append(z)
        cluster_infos.append(info)

    all_r = np.concatenate(all_r)
    all_z = np.concatenate(all_z)

    r_max = np.quantile(all_r, 0.999) + r_margin
    z_max = np.quantile(all_z, 0.999) + z_margin

    r_edges = np.arange(0.0, r_max + dr, dr)
    z_edges = np.arange(z_surface, z_max + dz, dz)

    H_sum = np.zeros((len(r_edges) - 1, len(z_edges) - 1), dtype=float)

    for r, z in selected_frames:
        H, _, _ = np.histogram2d(r, z, bins=[r_edges, z_edges])
        H_sum += H

    r_cent = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_cent = 0.5 * (z_edges[:-1] + z_edges[1:])

    vol = 2.0 * np.pi * r_cent[:, None] * dr * dz
    vol[0, :] = np.pi * (dr ** 2) * dz
    rho = H_sum / (len(selected_frames) * vol)

    return rho, r_edges, z_edges, r_cent, z_cent, cluster_infos

def extract_main_contour(rho_s, r_cent, z_cent, level, z_surface, near_surface_pad=15.0):
    contours = measure.find_contours(rho_s.T, level=level)
    if not contours:
        raise RuntimeError(f"未能找到等密度面！(密度阈值: {level:.6f})")

    valid_contours = []
    for c in contours:
        zi = c[:, 0]
        z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)
        if np.min(z_cont) <= z_surface + near_surface_pad:
            valid_contours.append(c)

    if not valid_contours:
        raise RuntimeError("虽然找到了等密度面，但没有任何轮廓靠近基底。请检查 CONTACT_PAD / CONTOUR_RATIO / 轨迹本身。")

    cont = max(valid_contours, key=lambda c: c.shape[0])

    zi, ri = cont[:, 0], cont[:, 1]
    r_cont = np.interp(ri, np.arange(len(r_cent)), r_cent)
    z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)
    return r_cont, z_cont

def build_branch_profile(r_cont, z_cont, dz_bin=0.25):
    # 对每一小段 z 切片，只保留最外侧轮廓（最大 r）
    zmin, zmax = np.min(z_cont), np.max(z_cont)
    bins = np.arange(zmin, zmax + dz_bin, dz_bin)

    which = np.digitize(z_cont, bins)
    z_out, r_out = [], []

    for b in range(1, len(bins) + 1):
        mask = (which == b)
        if not np.any(mask):
            continue
        z_slice = z_cont[mask]
        r_slice = r_cont[mask]
        z_out.append(np.mean(z_slice))
        r_out.append(np.max(r_slice))

    z_out = np.array(z_out)
    r_out = np.array(r_out)

    order = np.argsort(z_out)
    return r_out[order], z_out[order]

# -----------------------------
# F. ANGLE / FITTING
# -----------------------------
def robust_contact_angle(drdz):
    cos_theta = -drdz / np.sqrt(drdz**2 + 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def fit_circle_2d(x, y):
    A = np.c_[2.0 * x, 2.0 * y, np.ones_like(x)]
    b = x**2 + y**2
    xc, yc, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    R = math.sqrt(max(c0 + xc**2 + yc**2, 0.0))
    return xc, yc, R

def make_fit_window(z_prof, z_surface, fit_z_low, fit_z_high):
    z_max_avail = np.max(z_prof) - z_surface
    actual_z_high = min(fit_z_high, z_max_avail * 0.9)
    actual_z_low = fit_z_low

    if actual_z_high <= actual_z_low:
        actual_z_low = max(0.0, z_max_avail * 0.2)
        actual_z_high = z_max_avail * 0.9

    mask = (z_prof >= z_surface + actual_z_low) & (z_prof <= z_surface + actual_z_high)
    return mask, actual_z_low, actual_z_high

def fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=20.0):
    mask, actual_z_low, actual_z_high = make_fit_window(z_prof, z_surface, fit_z_low, fit_z_high)
    x, y = r_prof[mask], z_prof[mask]

    if len(x) < 3:
        raise RuntimeError(f"拟合窗口内的数据点过少（{len(x)}个）！")

    xc, yc, R = fit_circle_2d(x, y)
    c = z_surface - yc
    radicand = max(0.0, R**2 - c**2)
    r_int = xc + math.sqrt(radicand)
    dx = r_int - xc

    if abs(dx) < 1e-12:
        drdz = 1e12 * np.sign(-c if c != 0 else 1.0)
    else:
        drdz = (-c / dx)

    theta = robust_contact_angle(drdz)

    return {
        "type": "circle",
        "theta": float(theta),
        "xc": float(xc), "yc": float(yc), "R": float(R),
        "r_int": float(r_int), "drdz": float(drdz),
        "fit_r": x, "fit_z": y,
        "actual_z_high": float(actual_z_high), "actual_z_low": float(actual_z_low)
    }

def fit_line_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=12.0):
    mask, actual_z_low, actual_z_high = make_fit_window(z_prof, z_surface, fit_z_low, fit_z_high)
    x, y = r_prof[mask], z_prof[mask]

    if len(x) < 2:
        raise RuntimeError(f"拟合窗口内的数据点过少（{len(x)}个）！无法执行线性拟合。")

    # 线性拟合：r = m*z + c
    A = np.c_[y, np.ones_like(y)]
    m, c = np.linalg.lstsq(A, x, rcond=None)[0]
    r_int = m * z_surface + c
    drdz = m
    theta = robust_contact_angle(drdz)

    return {
        "type": "line",
        "theta": float(theta),
        "m": float(m), "c": float(c),
        "r_int": float(r_int), "drdz": float(drdz),
        "fit_r": x, "fit_z": y,
        "actual_z_high": float(actual_z_high), "actual_z_low": float(actual_z_low)
    }

# -----------------------------
# G. ANALYSIS PIPELINE
# -----------------------------
def analyze_contact_angle(cfg):
    print(">>> 正在读取表面基底高度...")
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], substrate_types=cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr, z_top = estimate_surface_plane(z_sub, top_fraction=cfg["SURFACE_TOP_FRACTION"])
    print(f"    --> 基准表面 Z 高度: {z_surface:.4f} Å")
    print(f"    --> 表面分位阈值 Z_thr: {z_thr:.4f} Å，参与平均的表层原子数: {len(z_top)}")

    print(">>> 正在读取轨迹文件...")
    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])
    print(f"    --> 共读取 {len(frames)} 帧")

    print(">>> 正在识别接触基底的液滴团簇，并构建密度图...")
    rho, r_edges, z_edges, r_cent, z_cent, cluster_infos = build_density_map(
        frames, z_surface,
        dr=cfg["DR"], dz=cfg["DZ"],
        r_margin=cfg["R_MARGIN"], z_margin=cfg["Z_MARGIN"],
        cluster_cutoff=cfg["CLUSTER_CUTOFF"],
        min_cluster_size=cfg["MIN_CLUSTER_SIZE"],
        contact_pad=cfg["CONTACT_PAD"]
    )

    sizes = [x["size"] for x in cluster_infos]
    zmins = [x["zmin"] for x in cluster_infos]
    print(f"    --> 选中液滴团簇的平均尺寸: {np.mean(sizes):.1f} atoms")
    print(f"    --> 选中液滴团簇最低高度范围: {np.min(zmins):.3f} ~ {np.max(zmins):.3f} Å")

    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    rho_bulk = np.max(rho_s)
    level = cfg["CONTOUR_RATIO"] * rho_bulk
    print(f"    --> 平滑后最大密度: {rho_bulk:.6f}")
    print(f"    --> 等密度轮廓阈值: {level:.6f}")

    r_cont, z_cont = extract_main_contour(
        rho_s, r_cent, z_cent, level, z_surface,
        near_surface_pad=cfg["CONTOUR_NEAR_SURFACE_PAD"]
    )
    r_prof, z_prof = build_branch_profile(r_cont, z_cont, dz_bin=max(0.2, cfg["DZ"] * 0.5))

    print(f"    --> 成功提取液滴轮廓，轮廓最高点: {np.max(z_prof):.3f} Å")

    if cfg["FIT_METHOD"].lower() == "line":
        print(f">>> 正在执行直线拟合 (区间: {cfg['FIT_Z_LOW']} ~ {cfg['FIT_Z_HIGH']} Å)...")
        fit = fit_line_contact_angle(
            r_prof, z_prof, z_surface,
            fit_z_low=cfg["FIT_Z_LOW"],
            fit_z_high=cfg["FIT_Z_HIGH"]
        )
    else:
        print(f">>> 正在执行圆弧拟合 (区间: {cfg['FIT_Z_LOW']} ~ {cfg['FIT_Z_HIGH']} Å)...")
        fit = fit_circle_contact_angle(
            r_prof, z_prof, z_surface,
            fit_z_low=cfg["FIT_Z_LOW"],
            fit_z_high=cfg["FIT_Z_HIGH"]
        )

    return {
        "z_surface": z_surface,
        "rho_s": rho_s,
        "r_edges": r_edges,
        "z_edges": z_edges,
        "r_cont": r_cont, "z_cont": z_cont,
        "r_prof": r_prof, "z_prof": z_prof,
        "fit": fit
    }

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

    ax[0].plot(r_cont, z_cont, color="red", lw=cfg["LINE_WIDTH"], label=r"Isocontour")
    ax[0].axhline(z_surface, color="white", ls="--", lw=cfg["LINE_WIDTH"] * 0.8)
    ax[0].set_ylim(z_surface - 2.0, min(np.max(z_prof) + 8.0, z_edges[-1]))
    ax[0].set_xlabel(r"$r$ ($\mathrm{\AA}$)")
    ax[0].set_ylabel(r"$z$ ($\mathrm{\AA}$)")
    ax[0].legend(loc="upper right")
    apply_axis_style(ax[0])

    # ----- Right Panel: Fitting Profile -----
    ax[1].plot(r_prof, z_prof, "o", mec="none", mfc="dodgerblue", ms=4, alpha=0.75, label="Outer contour")

    fit_mask = (z_prof >= z_surface + fit["actual_z_low"]) & (z_prof <= z_surface + fit["actual_z_high"])
    ax[1].plot(r_prof[fit_mask], z_prof[fit_mask], "o", mec="firebrick", mfc="none", ms=5, mew=1.5, label="Fit window")

    ax[1].axhline(z_surface, color="black", ls="--", lw=1.5, alpha=0.7)

    theta = fit["theta"]

    if fit["type"] == "line":
        m, c = fit["m"], fit["c"]
        z_line_plot = np.array([z_surface - 2.0, z_surface + fit["actual_z_high"] + 5.0])
        r_line_plot = m * z_line_plot + c
        ax[1].plot(r_line_plot, z_line_plot, color="black", lw=cfg["LINE_WIDTH"],
                   label=fr"Fit line: $\theta={theta:.2f}^\circ$")
    else:
        R, xc, yc = fit["R"], fit["xc"], fit["yc"]
        z_start = z_surface - 2.0
        z_end = z_surface + fit["actual_z_high"] + 10.0
        zz = np.linspace(z_start, z_end, 300)
        mask = (R**2 - (zz - yc)**2) >= 0.0
        zz = zz[mask]
        rr = xc + np.sqrt(np.maximum(R**2 - (zz - yc)**2, 0.0))
        ax[1].plot(rr, zz, color="black", lw=cfg["LINE_WIDTH"],
                   label=fr"Fit arc: $\theta={theta:.2f}^\circ$")

    # tangent at intersection
    drdz = fit["drdz"]
    line_len = 15.0
    norm = np.sqrt(drdz**2 + 1.0)
    dr_step = (line_len / 2.0) * drdz / norm
    dz_step = (line_len / 2.0) * 1.0 / norm

    r_tangent = np.array([fit["r_int"] - dr_step, fit["r_int"] + dr_step])
    z_tangent = np.array([z_surface - dz_step, z_surface + dz_step])

    ax[1].plot(r_tangent, z_tangent, color="red", ls="-", lw=1.8, zorder=4)
    ax[1].plot([fit["r_int"]], [z_surface], "D", color="red", ms=6, zorder=5)

    ax[1].set_xlabel(r"$r$ ($\mathrm{\AA}$)")
    ax[1].set_ylabel(r"$z$ ($\mathrm{\AA}$)")
    ax[1].set_xlim(max(0.0, np.min(r_prof) - 1.0), np.max(r_prof) + 3.0)
    ax[1].set_ylim(z_surface - 2.0, np.max(z_prof) + 3.0)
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

    try:
        result = analyze_contact_angle(cfg)
    except Exception as e:
        print(f"\n[!!! 运行出错 !!!] 错误信息: {e}")
        return

    print("=" * 78)
    print(f"拟合结果 -> 接触角: {result['fit']['theta']:.2f} deg")
    print("=" * 78)

    fig, ax = plot_results(result, cfg)

    if cfg["SAVE_FIG"]:
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.png", dpi=cfg["FIG_DPI"])
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.pdf")
        print(f">>> 图像已保存至 {outdir.absolute()}")

    if cfg["SHOW_FIG"]:
        plt.show()
    else:
        plt.close(fig)

if __name__ == "__main__":
    main()