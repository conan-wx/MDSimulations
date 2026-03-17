import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
import math
from pathlib import Path

# =========================================================
# SCI-style contact angle measurement from atom coordinates
# =========================================================

# -----------------------------
# A. USER CONFIGURATION
# -----------------------------
CONFIG = {
    "TRJ_FILE": "droplet_meas_O.lammpstrj",
    "DATA_FILE": "final_fast_condense_meas045.data",

    "SUBSTRATE_TYPES": (1, 2),
    "SURFACE_TOP_FRACTION": 0.002,

    "FIT_METHOD": "line",    # "circle" 或 "line"

    "DR": 0.5,
    "DZ": 0.5,
    "R_MARGIN": 4.0,
    "Z_MARGIN": 4.0,

    "GAUSS_SIGMA_R": 2.0,
    "GAUSS_SIGMA_Z": 2.0,

    "CONTOUR_RATIO": 0.5,

    "FIT_Z_LOW": 3.0,   
    "FIT_Z_HIGH": 12.0, 

    "SHOW_FIG": True,
    "SAVE_FIG": True,
    "OUTPUT_DIR": "contact_angle_output_gemini",
    "FIG_DPI": 600,
    "FIG_BASENAME": "contact_angle_density_sci_final",

    "FONT_FAMILY": ["Times New Roman", "DejaVu Serif", "serif"], 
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
    z_list = []
    with open(data_file, "r", encoding="utf-8", errors="ignore") as f:
        in_atoms = False
        for line in f:
            s = line.strip()
            if not s: continue
            if s.startswith("Atoms"):
                in_atoms = True
                continue
            if in_atoms:
                if s.startswith(("Bonds", "Velocities", "Angles", "Dihedrals", "Impropers", "Masses")):
                    break
                parts = s.split()
                if len(parts) >= 5:
                    try:
                        t1, t2 = int(parts[1]), int(parts[2])
                        if t1 in substrate_types:   
                            z_list.append(float(parts[4]))
                        elif t2 in substrate_types: 
                            z_list.append(float(parts[6]))
                    except (ValueError, IndexError):
                        pass

    if not z_list:
        raise RuntimeError(f"未能找到符合类型 {substrate_types} 的基底原子，请检查 Data 文件。")
    return np.array(z_list, dtype=float)

def estimate_surface_plane(z_sub, top_fraction=0.002):
    q = 1.0 - top_fraction
    z_thr = np.quantile(z_sub, q)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr, z_top

def parse_box_from_lines(bounds_header, bound_lines):
    vals = [list(map(float, x.split())) for x in bound_lines]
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
        
        cx_key = "x" if "x" in col_index else "xs"
        cy_key = "y" if "y" in col_index else "ys"
        cz_key = "z" if "z" in col_index else "zs"
        
        x, y, z = data[:, col_index[cx_key]], data[:, col_index[cy_key]], data[:, col_index[cz_key]]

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
    
    # 【核心修正】使用中位数(Median)替代平均值(Mean)，免疫蒸汽原子的偏移干扰
    cx, cy = np.median(xu), np.median(yu)

    r = np.sqrt((xu - cx) ** 2 + (yu - cy) ** 2)
    return r, z

# -----------------------------
# E. DENSITY MAP + CONTOUR (Ray-Casting)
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
    
    safe_frames = max(1, len(frames))
    rho = H_sum / (safe_frames * vol)
    return rho, r_edges, z_edges, r_cent, z_cent

def build_droplet_profile_raycasting(rho_s, r_cent, z_cent, level, z_surface):
    """
    【核心修正】射线探测法提取轮廓。
    从液滴核心(r=0)向外辐射扫描，寻找密度第一次跌破level的边界点，避免包裹整个盒子。
    """
    r_prof, z_prof = [], []
    for j, z in enumerate(z_cent):
        if z < z_surface - 2.0: continue # 忽略基底以下的噪点
        
        rho_z = rho_s[:, j]
        
        # 如果当前高度的最大密度都达不到阈值，说明已经到达了液滴顶部
        if np.max(rho_z) < level:
            break
            
        # 寻找当前高度密度最大的位置（通常应该是靠近 r=0 的核心区）
        max_idx = np.argmax(rho_z)
        
        # 如果核心区偏离中心太远，说明是噪音，停止抓取
        if max_idx > len(r_cent) // 3:
            break
            
        # 从核心区开始向右（外）遍历，直到密度跌破 level
        idx = max_idx
        while idx < len(rho_z) and rho_z[idx] >= level:
            idx += 1
        
        # 如果顺利找到了边界点（而不是碰到了盒子边缘）
        if idx < len(rho_z):
            # 线性插值精确定位亚像素坐标
            r1, r2 = r_cent[idx-1], r_cent[idx]
            rho1, rho2 = rho_z[idx-1], rho_z[idx]
            r_val = r1 + (level - rho1) / (rho2 - rho1) * (r2 - r1)
            r_prof.append(r_val)
            z_prof.append(z)
        else:
            # 如果水体一直延伸到了模拟盒子边界，说明它是水膜而不是水滴
            pass

    if len(r_prof) < 3:
        raise RuntimeError("提取到的液滴轮廓点太少！原因可能是：\n"
                           "1. 这是平铺的水膜(Film)而不是液滴。\n"
                           "2. 你的 Contour 阈值设定太高或太低。\n"
                           "3. 液滴完全蒸发了。")
                           
    return np.array(r_prof), np.array(z_prof)


# -----------------------------
# F. ANGLE / FITTING (ADAPTIVE WINDOW)
# -----------------------------
def get_valid_fit_points(r_prof, z_prof, z_surface, fit_z_low, fit_z_high, min_points):
    z_min_cont = np.min(z_prof)
    z_max_cont = np.max(z_prof)
    
    start_z = max(z_surface + fit_z_low, z_min_cont)
    end_z = max(z_surface + fit_z_high, start_z + (fit_z_high - fit_z_low))
    end_z = min(end_z, z_surface + (z_max_cont - z_surface) * 0.9)
    
    if end_z <= start_z:
        end_z = start_z + max(5.0, (z_max_cont - z_min_cont) * 0.2)

    mask = (z_prof >= start_z) & (z_prof <= end_z)
    x, y = r_prof[mask], z_prof[mask]

    if len(x) < min_points or len(np.unique(y)) < min_points:
        sorted_indices = np.argsort(z_prof)
        valid_indices = sorted_indices[z_prof[sorted_indices] >= z_min_cont] 
        if len(valid_indices) < min_points:
            valid_indices = sorted_indices[:max(min_points, len(z_prof))]
        
        take_n = min(len(valid_indices), max(min_points + 3, 10))
        x = r_prof[valid_indices[:take_n]]
        y = z_prof[valid_indices[:take_n]]

    return x, y, start_z, end_z

def robust_contact_angle(drdz):
    cos_theta = -drdz / np.sqrt(drdz**2 + 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def fit_circle_2d(x, y):
    A = np.c_[2.0 * x, 2.0 * y, np.ones_like(x)]
    b = x**2 + y**2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, c0 = sol
    R = math.sqrt(max(0.0, c0 + xc**2 + yc**2))
    return xc, yc, R

def fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=20.0):
    x, y, start_z, end_z = get_valid_fit_points(r_prof, z_prof, z_surface, fit_z_low, fit_z_high, min_points=3)

    if len(x) < 3:
        raise RuntimeError("数据点不足，无法进行圆拟合！")

    xc, yc, R = fit_circle_2d(x, y)
    c = z_surface - yc
    radicand = max(0.0, R**2 - c**2)
    r_int = xc + math.sqrt(radicand)
    dx = r_int - xc
    
    drdz = (-c / dx) if abs(dx) > 1e-12 else (1e12 * np.sign(-c) if c != 0 else 1e12)
    theta = robust_contact_angle(drdz)

    return {"type": "circle", "theta": theta, "xc": xc, "yc": yc, "R": R, 
            "r_int": r_int, "drdz": drdz, "fit_r": x, "fit_z": y, 
            "actual_z_high": end_z - z_surface, "actual_z_low": start_z - z_surface}

def fit_line_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=12.0):
    x, y, start_z, end_z = get_valid_fit_points(r_prof, z_prof, z_surface, fit_z_low, fit_z_high, min_points=2)

    if len(np.unique(y)) < 2:
        raise RuntimeError("无法找到足够的数据点执行直线拟合。")

    res = linregress(y, x)
    m, c = res.slope, res.intercept

    r_int = m * z_surface + c
    drdz = m
    theta = robust_contact_angle(drdz)

    return {"type": "line", "theta": theta, "m": m, "c": c, "r_int": r_int, 
            "drdz": drdz, "fit_r": x, "fit_z": y, 
            "actual_z_high": end_z - z_surface, "actual_z_low": start_z - z_surface}

# -----------------------------
# G. ANALYSIS PIPELINE
# -----------------------------
def analyze_contact_angle(cfg):
    print(">>> 正在读取表面基底高度...")
    z_sub = read_substrate_z_from_data(cfg["DATA_FILE"], substrate_types=cfg["SUBSTRATE_TYPES"])
    z_surface, z_thr, z_top = estimate_surface_plane(z_sub, top_fraction=cfg["SURFACE_TOP_FRACTION"])
    print(f"    --> 基准表面 Z 高度为: {z_surface:.2f} A")

    print(">>> 正在读取轨迹文件并构建密度图...")
    frames = read_lammpstrj_frames(cfg["TRJ_FILE"])
    rho, r_edges, z_edges, r_cent, z_cent = build_density_map(
        frames, z_surface, dr=cfg["DR"], dz=cfg["DZ"],
        r_margin=cfg["R_MARGIN"], z_margin=cfg["Z_MARGIN"]
    )

    rho_s = gaussian_filter(rho, sigma=(cfg["GAUSS_SIGMA_R"], cfg["GAUSS_SIGMA_Z"]))

    # 取 99.9% 分位数作为体相密度，防止个别原子重叠引发的密度奇点
    rho_bulk = np.quantile(rho_s, 0.999) 
    level = cfg["CONTOUR_RATIO"] * rho_bulk
    print(f"    --> 体相最大密度: {rho_bulk:.4f}, 轮廓提取阈值: {level:.4f}")

    r_prof, z_prof = build_droplet_profile_raycasting(rho_s, r_cent, z_cent, level, z_surface)

    print(f"    --> 成功捕获有效液滴侧边轮廓 (高度: {np.min(z_prof):.2f} A ~ {np.max(z_prof):.2f} A)")
    
    if cfg["FIT_METHOD"].lower() == "line":
        print(f">>> 正在执行直线拟合...")
        fit = fit_line_contact_angle(r_prof, z_prof, z_surface, fit_z_low=cfg["FIT_Z_LOW"], fit_z_high=cfg["FIT_Z_HIGH"])
    else:
        print(f">>> 正在执行圆弧拟合...")
        fit = fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=cfg["FIT_Z_LOW"], fit_z_high=cfg["FIT_Z_HIGH"])

    print(f"    --> 实际生效拟合窗口 (相对基底): {fit['actual_z_low']:.2f} ~ {fit['actual_z_high']:.2f} A")

    return {"z_surface": z_surface, "rho_s": rho_s, "r_edges": r_edges, "z_edges": z_edges, 
            "r_prof": r_prof, "z_prof": z_prof, "fit": fit}

# -----------------------------
# H. FIGURE CREATION 
# -----------------------------
def apply_axis_style(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

def plot_results(result, cfg):
    z_surface = result["z_surface"]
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

    # 直接将 Ray-casting 提取的真实液滴边界画在密度图上，不再画奇奇怪怪的包围盒
    ax[0].plot(r_prof, z_prof, color="red", lw=cfg["LINE_WIDTH"], label=r"Extracted Interface")
    ax[0].axhline(z_surface, color="white", ls="--", lw=cfg["LINE_WIDTH"]*0.8)
    
    ax[0].set_ylim(z_surface - 5, min(np.max(z_prof) + 40, z_edges[-1]))
    ax[0].set_xlabel(r"$r$ ($\mathrm{\AA}$)")
    ax[0].set_ylabel(r"$z$ ($\mathrm{\AA}$)")
    ax[0].legend(loc="upper right")
    apply_axis_style(ax[0])

    # ----- Right Panel: Fitting Profile -----
    ax[1].plot(r_prof, z_prof, "o", mec="none", mfc="dodgerblue", ms=4, alpha=0.6, label="Interface contour")
    ax[1].plot(fit["fit_r"], fit["fit_z"], "o", mec="firebrick", mfc="none", ms=5, mew=1.5, label="Fit window")
    ax[1].axhline(z_surface, color="black", ls="--", lw=1.5, alpha=0.7)

    theta = fit["theta"]
    
    if fit["type"] == "line":
        m, c = fit["m"], fit["c"]
        z_line_plot = np.array([z_surface - 2.0, z_surface + fit["actual_z_high"] + 5.0])
        r_line_plot = m * z_line_plot + c
        ax[1].plot(r_line_plot, z_line_plot, color="black", lw=cfg["LINE_WIDTH"], label=fr"Fit line: $\theta={theta:.1f}^\circ$")
    else:
        R, xc, yc = fit["R"], fit["xc"], fit["yc"]
        z_start_plot = z_surface - 2.0
        z_end_plot = z_surface + fit["actual_z_high"] + 10.0
        zz = np.linspace(z_start_plot, z_end_plot, 300)
        valid_mask = (zz - yc)**2 <= R**2
        zz = zz[valid_mask]
        if len(zz) > 0:
            rr = xc + np.sqrt(R**2 - (zz - yc)**2)
            ax[1].plot(rr, zz, color="black", lw=cfg["LINE_WIDTH"], label=fr"Fit arc: $\theta={theta:.1f}^\circ$")
    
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
    
    r_min = np.min(r_prof) - 5 if len(r_prof) > 0 else 0
    r_max = np.max(r_prof) + 15 if len(r_prof) > 0 else r_edges[-1]
    z_min_plot = z_surface - 5
    z_max_plot = np.max(z_prof) + 10 if len(z_prof) > 0 else z_surface + 50
    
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

    try:
        result = analyze_contact_angle(cfg)
    except Exception as e:
        import traceback
        print(f"\n[!!! 运行出错 !!!] 错误信息: {e}")
        traceback.print_exc()
        return
    
    print("=" * 78)
    print(f"拟合结果 -> 接触角: {result['fit']['theta']:.2f} deg")
    print("=" * 78)
    
    fig, ax = plot_results(result, cfg)

    if cfg["SAVE_FIG"]:
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.png", dpi=cfg["FIG_DPI"])
        fig.savefig(outdir / f"{cfg['FIG_BASENAME']}.pdf")
        print(f">>> 图像已保存至 {outdir.absolute()}")
    
    if cfg["SHOW_FIG"]: plt.show()
    else: plt.close(fig)

if __name__ == "__main__":
    main()