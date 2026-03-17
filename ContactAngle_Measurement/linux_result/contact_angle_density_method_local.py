import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import measure
import math

# =========================================================
# 0. 用户参数
# =========================================================
TRJ_FILE  = r"D:/MDSimulations/ContactAngle_Measurement/linux_result/droplet_bottom_Ow.lammpstrj"
DATA_FILE = r"D:/MDSimulations/ContactAngle_Measurement/linux_result/final_fast_condense_meas.data"

SUBSTRATE_TYPES = (1, 2)   # SiO2 基底原子类型
FIT_SIDE = "right"         # 当前只做右侧轮廓；如以后扩展左侧，可改逻辑

# ---- 表面参考面 z_surface 的定义 ----
SURFACE_TOP_FRACTION = 0.002
# 取最上面 0.2% 的基底原子，求平均作为表面参考面

# ---- 密度场参数 ----
DR = 0.5
DZ = 0.5
R_MARGIN = 4.0
Z_MARGIN = 4.0

GAUSS_SIGMA_R = 2.0
GAUSS_SIGMA_Z = 2.0

# ---- 等密度轮廓参数 ----
BULK_R_MIN = 2.0
BULK_Z_EXCLUDE = 4.0
BULK_QUANTILE = 0.95
CONTOUR_RATIO = 0.5

# ---- 接触角拟合参数 ----
FIT_METHOD = "circle"      # "circle" 或 "line"
FIT_Z_LOW  = 3.0
FIT_Z_HIGH = 20.0

SHOW_FIG = True


# =========================================================
# 1. 读取 data 文件中的基底原子 z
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
        raise RuntimeError("在 data 文件中没有找到 'Atoms' 段。")

    z_list = []
    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        if s.startswith("Bonds") or s.startswith("Velocities") or s.startswith("Angles"):
            break

        parts = s.split()
        if len(parts) < 7:
            continue

        atom_type = int(parts[2])
        if atom_type in substrate_types:
            z = float(parts[6])
            z_list.append(z)

    if len(z_list) == 0:
        raise RuntimeError("没有在 data 文件中读到基底原子 z 坐标。")

    return np.array(z_list, dtype=float)


def estimate_surface_plane(z_sub, top_fraction=0.002):
    q = 1.0 - top_fraction
    z_thr = np.quantile(z_sub, q)
    z_top = z_sub[z_sub >= z_thr]
    z_surface = np.mean(z_top)
    return z_surface, z_thr, z_top


# =========================================================
# 2. 读取 lammpstrj
# =========================================================
def parse_box_from_lines(bounds_header, bound_lines):
    header = bounds_header.strip()
    vals = [list(map(float, x.split())) for x in bound_lines]

    if "abc origin" in header:
        a = np.array(vals[0][:3], dtype=float)
        b = np.array(vals[1][:3], dtype=float)
        c = np.array(vals[2][:3], dtype=float)
        Lx = np.linalg.norm(a)
        Ly = np.linalg.norm(b)
        Lz = np.linalg.norm(c)
        return Lx, Ly, Lz
    else:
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

        if not lines[i + 2].startswith("ITEM: NUMBER OF ATOMS"):
            raise RuntimeError("lammpstrj 格式异常：缺少 NUMBER OF ATOMS。")
        natoms = int(lines[i + 3].strip())

        if not lines[i + 4].startswith("ITEM: BOX BOUNDS"):
            raise RuntimeError("lammpstrj 格式异常：缺少 BOX BOUNDS。")
        bounds_header = lines[i + 4]
        bound_lines = lines[i + 5:i + 8]
        Lx, Ly, Lz = parse_box_from_lines(bounds_header, bound_lines)

        atoms_header = lines[i + 8].strip()
        if not atoms_header.startswith("ITEM: ATOMS"):
            raise RuntimeError("lammpstrj 格式异常：缺少 ATOMS 段。")

        cols = atoms_header.replace("ITEM: ATOMS", "").strip().split()
        col_index = {c: j for j, c in enumerate(cols)}

        need_cols = ["x", "y", "z"]
        for c in need_cols:
            if c not in col_index:
                raise RuntimeError(f"ATOMS 列中缺少 {c}。当前列：{cols}")

        atom_lines = lines[i + 9:i + 9 + natoms]
        data = np.array([[float(x) for x in ln.split()] for ln in atom_lines], dtype=float)

        x = data[:, col_index["x"]]
        y = data[:, col_index["y"]]
        z = data[:, col_index["z"]]

        frames.append({
            "timestep": timestep,
            "Lx": Lx, "Ly": Ly, "Lz": Lz,
            "x": x, "y": y, "z": z
        })

        i = i + 9 + natoms

    if len(frames) == 0:
        raise RuntimeError("没有从 lammpstrj 中读到任何帧。")

    return frames


# =========================================================
# 3. 周期边界处理 + 轴对称化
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


# =========================================================
# 4. 建立二维轴对称密度场 rho(r, z)
# =========================================================
def build_density_map(frames, z_surface, dr=0.5, dz=0.5, r_margin=4.0, z_margin=4.0):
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

    # annulus volume = 2*pi*r*dr*dz
    vol = (2.0 * np.pi * r_cent[:, None] * dr * dz)
    vol[0, :] = np.pi * (dr ** 2) * dz

    rho = H_sum / (len(frames) * vol)
    return rho, r_edges, z_edges, r_cent, z_cent


# =========================================================
# 5. 提取等密度轮廓
# =========================================================
def extract_main_contour(rho_s, r_cent, z_cent, level):
    contours = measure.find_contours(rho_s.T, level=level)
    if len(contours) == 0:
        raise RuntimeError("没有找到等密度轮廓，请检查 CONTOUR_RATIO 或平滑参数。")

    cont = max(contours, key=lambda c: c.shape[0])

    zi = cont[:, 0]
    ri = cont[:, 1]

    r_cont = np.interp(ri, np.arange(len(r_cent)), r_cent)
    z_cont = np.interp(zi, np.arange(len(z_cent)), z_cent)
    return r_cont, z_cont


def build_right_branch_profile(r_cont, z_cont):
    """
    从闭合轮廓中提取右半支：
    对每个 z，取最大的 r
    """
    mask = r_cont > np.quantile(r_cont, 0.60)
    r1 = r_cont[mask]
    z1 = z_cont[mask]

    z_round = np.round(z1, 2)
    prof = []
    for zv in np.unique(z_round):
        rr = r1[z_round == zv]
        prof.append((rr.max(), zv))
    prof = np.array(prof, dtype=float)
    prof = prof[np.argsort(prof[:, 1])]

    return prof[:, 0], prof[:, 1]


# =========================================================
# 6. 角度定义修正
# =========================================================
def acute_alpha_from_drdz(drdz):
    """
    dr/dz 已知时，先转成 dz/dr = 1/(dr/dz)
    alpha 定义为：切线与基底(水平线)的锐角，范围 0~90°
    """
    eps = 1e-12
    if abs(drdz) < eps:
        # dr/dz ~ 0 => 切线近似竖直 => alpha ~ 90
        return 90.0

    dzdr = 1.0 / drdz
    alpha = np.degrees(np.arctan(abs(dzdr)))
    return alpha


def standard_contact_angle_from_alpha(alpha, side="right"):
    """
    标准固液接触角 θ：穿过液体一侧测量
    对右侧轮廓：
        θ = 180 - α
    对左侧轮廓：
        θ = α
    """
    side = side.lower()
    if side == "right":
        return 180.0 - alpha
    elif side == "left":
        return alpha
    else:
        raise ValueError("side 只能是 'left' 或 'right'")


# =========================================================
# 7. line fit / circle fit
# =========================================================
def fit_line_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=12.0, side="right"):
    mask = (z_prof >= z_surface + fit_z_low) & (z_prof <= z_surface + fit_z_high)
    pts_r = r_prof[mask]
    pts_z = z_prof[mask]

    if len(pts_r) < 5:
        raise RuntimeError("近壁拟合点太少，无法做 line fit。请调大 FIT_Z_HIGH 或调小平滑。")

    # 拟合 r = a*z + b
    a, b = np.polyfit(pts_z, pts_r, 1)

    alpha = acute_alpha_from_drdz(a)
    theta = standard_contact_angle_from_alpha(alpha, side=side)

    return theta, alpha, a, b, pts_r, pts_z


def fit_circle_2d(x, y):
    A = np.c_[2.0 * x, 2.0 * y, np.ones_like(x)]
    b = x**2 + y**2
    xc, yc, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    R = math.sqrt(c0 + xc**2 + yc**2)
    return xc, yc, R


def fit_circle_contact_angle(r_prof, z_prof, z_surface, fit_z_low=3.0, fit_z_high=12.0, side="right"):
    mask = (z_prof >= z_surface + fit_z_low) & (z_prof <= z_surface + fit_z_high)
    x = r_prof[mask]
    y = z_prof[mask]

    if len(x) < 5:
        raise RuntimeError("界面拟合点太少，无法做 circle fit。请调大 FIT_Z_HIGH 或调小平滑。")

    xc, yc, R = fit_circle_2d(x, y)

    c = z_surface - yc
    if abs(c) >= R:
        raise RuntimeError("拟合圆与 z_surface 无交点。请检查表面参考面或拟合区间。")

    if side.lower() == "right":
        r_int = xc + math.sqrt(R**2 - c**2)
    else:
        r_int = xc - math.sqrt(R**2 - c**2)

    # dr/dz = -(z - yc)/(r - xc)
    drdz = -(z_surface - yc) / (r_int - xc)

    alpha = acute_alpha_from_drdz(drdz)
    theta = standard_contact_angle_from_alpha(alpha, side=side)

    return theta, alpha, xc, yc, R, r_int, drdz, x, y


# =========================================================
# 8. 主程序
# =========================================================
def main():
    # ---- 表面参考面 ----
    z_sub = read_substrate_z_from_data(DATA_FILE, substrate_types=SUBSTRATE_TYPES)
    z_surface, z_thr, z_top = estimate_surface_plane(z_sub, top_fraction=SURFACE_TOP_FRACTION)

    print("=" * 72)
    print(f"基底原子数 = {len(z_sub)}")
    print(f"基底 z_max = {z_sub.max():.4f} Å")
    print(f"用于定义表面参考面的阈值 z_thr = {z_thr:.4f} Å")
    print(f"表面参考面 z_surface = {z_surface:.4f} Å")
    print("=" * 72)

    # ---- 轨迹 ----
    frames = read_lammpstrj_frames(TRJ_FILE)
    print(f"读取到轨迹帧数 = {len(frames)}")
    print(f"第一帧 timestep = {frames[0]['timestep']}")
    print(f"第一帧盒子尺寸 = ({frames[0]['Lx']:.3f}, {frames[0]['Ly']:.3f}, {frames[0]['Lz']:.3f}) Å")
    print("=" * 72)

    # ---- 密度场 ----
    rho, r_edges, z_edges, r_cent, z_cent = build_density_map(
        frames, z_surface, dr=DR, dz=DZ, r_margin=R_MARGIN, z_margin=Z_MARGIN
    )

    rho_s = gaussian_filter(rho, sigma=(GAUSS_SIGMA_R, GAUSS_SIGMA_Z))

    R_grid, Z_grid = np.meshgrid(r_cent, z_cent, indexing="ij")
    bulk_mask = (R_grid >= BULK_R_MIN) & (Z_grid >= z_surface + BULK_Z_EXCLUDE)

    rho_candidates = rho_s[bulk_mask]
    rho_candidates = rho_candidates[rho_candidates > 0]

    if len(rho_candidates) == 0:
        raise RuntimeError("没有可用于估计 bulk density 的区域，请检查参数。")

    rho_bulk = np.quantile(rho_candidates, BULK_QUANTILE)
    level = CONTOUR_RATIO * rho_bulk

    print(f"rho_bulk = {rho_bulk:.6f} Å^-3")
    print(f"等密度轮廓 level = {level:.6f} Å^-3 = {CONTOUR_RATIO:.2f} * rho_bulk")
    print("=" * 72)

    # ---- 轮廓 ----
    r_cont, z_cont = extract_main_contour(rho_s, r_cent, z_cent, level=level)
    r_prof, z_prof = build_right_branch_profile(r_cont, z_cont)

    # ---- 接触角 ----
    if FIT_METHOD.lower() == "line":
        theta, alpha, a, b, pts_r, pts_z = fit_line_contact_angle(
            r_prof, z_prof, z_surface,
            fit_z_low=FIT_Z_LOW, fit_z_high=FIT_Z_HIGH, side=FIT_SIDE
        )
        print(f"Line fit:")
        print(f"  dr/dz = {a:.6f}")
        print(f"  alpha (切线与基底锐角) = {alpha:.2f} deg")
        print(f"  theta (标准固液接触角, 穿过液体侧) = {theta:.2f} deg")
        print(f"  line: r = {a:.6f} * z + {b:.6f}")

    elif FIT_METHOD.lower() == "circle":
        theta, alpha, xc, yc, R, r_int, drdz, pts_r, pts_z = fit_circle_contact_angle(
            r_prof, z_prof, z_surface,
            fit_z_low=FIT_Z_LOW, fit_z_high=FIT_Z_HIGH, side=FIT_SIDE
        )
        print(f"Circle fit:")
        print(f"  dr/dz at contact = {drdz:.6f}")
        print(f"  alpha (切线与基底锐角) = {alpha:.2f} deg")
        print(f"  theta (标准固液接触角, 穿过液体侧) = {theta:.2f} deg")
        print(f"  circle center = ({xc:.4f}, {yc:.4f}), R = {R:.4f} Å")
        print(f"  circle 与 z_surface 的交点 r_int = {r_int:.4f} Å")

    else:
        raise ValueError("FIT_METHOD 只能是 'line' 或 'circle'。")

    print("=" * 72)

    # ---- 作图 ----
    if SHOW_FIG:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))

        # 左图：密度图 + 等密度轮廓
        im = ax[0].imshow(
            rho_s.T,
            origin="lower",
            aspect="auto",
            extent=[r_edges[0], r_edges[-1], z_edges[0], z_edges[-1]],
            cmap="viridis"
        )
        plt.colorbar(im, ax=ax[0], label=r"number density of Ow ($\AA^{-3}$)")
        ax[0].plot(r_cont, z_cont, color="red", lw=2.0, label="0.5 rho_bulk contour")
        ax[0].axhline(z_surface, color="white", ls="--", lw=1.5, label=f"z_surface={z_surface:.2f} Å")
        ax[0].set_xlabel("r (Å)")
        ax[0].set_ylabel("z (Å)")
        ax[0].set_title("Axisymmetric density map")
        ax[0].legend(loc="upper right")

        # 右图：轮廓与拟合
        ax[1].plot(r_cont, z_cont, ".", ms=2, color="dodgerblue", alpha=0.6, label="main contour")
        ax[1].plot(r_prof, z_prof, "-", color="orange", lw=2.0, label="right branch profile")
        ax[1].axhline(z_surface, color="black", ls="--", lw=1.5)

        fit_mask = (z_prof >= z_surface + FIT_Z_LOW) & (z_prof <= z_surface + FIT_Z_HIGH)
        ax[1].plot(r_prof[fit_mask], z_prof[fit_mask], "ro", ms=4, label="fit window")

        if FIT_METHOD.lower() == "line":
            zz = np.linspace(z_surface, z_surface + FIT_Z_HIGH + 2.0, 200)
            rr = a * zz + b
            ax[1].plot(rr, zz, "k-", lw=2.0,
                       label=f"line fit\nalpha={alpha:.2f}°, theta={theta:.2f}°")
        else:
            tt = np.linspace(0, 2*np.pi, 600)
            rr = xc + R * np.cos(tt)
            zz = yc + R * np.sin(tt)
            ax[1].plot(rr, zz, "k-", lw=2.0,
                       label=f"circle fit\nalpha={alpha:.2f}°, theta={theta:.2f}°")
            ax[1].plot([r_int], [z_surface], "ks", ms=5)

        ax[1].set_xlabel("r (Å)")
        ax[1].set_ylabel("z (Å)")
        ax[1].set_title("Contour fitting in (r, z)")
        ax[1].legend(loc="best")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()