import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg
import math

# =========================================================
# 1. 文件路径
# =========================================================
LIQUID_ONLY_IMG = "D:/MDSimulations/ContactAngle_Measurement/linux_result/result_1.png"   # 黄色液滴图
FULL_SCENE_IMG  = "D:/MDSimulations/ContactAngle_Measurement/linux_result/result_2.png"   # 含基底原图（这里只用于显示检查）

# =========================================================
# 2. 可调参数
# =========================================================
MANUAL_BASELINE_Y = None
# 如果你想手动指定“平面基底线”的像素高度，比如 409，就改成：
# MANUAL_BASELINE_Y = 409
# 不指定就自动估计

CLOSE_K = 31          # 闭运算核大小：填平球粒之间缝隙
OPEN_K  = 21          # 开运算核大小：平滑轮廓
BOTTOM_EXCLUDE = 5    # 圆拟合时，剔除底部若干像素，避免底部粗糙影响

SHOW_FIG = True


# =========================================================
# 3. 读图
# =========================================================
def read_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"图像读取失败：{path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# =========================================================
# 4. 分割黄色液滴
# =========================================================
def segment_yellow_liquid(rgb):
    """
    针对你这张黄色液滴图做HSV阈值分割
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # OpenCV中 H 范围是 0~179
    # 你的黄色球基本都在 H≈30 附近
    mask = (
        (hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 40) &
        (hsv[:, :, 1] >= 40) &
        (hsv[:, :, 2] >= 80)
    ).astype(np.uint8)

    # 只保留最大连通域
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        raise RuntimeError("没有找到液滴区域，请检查阈值。")

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (labels == largest).astype(np.uint8)
    return mask


# =========================================================
# 5. 平滑液滴轮廓
# =========================================================
def smooth_mask(mask, close_k=31, open_k=21):
    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))

    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel2)

    # 再保留最大连通域
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (labels == largest).astype(np.uint8)
    return m


# =========================================================
# 6. 提取外轮廓
# =========================================================
def get_outer_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("没有找到外轮廓。")
    cnt = max(contours, key=cv2.contourArea)[:, 0, :]  # (N,2)
    return cnt


# =========================================================
# 7. 自动估计基底线
# =========================================================
def estimate_baseline_from_mask(cnt):
    """
    用液滴底部轮廓的中位数作为“表观平面基底线”
    比直接取最低点稳定
    """
    xs = cnt[:, 0]
    ys = cnt[:, 1]

    x_unique = np.arange(xs.min(), xs.max() + 1)
    y_bottom = np.full_like(x_unique, np.nan, dtype=float)

    for i, x in enumerate(x_unique):
        yy = ys[xs == x]
        if len(yy) > 0:
            y_bottom[i] = yy.max()

    baseline_y = float(np.nanmedian(y_bottom))
    return baseline_y, x_unique, y_bottom


# =========================================================
# 8. 最小二乘拟合圆
# =========================================================
def fit_circle_least_squares(points):
    """
    拟合：
    (x-xc)^2 + (y-yc)^2 = r^2
    """
    x = points[:, 0].astype(float)
    y = points[:, 1].astype(float)

    A = np.c_[2*x, 2*y, np.ones_like(x)]
    b = x*x + y*y

    xc, yc, c0 = linalg.lstsq(A, b)[0]
    r = math.sqrt(c0 + xc*xc + yc*yc)
    return xc, yc, r


# =========================================================
# 9. 由圆弧拟合结果计算接触角
# =========================================================
def contact_angle_from_circle(xc, yc, r, baseline_y):
    """
    图像坐标里 y 向下增大。
    表观接触角（通过液体一侧）可写成：
        theta = arccos(-(baseline_y - yc) / r)
    """
    c = baseline_y - yc
    ratio = -c / r
    ratio = np.clip(ratio, -1.0, 1.0)
    theta = math.degrees(math.acos(ratio))
    return theta


# =========================================================
# 10. 主程序
# =========================================================
def main():
    liquid_rgb = read_rgb(LIQUID_ONLY_IMG)
    full_rgb = read_rgb(FULL_SCENE_IMG)

    # (1) 分割黄色液滴
    mask = segment_yellow_liquid(liquid_rgb)

    # (2) 轮廓平滑
    mask_s = smooth_mask(mask, close_k=CLOSE_K, open_k=OPEN_K)

    # (3) 提取外轮廓
    cnt = get_outer_contour(mask_s)

    # (4) 基底线
    if MANUAL_BASELINE_Y is None:
        baseline_y, x_bottom, y_bottom = estimate_baseline_from_mask(cnt)
    else:
        baseline_y = float(MANUAL_BASELINE_Y)
        x_bottom, y_bottom = None, None

    # (5) 圆拟合：排除底部若干像素，避免底部原子粗糙影响
    fit_pts = cnt[cnt[:, 1] < baseline_y - BOTTOM_EXCLUDE]
    xc, yc, r = fit_circle_least_squares(fit_pts)

    # (6) 接触角
    theta = contact_angle_from_circle(xc, yc, r, baseline_y)

    print("=" * 60)
    print(f"自动/手动使用的基底线 baseline_y = {baseline_y:.2f} px")
    print(f"拟合圆心 = ({xc:.2f}, {yc:.2f})")
    print(f"拟合半径 = {r:.2f} px")
    print(f"表观固液接触角 = {theta:.2f}°")
    print("=" * 60)

    if SHOW_FIG:
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))

        ax[0].imshow(full_rgb)
        ax[0].set_title("原始含基底图")
        ax[0].axis("off")

        ax[1].imshow(liquid_rgb)
        ax[1].contour(mask_s, levels=[0.5], colors="cyan", linewidths=1.2)
        ax[1].axhline(baseline_y, color="lime", linestyle="--", linewidth=1.5)
        ax[1].set_title("液滴分割 + 基底线")
        ax[1].axis("off")

        ax[2].imshow(mask_s, cmap="gray")
        ax[2].plot(cnt[:, 0], cnt[:, 1], color="yellow", linewidth=1.0)
        ax[2].axhline(baseline_y, color="deepskyblue", linestyle="--", linewidth=1.5)

        # 画拟合圆
        t = np.linspace(0, 2*np.pi, 500)
        x_circle = xc + r * np.cos(t)
        y_circle = yc + r * np.sin(t)
        ax[2].plot(x_circle, y_circle, color="red", linewidth=2.0,
                   label=f"circle fit, theta={theta:.2f}°")

        ax[2].set_xlim(cnt[:, 0].min() - 30, cnt[:, 0].max() + 30)
        ax[2].set_ylim(cnt[:, 1].max() + 20, cnt[:, 1].min() - 20)
        ax[2].legend(loc="upper right")
        ax[2].set_title("圆弧拟合结果")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()