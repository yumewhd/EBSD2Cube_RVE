# -*- coding: utf-8 -*-
"""
EBSD 数据处理核心 (立方晶系 m-3m)
- 读取 Oxford .ctf / EDAX-TSL .ang / 通用 .csv(.txt)
- 四元数 / 欧拉角 (Bunge ZXZ, g: 样品坐标 -> 晶体坐标) 互换
- 邻域取向差、晶界 (HAGB / LAGB) 掩码
- IPF 着色、IPF 图例
- 区域晶粒分割、晶粒平均取向、等效圆直径
- 极图 (立体投影)
"""
import math
import os

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ----------------------------------------------------------------------------
# 四元数工具 (q = [w, x, y, z], 表示主动旋转)
# ----------------------------------------------------------------------------
_r = math.sqrt(0.5)
CUBIC_SYM = np.array([
    [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
    [_r, _r, 0, 0], [_r, -_r, 0, 0], [_r, 0, _r, 0], [_r, 0, -_r, 0], [_r, 0, 0, _r], [_r, 0, 0, -_r],
    [0, _r, _r, 0], [0, _r, -_r, 0], [0, _r, 0, _r], [0, _r, 0, -_r], [0, 0, _r, _r], [0, 0, _r, -_r],
    [.5, .5, .5, .5], [.5, -.5, -.5, -.5], [.5, .5, -.5, .5], [.5, -.5, .5, -.5],
    [.5, .5, .5, -.5], [.5, -.5, -.5, .5], [.5, -.5, .5, .5], [.5, .5, -.5, -.5],
], dtype=np.float64)
# scalar(s * d) = s0*d0 - sv.dv  ->  d @ _SYM_SCALAR.T
_SYM_SCALAR = np.concatenate([CUBIC_SYM[:, :1], -CUBIC_SYM[:, 1:]], axis=1)


def qmul(a, b):
    a0, a1, a2, a3 = np.moveaxis(a, -1, 0)
    b0, b1, b2, b3 = np.moveaxis(b, -1, 0)
    return np.stack([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ], axis=-1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def euler2quat(eul):
    """Bunge 欧拉角 (弧度, [...,3]) -> 四元数, 其主动旋转矩阵 = g (样品->晶体)."""
    eul = np.asarray(eul, dtype=np.float64)
    p1, P, p2 = eul[..., 0], eul[..., 1], eul[..., 2]
    z = np.zeros_like(p1)

    def qz(t):
        return np.stack([np.cos(t / 2), z, z, np.sin(t / 2)], -1)

    def qx(t):
        return np.stack([np.cos(t / 2), np.sin(t / 2), z, z], -1)

    q = qmul(qmul(qz(-p2), qx(-P)), qz(-p1))
    return q


def quat2mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def euler2mat(eul):
    """Bunge 欧拉角 (弧度) -> g 矩阵 (样品 -> 晶体)."""
    eul = np.asarray(eul, dtype=np.float64)
    p1, P, p2 = eul[..., 0], eul[..., 1], eul[..., 2]
    c1, s1, c, s, c2, s2 = np.cos(p1), np.sin(p1), np.cos(P), np.sin(P), np.cos(p2), np.sin(p2)
    return np.stack([
        np.stack([c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s], -1),
        np.stack([-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s], -1),
        np.stack([s1 * s, -c1 * s, c], -1),
    ], -2)


def mat2euler(g):
    g = np.asarray(g)
    P = np.arccos(np.clip(g[..., 2, 2], -1, 1))
    small = np.abs(np.sin(P)) < 1e-8
    p1 = np.where(small, np.arctan2(g[..., 0, 1], g[..., 0, 0]), np.arctan2(g[..., 2, 0], -g[..., 2, 1]))
    p2 = np.where(small, 0.0, np.arctan2(g[..., 0, 2], g[..., 1, 2]))
    return np.stack([np.mod(p1, 2 * np.pi), P, np.mod(p2, 2 * np.pi)], -1)


def quat2euler(q):
    return mat2euler(quat2mat(q))


def random_quats(n, rng):
    """SO(3) 均匀随机四元数 (Shoemake)."""
    u1, u2, u3 = rng.random(n), rng.random(n), rng.random(n)
    return np.stack([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                     np.sqrt(u1) * np.sin(2 * np.pi * u3), np.sqrt(u1) * np.cos(2 * np.pi * u3)], -1)


def misorientation_deg(qa, qb, chunk=400000):
    """两组四元数之间的最小取向差 (立方对称), 单位度."""
    qa = qa.reshape(-1, 4)
    qb = qb.reshape(-1, 4)
    out = np.empty(len(qa))
    for k in range(0, len(qa), chunk):
        d = qmul(qa[k:k + chunk], qconj(qb[k:k + chunk]))
        w = np.abs(d @ _SYM_SCALAR.T).max(-1)
        out[k:k + chunk] = 2 * np.degrees(np.arccos(np.clip(w, 0, 1)))
    return out


# ----------------------------------------------------------------------------
# IPF 着色
# ----------------------------------------------------------------------------
def ipf_color_from_crystal_dirs(h):
    """h: [...,3] 晶体坐标方向 -> RGB (标准三角形 001-101-111)."""
    h = np.abs(h)
    h = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
    h = np.sort(h, axis=-1)          # a <= b <= c
    a, b, c = h[..., 0], h[..., 1], h[..., 2]
    rgb = np.stack([c - b, b - a, a], -1)
    rgb = rgb / np.maximum(rgb.max(-1, keepdims=True), 1e-12)
    return np.sqrt(np.clip(rgb, 0, 1))


def ipf_colors(q, direction="Z"):
    v = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[direction]
    g = quat2mat(q)
    h = g @ np.array(v, dtype=float)
    return ipf_color_from_crystal_dirs(h)


def ipf_legend_image(n=300):
    """返回 IPF 图例 (RGBA 图像, extent)."""
    xmax = math.sqrt(2) - 1          # 立体投影下 [101] 的位置
    X, Y = np.meshgrid(np.linspace(0, 0.42, n), np.linspace(0, 0.38, n))
    den = 1 + X ** 2 + Y ** 2
    v = np.stack([2 * X / den, 2 * Y / den, (1 - X ** 2 - Y ** 2) / den], -1)
    inside = (v[..., 2] >= v[..., 0] - 1e-9) & (v[..., 0] >= v[..., 1] - 1e-9) & (v[..., 1] >= 0)
    rgb = ipf_color_from_crystal_dirs(v)
    rgba = np.concatenate([rgb, inside[..., None].astype(float)], -1)
    return rgba, [0, 0.42, 0, 0.38], xmax


# ----------------------------------------------------------------------------
# 数据结构 & 读取
# ----------------------------------------------------------------------------
class EBSDMap:
    def __init__(self, euler_rad, bc, indexed, xstep, ystep, name=""):
        self.euler = euler_rad               # (ny, nx, 3)
        self.bc = bc                         # (ny, nx)
        self.indexed = indexed               # (ny, nx) bool
        self.xstep, self.ystep = float(xstep), float(ystep)
        self.ny, self.nx = indexed.shape
        self.name = name
        e = np.where(indexed[..., None], euler_rad, 0.0)
        self.quat = euler2quat(e)
        self.mis_h = None
        self.mis_v = None

    @property
    def width(self):
        return self.nx * self.xstep

    @property
    def height(self):
        return self.ny * self.ystep

    def compute_neighbor_misorientation(self, progress=None):
        q = self.quat
        if progress:
            progress(30, "计算水平邻域取向差 ...")
        mh = misorientation_deg(q[:, :-1], q[:, 1:]).reshape(self.ny, self.nx - 1)
        if progress:
            progress(65, "计算竖直邻域取向差 ...")
        mv = misorientation_deg(q[:-1, :], q[1:, :]).reshape(self.ny - 1, self.nx)
        ok_h = self.indexed[:, :-1] & self.indexed[:, 1:]
        ok_v = self.indexed[:-1, :] & self.indexed[1:, :]
        self.mis_h = np.where(ok_h, mh, np.nan)
        self.mis_v = np.where(ok_v, mv, np.nan)

    def bc_norm(self):
        b = self.bc.astype(float)
        good = np.isfinite(b)
        if not good.any():
            return np.ones_like(b)
        lo, hi = np.percentile(b[good], [1, 99])
        return np.clip((b - lo) / max(hi - lo, 1e-12), 0, 1)


def _assemble_grid(x, y, eul, bc, indexed, xstep=None, ystep=None, name=""):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if xstep is None or xstep <= 0:
        ux = np.unique(np.round(x, 6))
        xstep = np.median(np.diff(ux)) if len(ux) > 1 else 1.0
    if ystep is None or ystep <= 0:
        uy = np.unique(np.round(y, 6))
        ystep = np.median(np.diff(uy)) if len(uy) > 1 else 1.0
    ix = np.rint((x - x.min()) / xstep).astype(int)
    iy = np.rint((y - y.min()) / ystep).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    E = np.zeros((ny, nx, 3))
    B = np.full((ny, nx), np.nan)
    I = np.zeros((ny, nx), bool)
    E[iy, ix] = eul
    B[iy, ix] = bc
    I[iy, ix] = indexed
    return EBSDMap(E, B, I, xstep, ystep, name)


def read_ctf(path):
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    hdr = {}
    start = None
    for k, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("Phase\tX\tY") or s.replace(" ", "").startswith("Phase\tX"):
            start = k
            break
        parts = s.split("\t")
        if len(parts) >= 2:
            hdr[parts[0].strip()] = parts[1].strip()
    if start is None:
        raise ValueError("未找到 CTF 数据表头 (Phase X Y ...)")
    df = pd.read_csv(path, sep="\t", skiprows=start, engine="c")
    df.columns = [c.strip() for c in df.columns]
    eul = df[["Euler1", "Euler2", "Euler3"]].to_numpy(float)
    bc = df["BC"].to_numpy(float) if "BC" in df else np.ones(len(df))
    indexed = df["Phase"].to_numpy() > 0
    xs = float(hdr.get("XStep", 0) or 0)
    ys = float(hdr.get("YStep", 0) or 0)
    return df["X"].to_numpy(float), df["Y"].to_numpy(float), eul, bc, indexed, xs, ys, "deg"


def read_ang(path):
    hdr = {}
    nhead = 0
    with open(path, "r", errors="ignore") as f:
        for ln in f:
            if not ln.startswith("#"):
                break
            nhead += 1
            s = ln[1:].strip()
            if ":" in s:
                k, v = s.split(":", 1)
                hdr[k.strip().upper()] = v.strip()
    if "HEXGRID" in hdr.get("GRID", "").upper():
        raise ValueError("暂不支持六角网格 (HexGrid) 的 .ang 文件, 请先在 OIM 中转换为方形网格")
    data = pd.read_csv(path, sep=r"\s+", skiprows=nhead, header=None, engine="c").to_numpy(float)
    eul = data[:, 0:3]
    x, y = data[:, 3], data[:, 4]
    iq = data[:, 5]
    ci = data[:, 6] if data.shape[1] > 6 else np.ones(len(data))
    bad = (np.abs(eul) > 12).any(1)         # 未标定点常为 4*pi
    indexed = (ci >= 0) & ~bad
    xs = float(hdr.get("XSTEP", 0) or 0)
    ys = float(hdr.get("YSTEP", 0) or 0)
    return x, y, eul, iq, indexed, xs, ys, "rad"


def read_csv_generic(path):
    sep = None
    df = pd.read_csv(path, sep=sep, engine="python")
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names, required=True):
        for n in names:
            if n in cols:
                return df[cols[n]].to_numpy(float)
        if required:
            raise ValueError(f"CSV 中缺少列: {names}")
        return None

    x = pick("x")
    y = pick("y")
    e1 = pick("phi1", "euler1", "e1")
    e2 = pick("phi", "euler2", "e2", "big_phi")
    e3 = pick("phi2", "euler3", "e3")
    bc = pick("bc", "iq", "band contrast", required=False)
    ph = pick("phase", required=False)
    if bc is None:
        bc = np.ones(len(x))
    indexed = ph > 0 if ph is not None else np.ones(len(x), bool)
    eul = np.stack([e1, e2, e3], 1)
    unit = "rad" if np.nanmax(np.abs(eul)) <= 2 * np.pi + 0.01 else "deg"
    return x, y, eul, bc, indexed, 0, 0, unit


def load_ebsd(path, unit="auto", progress=None):
    ext = os.path.splitext(path)[1].lower()
    if progress:
        progress(5, "读取文件 ...")
    if ext == ".ctf":
        x, y, eul, bc, ind, xs, ys, u0 = read_ctf(path)
    elif ext == ".ang":
        x, y, eul, bc, ind, xs, ys, u0 = read_ang(path)
    else:
        x, y, eul, bc, ind, xs, ys, u0 = read_csv_generic(path)
    u = u0 if unit == "auto" else unit
    if u == "deg":
        eul = np.radians(eul)
    if progress:
        progress(20, "组装网格 ...")
    m = _assemble_grid(x, y, eul, bc, ind, xs, ys, os.path.basename(path))
    m.compute_neighbor_misorientation(progress)
    if progress:
        progress(100, "完成")
    return m


# ----------------------------------------------------------------------------
# 显示: BC + IPF + GB
# ----------------------------------------------------------------------------
def gb_masks(mis_h, mis_v, shape, lagb=2.0, hagb=15.0):
    ny, nx = shape
    H = np.zeros(shape, bool)
    L = np.zeros(shape, bool)
    mh = np.nan_to_num(mis_h, nan=0.0)
    mv = np.nan_to_num(mis_v, nan=0.0)
    hh, hv = mh >= hagb, mv >= hagb
    lh, lv = (mh >= lagb) & ~hh, (mv >= lagb) & ~hv
    H[:, :-1] |= hh
    H[:-1, :] |= hv
    L[:, :-1] |= lh
    L[:-1, :] |= lv
    return H, L & ~H


def composite_image(m, sl=None, show_bc=True, show_ipf=True, show_gb=True,
                    ipf_dir="Z", lagb=2.0, hagb=15.0):
    """返回 (ny, nx, 3) RGB 图像. sl = (i0, i1, j0, j1) 子区域."""
    if sl is None:
        sl = (0, m.ny, 0, m.nx)
    i0, i1, j0, j1 = sl
    q = m.quat[i0:i1, j0:j1]
    ind = m.indexed[i0:i1, j0:j1]
    bcn = m.bc_norm()[i0:i1, j0:j1]
    bcn = np.nan_to_num(bcn, nan=0.0)
    if show_ipf:
        img = ipf_colors(q, ipf_dir)
        img[~ind] = 0.0
        if show_bc:
            img = img * (0.25 + 0.75 * bcn[..., None])
    elif show_bc:
        img = np.repeat(bcn[..., None], 3, -1)
    else:
        img = np.ones(q.shape[:2] + (3,))
        img[~ind] = 0.0
    if show_gb and m.mis_h is not None:
        mh = m.mis_h[i0:i1, j0:j1 - 1] if j1 - j0 > 1 else np.zeros((i1 - i0, 0))
        mv = m.mis_v[i0:i1 - 1, j0:j1] if i1 - i0 > 1 else np.zeros((0, j1 - j0))
        H, L = gb_masks(mh, mv, (i1 - i0, j1 - j0), lagb, hagb)
        img[L] = [0.75, 0.75, 0.75] if not show_ipf else [1.0, 1.0, 1.0]
        img[H] = [0.0, 0.0, 0.0]
    return np.clip(img, 0, 1)


# ----------------------------------------------------------------------------
# 区域晶粒分割 & 统计
# ----------------------------------------------------------------------------
class RegionResult:
    pass


def segment_region(m, sl, thr=15.0, min_px=5, exclude_edge=False, chunk=200000):
    i0, i1, j0, j1 = sl
    q = m.quat[i0:i1, j0:j1]
    ind = m.indexed[i0:i1, j0:j1]
    ny, nx = ind.shape
    N = ny * nx
    idx = np.arange(N).reshape(ny, nx)
    rows, cols = [], []
    if nx > 1:
        mh = m.mis_h[i0:i1, j0:j1 - 1]
        ok = np.nan_to_num(mh, nan=999) < thr
        rows.append(idx[:, :-1][ok]); cols.append(idx[:, 1:][ok])
    if ny > 1:
        mv = m.mis_v[i0:i1 - 1, j0:j1]
        ok = np.nan_to_num(mv, nan=999) < thr
        rows.append(idx[:-1, :][ok]); cols.append(idx[1:, :][ok])
    r = np.concatenate(rows) if rows else np.zeros(0, int)
    c = np.concatenate(cols) if cols else np.zeros(0, int)
    G = coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    _, lab = connected_components(G, directed=False)
    lab = lab.reshape(ny, nx)
    lab[~ind] = -1
    # 过滤小晶粒
    valid = lab >= 0
    counts = np.bincount(lab[valid].ravel())
    keep = counts >= min_px
    if exclude_edge:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        edge = edge[edge >= 0]
        keep[edge] = False
    newid = -np.ones(len(counts), int)
    newid[keep] = np.arange(keep.sum())
    lab = np.where(valid, newid[np.maximum(lab, 0)], -1)
    ng = int(keep.sum())

    # 晶粒平均取向 (对称等效后取平均)
    qf = q.reshape(-1, 4)
    lf = lab.ravel()
    sel = lf >= 0
    qf, lf = qf[sel], lf[sel]
    first = np.full(ng, -1)
    order = np.arange(len(lf))[::-1]
    first[lf[order]] = order                 # 每个晶粒的一个参考像素
    qref = qf[first]
    acc = np.zeros((ng, 4))
    for k in range(0, len(lf), chunk):
        qq = qf[k:k + chunk]
        rr = qref[lf[k:k + chunk]]
        eq = qmul(CUBIC_SYM[None, :, :], qq[:, None, :])            # (n,24,4) 对称等效
        dots = np.einsum("nsk,nk->ns", eq, rr)
        best = np.abs(dots).argmax(1)
        pick = eq[np.arange(len(qq)), best]
        sgn = np.sign(dots[np.arange(len(qq)), best])
        sgn[sgn == 0] = 1
        pick = pick * sgn[:, None]
        for comp in range(4):
            acc[:, comp] += np.bincount(lf[k:k + chunk], weights=pick[:, comp], minlength=ng)
    qmean = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)

    npx = np.bincount(lf, minlength=ng)
    area = npx * m.xstep * m.ystep
    res = RegionResult()
    res.sl = sl
    res.labels = lab
    res.ngrains = ng
    res.area = area
    res.ecd = np.sqrt(4 * area / np.pi)
    res.qmean = qmean
    res.euler_rad = quat2euler(qmean)
    res.xstep, res.ystep = m.xstep, m.ystep
    res.width, res.height = nx * m.xstep, ny * m.ystep
    res.q_pixels = q[ind]
    return res


# ----------------------------------------------------------------------------
# 极图
# ----------------------------------------------------------------------------
def family_dirs(name):
    if name == "100":
        d = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    elif name == "110":
        d = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float)
    else:
        d = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], float)
    d = np.concatenate([d, -d])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def pole_figure_xy(q, family):
    """返回立体投影坐标 (X, Y) (上半球) 及每个点对应的取向序号."""
    g = quat2mat(q)                                   # (n,3,3)
    H = family_dirs(family)                           # (k,3)
    v = np.einsum("nji,kj->nki", g, H)                # 样品坐标 = g^T h
    idx = np.repeat(np.arange(len(q)), len(H))
    v = v.reshape(-1, 3)
    up = v[:, 2] >= 0
    v, idx = v[up], idx[up]
    X = v[:, 0] / (1 + v[:, 2])
    Y = v[:, 1] / (1 + v[:, 2])
    return X, Y, idx


def pole_figure_density(q, family, nbin=121, sigma=2.5):
    X, Y, _ = pole_figure_xy(q, family)
    Hh, xe, ye = np.histogram2d(X, Y, bins=nbin, range=[[-1, 1], [-1, 1]])
    Hh = ndimage.gaussian_filter(Hh, sigma)
    xc = 0.5 * (xe[1:] + xe[:-1])
    XX, YY = np.meshgrid(xc, xc, indexing="ij")
    R2 = XX ** 2 + YY ** 2
    # 立体投影面积畸变校正 -> 近似等面积密度
    jac = 4.0 / (1 + R2) ** 2
    D = Hh / jac
    inside = R2 <= 1
    D = D / max(D[inside].mean(), 1e-12)
    D[~inside] = np.nan
    return D.T                                         # imshow 用 [y, x]


# ----------------------------------------------------------------------------
# 区域 -> RVE 体素标签 (直接映射)
# ----------------------------------------------------------------------------
def region_to_voxel_labels(res, ndiv):
    """把框选区域的晶粒图裁剪为正方形并重采样到 ndiv x ndiv, 未标定点填充为最近晶粒.
    返回 labels[ix, iy] (ix 沿 X, iy 沿 Y), 边长 L."""
    lab = res.labels.copy()
    miss = lab < 0
    if miss.all():
        raise ValueError("区域内没有有效晶粒")
    if miss.any():
        _, (ii, jj) = ndimage.distance_transform_edt(miss, return_indices=True)
        lab = lab[ii, jj]
    ny, nx = lab.shape
    L = min(res.width, res.height)
    # 物理坐标采样 (正方形, 居中)
    x0 = (res.width - L) / 2
    y0 = (res.height - L) / 2
    h = L / ndiv
    cx = x0 + (np.arange(ndiv) + 0.5) * h
    cy = y0 + (np.arange(ndiv) + 0.5) * h
    jj = np.clip((cx / res.xstep).astype(int), 0, nx - 1)
    ii = np.clip((cy / res.ystep).astype(int), 0, ny - 1)
    vox = lab[np.ix_(ii, jj)]                         # [iy, ix], EBSD 行向下
    vox = vox[::-1, :].T                              # -> [ix, iy], Y 轴向上
    return vox, L
