# -*- coding: utf-8 -*-
"""
柱状晶 RVE 生成核心
- 晶粒尺寸: 导入统计表 / 截断对数正态分布采样
- 网格控制: 单边单元数 / 单元尺寸 / 目标总单元数 / 按最小晶粒分辨率, 附单元数上限与规模估算
- 周期性加权 (power) Voronoi 体素镶嵌, 迭代匹配目标晶粒面积, 沿 Z 拉伸为柱状晶
- 写 Abaqus INP: 每晶粒一个 Elset/Section/Material (*User Material + *Depvar), 周期边界条件
"""
import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ebsd_core import random_quats, quat2euler


# ----------------------------------------------------------------------------
# 1. 晶粒尺寸分布
# ----------------------------------------------------------------------------
def lognorm_from_mean_std(mean, std):
    s2 = math.log(1.0 + (std / mean) ** 2)
    return math.log(mean) - s2 / 2.0, math.sqrt(s2)


def lognormal_pdf(d, mu, sigma):
    d = np.asarray(d, float)
    out = np.zeros_like(d)
    ok = d > 0
    out[ok] = np.exp(-(np.log(d[ok]) - mu) ** 2 / (2 * sigma ** 2)) / (d[ok] * sigma * math.sqrt(2 * math.pi))
    return out


def sample_lognormal(n, mu, sigma, dmin, dmax, rng, max_rounds=200):
    out = np.zeros(0)
    for _ in range(max_rounds):
        s = rng.lognormal(mu, sigma, size=max(4 * n, 100))
        s = s[(s >= dmin) & (s <= dmax)]
        out = np.concatenate([out, s])
        if len(out) >= n:
            return out[:n]
    raise ValueError("截断区间 [dmin, dmax] 内概率过低, 无法采样, 请检查参数")


def load_two_column_table(path):
    """读取前两列数值 (csv / txt / xlsx), 自动跳过表头/非数值行."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, header=None)
    else:
        df = pd.read_csv(path, header=None, sep=None, engine="python")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
    if df.shape[1] < 2:
        raise ValueError("表格至少需要两列数值: 等效圆直径, 频率")
    arr = df.iloc[:, :2].to_numpy(float)
    arr = arr[np.argsort(arr[:, 0])]
    if (arr[:, 0] <= 0).any() or (arr[:, 1] < 0).any() or arr[:, 1].sum() <= 0:
        raise ValueError("直径必须为正, 频率必须非负且不全为零")
    return arr[:, 0], arr[:, 1]


def bin_edges_from_centers(d):
    if len(d) == 1:
        return np.array([d[0] * 0.9, d[0] * 1.1])
    mid = 0.5 * (d[1:] + d[:-1])
    lo = max(d[0] - (mid[0] - d[0]), d[0] * 0.5, 1e-9)
    hi = d[-1] + (d[-1] - mid[-1])
    return np.concatenate([[lo], mid, [hi]])


def sample_from_table(n, d, f, rng):
    p = f / f.sum()
    e = bin_edges_from_centers(d)
    k = rng.choice(len(d), size=n, p=p)
    return rng.uniform(e[k], e[k + 1])


def random_euler_deg(n, rng):
    return np.degrees(quat2euler(random_quats(n, rng)))


# ----------------------------------------------------------------------------
# 2. 网格控制
# ----------------------------------------------------------------------------
MESH_MODES = {
    "ndiv": "单边单元数",
    "size": "单元尺寸 (um)",
    "total": "目标总单元数",
    "resolution": "最小晶粒分辨率 (单元/直径)",
}


def mesh_plan(L, diams, mode="ndiv", value=50, percentile=5.0, max_elems=1_000_000,
              ndiv_min=4, ndiv_max=400):
    """根据网格控制方式计算立方体素网格. 返回 dict(ndiv, h, 规模估算, 分辨率, warnings)."""
    diams = np.asarray(diams, float)
    warn = []
    if mode == "ndiv":
        nd = int(round(value))
    elif mode == "size":
        nd = int(round(L / max(value, 1e-12)))
    elif mode == "total":
        nd = int(round(max(value, 1) ** (1.0 / 3.0)))
    elif mode == "resolution":
        dref = np.percentile(diams, percentile) if len(diams) else L
        nd = int(math.ceil(value * L / max(dref, 1e-12)))
    else:
        raise ValueError(mode)
    if nd < ndiv_min:
        warn.append(f"单边单元数 {nd} 过小, 已提升到 {ndiv_min}")
        nd = ndiv_min
    if nd > ndiv_max:
        warn.append(f"单边单元数 {nd} 超过允许最大值, 已限制为 {ndiv_max}")
        nd = ndiv_max
    if max_elems and nd ** 3 > max_elems:
        nd_cap = int(math.floor(max_elems ** (1.0 / 3.0) + 1e-9))
        warn.append(f"总单元数 {nd ** 3:,} 超过上限 {int(max_elems):,}, 单边单元数由 {nd} 降为 {nd_cap}")
        nd = max(nd_cap, ndiv_min)
    h = L / nd
    ne = nd ** 3
    nn = (nd + 1) ** 3 + 3
    neq = 3 * ((nd + 1) ** 3 - nd ** 3)
    dof = 3 * nn
    info = dict(ndiv=nd, h=h, L=L, n_elem=ne, n_node=nn, n_eq=neq, dof=dof,
                inp_mb=(ne * 62 + nn * 38 + neq * 60) / 1e6,
                odb_mb_per_frame=ne * 8 * 4 * 13 / 1e6,     # 8 积分点 x 13 分量 (S,E,SDV 未计)
                mem_gb=dof * 4e3 / 1e9)
    if len(diams):
        r = diams / h
        info.update(d_min_px=float(r.min()), d_p_px=float(np.percentile(r, percentile)),
                    d_mean_px=float(r.mean()),
                    min_section_vox=float((np.pi / 4) * r.min() ** 2),
                    n_under3=int((r < 3).sum()))
        if r.min() < 3:
            warn.append(f"{int((r < 3).sum())} 个晶粒直径内单元数 < 3, 晶粒形貌/应力场分辨率不足, 小晶粒可能消失")
    if ne > 500_000:
        warn.append("单元数 > 50 万, 计算与 ODB 文件将很大, 建议减小单元数或减少场输出")
    info["warnings"] = warn
    return info


def mesh_plan_text(p):
    s = (f"边长 L = {p['L']:.4g} um,  单元尺寸 h = {p['h']:.4g} um,  网格 {p['ndiv']}³\n"
         f"单元 {p['n_elem']:,}   节点 {p['n_node']:,}   自由度 {p['dof']:,}   PBC 方程 {p['n_eq']:,}\n"
         f"估算: INP ≈ {p['inp_mb']:.0f} MB,  ODB ≈ {p['odb_mb_per_frame']:.0f} MB/帧,  "
         f"求解内存 ≈ {p['mem_gb']:.1f} GB (粗略)")
    if "d_min_px" in p:
        s += (f"\n晶粒分辨率: 最小 {p['d_min_px']:.1f},  P{5} 分位 {p['d_p_px']:.1f},  "
              f"平均 {p['d_mean_px']:.1f} 单元/直径")
    for w in p["warnings"]:
        s += "\n【注意】" + w
    return s


# ----------------------------------------------------------------------------
# 3. 周期性加权 Voronoi (power diagram) 体素镶嵌
# ----------------------------------------------------------------------------
def _wrap(d, L):
    return d - L * np.rint(d / L)


def _assign(P, S, w, L, k_nn=24, chunk=50000):
    n = len(S)
    out = np.empty(len(P), dtype=np.int64)
    if n <= k_nn + 4:
        for a in range(0, len(P), chunk):
            p = P[a:a + chunk]
            dx = _wrap(p[:, None, 0] - S[None, :, 0], L)
            dy = _wrap(p[:, None, 1] - S[None, :, 1], L)
            out[a:a + chunk] = np.argmin(dx * dx + dy * dy - w[None, :], axis=1)
        return out
    Sm = np.mod(S, L)
    Sm = np.minimum(Sm, np.nextafter(L, 0))
    tree = cKDTree(Sm, boxsize=[L, L])
    for a in range(0, len(P), chunk):
        p = P[a:a + chunk]
        _, nb = tree.query(p, k=k_nn)
        dx = _wrap(p[:, None, 0] - S[nb, 0], L)
        dy = _wrap(p[:, None, 1] - S[nb, 1], L)
        best = np.argmin(dx * dx + dy * dy - w[nb], axis=1)
        out[a:a + chunk] = nb[np.arange(len(p)), best]
    return out


def power_voronoi(diams, ndiv, rng, n_iter=80, L=None, progress=None):
    """在 L x L 周期正方形内生成 len(diams) 个晶粒, 使晶粒面积 ≈ π d²/4.
    返回 dict(labels[ix,iy], L, h, seeds, achieved_d, err)."""
    diams = np.asarray(diams, float)
    n = len(diams)
    At = np.pi * diams ** 2 / 4
    if L is None:
        L = math.sqrt(At.sum())
    else:
        At = At * (L * L / At.sum())
    h = L / ndiv
    c = (np.arange(ndiv) + 0.5) * h
    X, Y = np.meshgrid(c, c, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])
    # 大晶粒的种子尽量分开: 按面积降序放置, 带最小间距
    order = np.argsort(-At)
    seeds = np.zeros((n, 2))
    placed = []
    for g in order:
        rmin = 0.6 * math.sqrt(At[g] / np.pi)
        for _ in range(200):
            p = rng.random(2) * L
            ok = True
            for q in placed:
                d = _wrap(p - seeds[q], L)
                if d @ d < rmin * rmin:
                    ok = False
                    break
            if ok:
                break
        seeds[g] = p
        placed.append(g)
    w = At / np.pi * 0.5
    w -= w.mean()
    err = 1.0
    lab = None
    for it in range(n_iter):
        lab = _assign(P, seeds, w, L)
        cnt = np.bincount(lab, minlength=n)
        A = cnt * h * h
        # Lloyd: 种子移到周期质心
        dx = _wrap(P - seeds[lab], L)
        sx = np.bincount(lab, weights=dx[:, 0], minlength=n)
        sy = np.bincount(lab, weights=dx[:, 1], minlength=n)
        nz = cnt > 0
        seeds[nz, 0] += sx[nz] / cnt[nz]
        seeds[nz, 1] += sy[nz] / cnt[nz]
        seeds = np.mod(seeds, L)
        # 权重修正
        beta = 0.8 if it < n_iter * 0.7 else 0.4
        w += beta * (At - A) / np.pi
        w -= w.mean()
        err = float(np.mean(np.abs(np.sqrt(A) - np.sqrt(At)) / np.sqrt(At)))
        if progress:
            progress(int(100 * (it + 1) / n_iter), f"Voronoi 迭代 {it + 1}/{n_iter}, 平均直径误差 {err * 100:.1f}%")
    lab = _assign(P, seeds, w, L)
    cnt = np.bincount(lab, minlength=n)
    return dict(labels=lab.reshape(ndiv, ndiv), L=L, h=h, seeds=seeds,
                achieved_d=np.sqrt(4 * cnt * h * h / np.pi), err=err)


def compact_labels(labels, *per_grain_arrays):
    """去掉没有体素的晶粒并连续编号. 返回 (labels, arrays..., removed_count)."""
    n = max(int(labels.max()) + 1, max((len(a) for a in per_grain_arrays), default=0))
    used = np.unique(labels)
    remap = -np.ones(n, int)
    remap[used] = np.arange(len(used))
    out = [remap[labels]] + [np.asarray(a)[used] for a in per_grain_arrays]
    return (*out, n - len(used))


# ----------------------------------------------------------------------------
# 4. 材料参数表
# ----------------------------------------------------------------------------
def load_material_table(path):
    """每一列对应一个晶粒, 每一行为一个材料常数. 自动剔除非数值的表头行/列."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, header=None)
    else:
        df = pd.read_csv(path, header=None, sep=None, engine="python")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.isna().any().any():
        raise ValueError("材料参数表存在空值或非数值单元格, 请检查")
    return df.to_numpy(float)          # (n_params, n_grains)


# ----------------------------------------------------------------------------
# 5. INP 输出
# ----------------------------------------------------------------------------
def _write_list(f, items, per_line=16, fmt="{}"):
    for k in range(0, len(items), per_line):
        f.write(", ".join(fmt.format(v) for v in items[k:k + per_line]) + "\n")


def write_inp(path, labels2d, h, euler_deg, mat_table=None, depvar=0, append_euler=False,
              radians=False, eltype="C3D8", load="z", strain=0.01, nlgeom=False,
              n_frames=10, heading="", progress=None):
    """labels2d[ix, iy] 晶粒号 (0..n-1), 沿 Z 拉伸 nz = nx 层 (立方体素)."""
    nx, ny = labels2d.shape
    nz = nx
    ngr = int(labels2d.max()) + 1
    Lx, Ly, Lz = nx * h, ny * h, nz * h
    NX, NY, NZ = nx + 1, ny + 1, nz + 1
    euler_out = np.radians(euler_deg) if radians else np.asarray(euler_deg, float)
    unit = "rad" if radians else "deg"
    if mat_table is not None and mat_table.shape[1] < ngr:
        raise ValueError(f"材料参数表只有 {mat_table.shape[1]} 列, 少于晶粒数 {ngr}")

    def prog(v, s):
        if progress:
            progress(v, s)

    nid = lambda i, j, k: 1 + i + j * NX + k * NX * NY
    nnode = NX * NY * NZ
    rpx, rpy, rpz = nnode + 1, nnode + 2, nnode + 3

    with open(path, "w", newline="\n") as f:
        f.write("*Heading\n")
        f.write(f"** Columnar-grain RVE (grain axis = Z) {heading}\n")
        f.write(f"** Cube {Lx:.6g} um, cubic voxel h = {h:.6g} um, mesh {nx}x{ny}x{nz}, grains {ngr}\n")
        f.write(f"** Euler angles: Bunge ZXZ, unit = {unit}\n** Units: um, MPa, uN\n")
        f.write("*Preprint, echo=NO, model=NO, history=NO, contact=NO\n")

        prog(5, "写节点 ...")
        k, j, i = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
        ids = (1 + i + j * NX + k * NX * NY).ravel()
        f.write("*Node\n")
        np.savetxt(f, np.column_stack([ids, i.ravel() * h, j.ravel() * h, k.ravel() * h]),
                   fmt=["%d", "%.6g", "%.6g", "%.6g"], delimiter=", ")
        f.write(f"{rpx}, {Lx * 1.2:.6g}, 0., 0.\n{rpy}, 0., {Ly * 1.2:.6g}, 0.\n{rpz}, 0., 0., {Lz * 1.2:.6g}\n")
        f.write(f"*Nset, nset=RPX\n{rpx}\n*Nset, nset=RPY\n{rpy}\n*Nset, nset=RPZ\n{rpz}\n*Nset, nset=ORIGIN\n1\n")

        prog(20, "写单元 ...")
        k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        i, j, k = i.ravel(), j.ravel(), k.ravel()
        eids = 1 + i + j * nx + k * nx * ny
        conn = np.column_stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                                nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                                nid(i, j + 1, k + 1)])
        f.write(f"*Element, type={eltype}, elset=ALL_GRAINS\n")
        np.savetxt(f, np.column_stack([eids, conn]), fmt="%d", delimiter=", ")

        prog(40, "写晶粒单元集 ...")
        g_of_e = labels2d[i, j]
        order = np.argsort(g_of_e, kind="stable")
        splits = np.searchsorted(g_of_e[order], np.arange(ngr + 1))
        for g in range(ngr):
            f.write(f"*Elset, elset=GRAIN_{g + 1:04d}\n")
            _write_list(f, eids[order[splits[g]:splits[g + 1]]].tolist())

        jj, kk = np.meshgrid(np.arange(NY), np.arange(NZ), indexing="ij")
        ii2, kk2 = np.meshgrid(np.arange(NX), np.arange(NZ), indexing="ij")
        ii3, jj3 = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        faces = {"X0": nid(0, jj, kk), "X1": nid(nx, jj, kk), "Y0": nid(ii2, 0, kk2),
                 "Y1": nid(ii2, ny, kk2), "Z0": nid(ii3, jj3, 0), "Z1": nid(ii3, jj3, nz)}
        for name, arr in faces.items():
            f.write(f"*Nset, nset=FACE_{name}\n")
            _write_list(f, np.sort(arr.ravel()).tolist())

        prog(50, "写截面与材料 ...")
        for g in range(ngr):
            f.write(f"*Solid Section, elset=GRAIN_{g + 1:04d}, material=MAT_GRAIN_{g + 1:04d}\n,\n")
        f.write("**\n** ===================== MATERIALS (one per grain) =====================\n")
        for g in range(ngr):
            e = euler_out[g]
            f.write(f"*Material, name=MAT_GRAIN_{g + 1:04d}\n")
            f.write(f"** Euler (Bunge, {unit}): {e[0]:.6g}, {e[1]:.6g}, {e[2]:.6g}\n")
            if depvar > 0:
                f.write(f"*Depvar\n{int(depvar)}\n")
            props = list(mat_table[:, g]) if mat_table is not None else [0.0]
            if append_euler:
                props += list(e)
            f.write(f"*User Material, constants={len(props)}\n")
            _write_list(f, props, per_line=8, fmt="{:.8g}")

        prog(65, "写周期边界条件 ...")
        f.write("**\n** ===================== PERIODIC BOUNDARY CONDITIONS =====================\n")
        k, j, i = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
        i, j, k = i.ravel(), j.ravel(), k.ravel()
        dep = (i == nx) | (j == ny) | (k == nz)
        i, j, k = i[dep], j[dep], k[dep]
        buf = []
        for a, b, c in zip(i.tolist(), j.tolist(), k.tolist()):
            d = nid(a, b, c)
            m = nid(a % nx, b % ny, c % nz)
            rps = ([rpx] if a == nx else []) + ([rpy] if b == ny else []) + ([rpz] if c == nz else [])
            for dof in (1, 2, 3):
                terms = [(d, 1.0), (m, -1.0)] + [(r, -1.0) for r in rps]
                buf.append(f"*Equation\n{len(terms)}\n")
                for t in range(0, len(terms), 4):
                    buf.append(", ".join(f"{n}, {dof}, {cf:g}" for n, cf in terms[t:t + 4]) + "\n")
        f.write("".join(buf))

        prog(90, "写边界与分析步 ...")
        f.write("**\n*Boundary\nORIGIN, 1, 3\nRPX, 2, 3\nRPY, 1, 1\nRPY, 3, 3\nRPZ, 1, 2\n")
        Ld = {"x": Lx, "y": Ly, "z": Lz}[load]
        rp = {"x": "RPX", "y": "RPY", "z": "RPZ"}[load]
        dof = {"x": 1, "y": 2, "z": 3}[load]
        tag = {"x": "100", "y": "010", "z": "001"}[load]
        f.write("**\n** ===================== STEP =====================\n")
        f.write(f"*Step, name=Tension_{tag}, nlgeom={'YES' if nlgeom else 'NO'}, inc=100000\n")
        f.write("*Static\n0.01, 1., 1e-08, 0.05\n")
        f.write(f"*Boundary\n{rp}, {dof}, {dof}, {strain * Ld:.6g}\n")
        f.write(f"*Output, field, number interval={int(n_frames)}\n*Node Output\nU, RF\n")
        f.write("*Element Output, directions=YES\nS, E" + (", LE" if nlgeom else "") +
                (", SDV" if depvar > 0 else "") + "\n")
        f.write("*Output, history\n")
        for r in ("RPX", "RPY", "RPZ"):
            f.write(f"*Node Output, nset={r}\nU1, U2, U3, RF1, RF2, RF3\n")
        f.write("*End Step\n")
    prog(100, "INP 写入完成")
    return dict(n_elem=nx * ny * nz, n_grains=ngr, L=Lx)


def write_grain_csv(path, euler_deg, target_d, achieved_d, radians=False):
    e = np.radians(euler_deg) if radians else np.asarray(euler_deg)
    u = "rad" if radians else "deg"
    df = pd.DataFrame({
        "grain": np.arange(1, len(e) + 1),
        "material": [f"MAT_GRAIN_{g:04d}" for g in range(1, len(e) + 1)],
        f"phi1_{u}": e[:, 0], f"Phi_{u}": e[:, 1], f"phi2_{u}": e[:, 2],
        "target_ECD_um": target_d, "achieved_ECD_um": achieved_d,
    })
    df.to_csv(path, index=False, encoding="utf-8-sig")
