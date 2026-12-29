# -*- coding: utf-8 -*-
"""
柱状晶 RVE 可视化生成工具 (PySide6 + Matplotlib)
页面:
  1. 晶粒尺寸统计 : 导入 [等效圆直径, 频率] 表 或 对数正态分布实时预览, 随机取向
  2. EBSD 分析    : 导入 .ctf/.ang/.csv, BC+IPF+GB 图, 框选区域 -> 区域图/极图/尺寸统计
  3. RVE 生成导出 : 网格控制, 周期 Voronoi / EBSD 直接映射, 材料参数表, 写 INP
运行: python rve_gui.py
"""
import os
import sys
import traceback

os.environ.setdefault("QT_API", "pyside6")
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QRadioButton, QScrollArea, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebsd_core as ec
import rve_core as rc

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 9


# ----------------------------------------------------------------------------
# 通用部件
# ----------------------------------------------------------------------------
class Worker(QThread):
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw

    def run(self):
        try:
            r = self.fn(*self.args, progress=self.progress.emit, **self.kw)
            self.done.emit(r)
        except Exception as e:  # noqa
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


class MplPanel(QWidget):
    def __init__(self, figsize=(6, 4), toolbar=True, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, constrained_layout=False)
        self.canvas = FigureCanvas(self.fig)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            lay.addWidget(NavToolbar(self.canvas, self))
        lay.addWidget(self.canvas)


def dspin(val, lo, hi, dec=3, step=None, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    if step:
        s.setSingleStep(step)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


def ispin(val, lo, hi, suffix=""):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


def scroll_wrap(w, width=330):
    sa = QScrollArea()
    sa.setWidget(w)
    sa.setWidgetResizable(True)
    sa.setMinimumWidth(width)
    sa.setMaximumWidth(width + 60)
    return sa


def draw_pf_frame(ax, title):
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), "k-", lw=0.8)
    ax.plot([-1, 1], [0, 0], color="0.75", lw=0.5)
    ax.plot([0, 0], [-1, 1], color="0.75", lw=0.5)
    ax.text(1.04, 0, "X", va="center", fontsize=8)
    ax.text(0, -1.1, "Y", ha="center", va="top", fontsize=8)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.2, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def plot_pole_figures(axes, q, colors=None, density=False):
    for ax, fam in zip(axes, ("100", "110", "111")):
        ax.clear()
        if len(q) == 0:
            draw_pf_frame(ax, "{" + fam + "}")
            continue
        if density:
            D = ec.pole_figure_density(q, fam)
            im = ax.imshow(D[::-1, :], extent=[-1, 1, -1, 1], origin="upper", cmap="jet",
                           interpolation="bilinear")  # 翻转 Y 以与图像坐标 (Y 向下) 一致
            draw_pf_frame(ax, "{%s}  max=%.1f" % (fam, np.nanmax(D)))
        else:
            X, Y, idx = ec.pole_figure_xy(q, fam)
            c = colors[idx] if colors is not None else "k"
            ax.scatter(X, -Y, s=8, c=c, edgecolors="k", linewidths=0.2)
            draw_pf_frame(ax, "{" + fam + "}")


def boundary_segments(lab, h):
    """lab[ix, iy] -> 晶界线段 (位于体素边上), 用于 LineCollection."""
    segs = []
    ii, jj = np.nonzero(lab[:-1, :] != lab[1:, :])          # x = (i+1)h 的竖线
    for i, j in zip(ii, jj):
        segs.append([((i + 1) * h, j * h), ((i + 1) * h, (j + 1) * h)])
    ii, jj = np.nonzero(lab[:, :-1] != lab[:, 1:])          # y = (j+1)h 的横线
    for i, j in zip(ii, jj):
        segs.append([(i * h, (j + 1) * h), ((i + 1) * h, (j + 1) * h)])
    return segs


# ----------------------------------------------------------------------------
# 页面 1: 晶粒尺寸统计
# ----------------------------------------------------------------------------
class SizeTab(QWidget):
    data_ready = Signal(dict)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.table = None
        self.samples = None
        ctrl = QWidget()
        v = QVBoxLayout(ctrl)

        g0 = QGroupBox("晶粒尺寸来源")
        l0 = QVBoxLayout(g0)
        self.rb_logn = QRadioButton("对数正态分布 (参数生成)")
        self.rb_table = QRadioButton("导入统计表 (第1列 ECD, 第2列 频率)")
        self.rb_logn.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_logn)
        bg.addButton(self.rb_table)
        l0.addWidget(self.rb_logn)
        l0.addWidget(self.rb_table)
        v.addWidget(g0)

        g1 = QGroupBox("导入统计表")
        l1 = QVBoxLayout(g1)
        b = QPushButton("选择文件 (.csv / .txt / .xlsx) ...")
        b.clicked.connect(self.load_table)
        self.lb_table = QLabel("未导入")
        self.lb_table.setWordWrap(True)
        l1.addWidget(b)
        l1.addWidget(self.lb_table)
        v.addWidget(g1)

        g2 = QGroupBox("对数正态分布参数")
        f2 = QFormLayout(g2)
        self.cb_param = QComboBox()
        self.cb_param.addItems(["μ, σ  (ln d 的均值/标准差)", "d 的均值 / 标准差 (um)"])
        self.sp_a = dspin(3.0, -20, 1e4, 4, 0.05)
        self.sp_b = dspin(0.4, 1e-4, 1e4, 4, 0.02)
        self.lb_a = QLabel("μ")
        self.lb_b = QLabel("σ")
        self.sp_dmin = dspin(5.0, 0.0, 1e5, 3, 1, " um")
        self.sp_dmax = dspin(80.0, 0.001, 1e5, 3, 1, " um")
        self.sp_bins = ispin(30, 5, 200)
        self.lb_stat = QLabel()
        self.lb_stat.setWordWrap(True)
        f2.addRow("参数形式", self.cb_param)
        f2.addRow(self.lb_a, self.sp_a)
        f2.addRow(self.lb_b, self.sp_b)
        f2.addRow("截断下限 dmin", self.sp_dmin)
        f2.addRow("截断上限 dmax", self.sp_dmax)
        f2.addRow("显示分组数", self.sp_bins)
        f2.addRow(self.lb_stat)
        v.addWidget(g2)

        g3 = QGroupBox("晶粒生成")
        f3 = QFormLayout(g3)
        self.sp_n = ispin(200, 2, 200000)
        self.sp_seed = ispin(2026, 0, 10 ** 9)
        f3.addRow("晶粒数量", self.sp_n)
        f3.addRow("随机种子", self.sp_seed)
        f3.addRow(QLabel("取向: SO(3) 均匀随机"))
        bgen = QPushButton("采样晶粒尺寸 + 随机取向  →  用于 RVE")
        bgen.setStyleSheet("font-weight:bold; padding:6px;")
        bgen.clicked.connect(self.generate)
        f3.addRow(bgen)
        v.addWidget(g3)
        v.addStretch(1)

        self.plot = MplPanel((7, 5))
        self.ax = self.plot.fig.add_subplot(111)
        lay = QHBoxLayout(self)
        lay.addWidget(scroll_wrap(ctrl))
        lay.addWidget(self.plot, 1)

        for w in (self.sp_a, self.sp_b, self.sp_dmin, self.sp_dmax, self.sp_bins):
            w.valueChanged.connect(self.on_param_changed)
        self.cb_param.currentIndexChanged.connect(self.on_param_mode)
        self.rb_logn.toggled.connect(self.on_param_changed)
        self.update_plot()

    # ---- 参数 ----
    def on_param_mode(self, i):
        for s in (self.sp_a, self.sp_b):
            s.blockSignals(True)
        mu, sg = self._mu_sigma_from(1 - i)
        if i == 0:
            self.lb_a.setText("μ"), self.lb_b.setText("σ")
            self.sp_a.setValue(mu), self.sp_b.setValue(sg)
        else:
            self.lb_a.setText("均值 (um)"), self.lb_b.setText("标准差 (um)")
            m = np.exp(mu + sg ** 2 / 2)
            self.sp_a.setValue(m), self.sp_b.setValue(m * np.sqrt(np.exp(sg ** 2) - 1))
        for s in (self.sp_a, self.sp_b):
            s.blockSignals(False)
        self.on_param_changed()

    def _mu_sigma_from(self, mode):
        a, b = self.sp_a.value(), self.sp_b.value()
        if mode == 0:
            return a, b
        return rc.lognorm_from_mean_std(max(a, 1e-9), max(b, 1e-9))

    def mu_sigma(self):
        return self._mu_sigma_from(self.cb_param.currentIndex())

    def on_param_changed(self, *_):
        self.samples = None
        self.update_plot()

    def load_table(self):
        p, _ = QFileDialog.getOpenFileName(self, "导入晶粒尺寸统计表", "",
                                           "表格 (*.csv *.txt *.dat *.xlsx *.xls);;所有文件 (*)")
        if not p:
            return
        try:
            d, f = rc.load_two_column_table(p)
        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))
            return
        self.table = (d, f)
        self.lb_table.setText(f"{os.path.basename(p)}\n{len(d)} 组, ECD {d.min():.3g} ~ {d.max():.3g} um")
        self.rb_table.setChecked(True)
        self.samples = None
        self.update_plot()

    # ---- 绘图 ----
    def update_plot(self):
        ax = self.ax
        ax.clear()
        if self.rb_table.isChecked():
            if self.table is None:
                ax.text(0.5, 0.5, "请导入统计表", ha="center", transform=ax.transAxes)
                self.plot.canvas.draw_idle()
                return
            d, f = self.table
            e = rc.bin_edges_from_centers(d)
            ax.bar(e[:-1], f / f.sum() * 100, width=np.diff(e), align="edge", color="#7fb3d5",
                   edgecolor="k", lw=0.5, label="导入分布")
            mean = (d * f).sum() / f.sum()
            self.lb_stat.setText("")
            ax.set_title(f"导入的晶粒尺寸分布 (数量加权平均 ECD = {mean:.3g} um)")
            bins = e
        else:
            mu, sg = self.mu_sigma()
            dmin, dmax = self.sp_dmin.value(), self.sp_dmax.value()
            if dmax <= dmin:
                ax.text(0.5, 0.5, "dmax 必须大于 dmin", ha="center", transform=ax.transAxes)
                self.plot.canvas.draw_idle()
                return
            bins = np.linspace(dmin, dmax, self.sp_bins.value() + 1)
            from scipy.stats import lognorm
            dist = lognorm(s=sg, scale=np.exp(mu))
            pin = dist.cdf(dmax) - dist.cdf(dmin)
            prob = np.diff(dist.cdf(bins)) / max(pin, 1e-300) * 100
            ax.bar(bins[:-1], prob, width=np.diff(bins), align="edge", color="#7fb3d5", edgecolor="k",
                   lw=0.5, label="分组频率 (理论)")
            x = np.linspace(dmin, dmax, 400)
            bw = bins[1] - bins[0]
            ax.plot(x, rc.lognormal_pdf(x, mu, sg) / max(pin, 1e-300) * bw * 100, "r-", lw=1.8,
                    label="概率密度 × 组距")
            mean, med, mode = np.exp(mu + sg ** 2 / 2), np.exp(mu), np.exp(mu - sg ** 2)
            ax.axvline(med, color="g", ls="--", lw=1, label=f"中位数 {med:.3g}")
            ax.axvline(mean, color="m", ls=":", lw=1.2, label=f"均值 {mean:.3g}")
            self.lb_stat.setText(f"μ = {mu:.4f}, σ = {sg:.4f}\n均值 {mean:.4g} um, 中位数 {med:.4g} um, "
                                 f"众数 {mode:.4g} um\n截断区间内概率 {pin * 100:.1f}%")
            ax.set_title("对数正态分布: 频率 - 等效圆直径")
        if self.samples is not None:
            hist, _ = np.histogram(self.samples, bins=bins)
            ax.step(bins, np.r_[hist, hist[-1]] / len(self.samples) * 100, where="post", color="k", lw=1.5,
                    label=f"采样结果 (n={len(self.samples)})")
        ax.set_xlabel("等效圆直径 ECD (um)")
        ax.set_ylabel("频率 (%)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.plot.fig.tight_layout()
        self.plot.canvas.draw_idle()

    def generate(self):
        n = self.sp_n.value()
        rng = np.random.default_rng(self.sp_seed.value())
        try:
            if self.rb_table.isChecked():
                if self.table is None:
                    raise ValueError("请先导入统计表")
                d = rc.sample_from_table(n, *self.table, rng)
                src = "导入统计表"
            else:
                mu, sg = self.mu_sigma()
                d = rc.sample_lognormal(n, mu, sg, self.sp_dmin.value(), self.sp_dmax.value(), rng)
                src = f"对数正态 μ={mu:.3f}, σ={sg:.3f}"
        except Exception as e:
            QMessageBox.critical(self, "生成失败", str(e))
            return
        self.samples = d
        self.update_plot()
        eul = rc.random_euler_deg(n, rng)
        self.data_ready.emit(dict(source="stat", diams=d, euler_deg=eul,
                                  desc=f"统计生成: {src}, {n} 个晶粒, 随机取向\n"
                                       f"ECD 均值 {d.mean():.3g} um, 范围 {d.min():.3g} ~ {d.max():.3g} um"))


# ----------------------------------------------------------------------------
# 页面 2: EBSD
# ----------------------------------------------------------------------------
class EBSDTab(QWidget):
    data_ready = Signal(dict)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.m = None
        self.res = None
        self.sl = None
        ctrl = QWidget()
        v = QVBoxLayout(ctrl)

        g0 = QGroupBox("EBSD 文件")
        f0 = QFormLayout(g0)
        bo = QPushButton("打开 EBSD 文件 (.ctf / .ang / .csv) ...")
        bo.clicked.connect(self.open_file)
        self.cb_unit = QComboBox()
        self.cb_unit.addItems(["自动 (ctf=角度, ang=弧度)", "角度", "弧度"])
        self.lb_info = QLabel("未加载")
        self.lb_info.setWordWrap(True)
        f0.addRow(bo)
        f0.addRow("文件欧拉角单位", self.cb_unit)
        f0.addRow(self.lb_info)
        v.addWidget(g0)

        g1 = QGroupBox("显示 (BC + IPF + GB)")
        f1 = QFormLayout(g1)
        hb = QHBoxLayout()
        self.ck_bc, self.ck_ipf, self.ck_gb = QCheckBox("BC"), QCheckBox("IPF"), QCheckBox("GB")
        for c in (self.ck_bc, self.ck_ipf, self.ck_gb):
            c.setChecked(True)
            hb.addWidget(c)
            c.toggled.connect(self.refresh_all)
        self.cb_ipf = QComboBox()
        self.cb_ipf.addItems(["Z", "X", "Y"])
        self.cb_ipf.currentIndexChanged.connect(self.refresh_all)
        self.sp_lagb = dspin(2.0, 0.1, 60, 1, 0.5, " °")
        self.sp_hagb = dspin(15.0, 0.5, 62.8, 1, 0.5, " °")
        self.sp_lagb.valueChanged.connect(self.refresh_all)
        self.sp_hagb.valueChanged.connect(self.refresh_all)
        f1.addRow(hb)
        f1.addRow("IPF 参考方向", self.cb_ipf)
        f1.addRow("小角晶界 (灰/白) ≥", self.sp_lagb)
        f1.addRow("大角晶界 (黑) ≥", self.sp_hagb)
        v.addWidget(g1)

        g2 = QGroupBox("晶粒识别")
        f2 = QFormLayout(g2)
        self.sp_thr = dspin(15.0, 0.5, 62.8, 1, 0.5, " °")
        self.sp_minpx = ispin(5, 1, 100000, " 像素")
        self.ck_edge = QCheckBox("排除与区域边界相交的晶粒")
        self.cb_pf = QComboBox()
        self.cb_pf.addItems(["晶粒平均取向 (散点)", "全部像素 (密度)"])
        for w in (self.sp_thr, self.sp_minpx):
            w.valueChanged.connect(self.update_region)
        self.ck_edge.toggled.connect(self.update_region)
        self.cb_pf.currentIndexChanged.connect(self.update_region)
        f2.addRow("晶粒取向差阈值", self.sp_thr)
        f2.addRow("最小晶粒尺寸", self.sp_minpx)
        f2.addRow(self.ck_edge)
        f2.addRow("极图数据", self.cb_pf)
        v.addWidget(g2)

        g3 = QGroupBox("考核区域 (在左上图中拖动鼠标框选)")
        gl = QGridLayout(g3)
        self.sp_x0, self.sp_y0 = dspin(0, 0, 1e7, 3), dspin(0, 0, 1e7, 3)
        self.sp_w, self.sp_h = dspin(0, 0, 1e7, 3), dspin(0, 0, 1e7, 3)
        for k, (t, w) in enumerate((("X0", self.sp_x0), ("Y0", self.sp_y0), ("宽", self.sp_w), ("高", self.sp_h))):
            gl.addWidget(QLabel(t + " (um)"), k // 2, (k % 2) * 2)
            gl.addWidget(w, k // 2, (k % 2) * 2 + 1)
        ba = QPushButton("按数值应用")
        ba.clicked.connect(self.apply_numeric_region)
        bf = QPushButton("全图")
        bf.clicked.connect(self.select_full)
        gl.addWidget(ba, 2, 0, 1, 2)
        gl.addWidget(bf, 2, 2, 1, 2)
        v.addWidget(g3)

        g4 = QGroupBox("区域数据 → RVE")
        f4 = QFormLayout(g4)
        self.ck_rad = QCheckBox("欧拉角采用弧度制 (默认角度制)")
        be = QPushButton("导出区域晶粒表 (CSV) ...")
        be.clicked.connect(self.export_grains)
        bu = QPushButton("用框选区域数据生成 RVE  →")
        bu.setStyleSheet("font-weight:bold; padding:6px;")
        bu.clicked.connect(self.send_to_rve)
        f4.addRow(self.ck_rad)
        f4.addRow(be)
        f4.addRow(bu)
        v.addWidget(g4)

        self.txt = QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setMinimumHeight(160)
        v.addWidget(self.txt)
        v.addStretch(1)

        # 右侧图
        self.pmap = MplPanel((6, 4.5))
        self.ax_map = self.pmap.fig.add_axes([0.06, 0.08, 0.72, 0.86])
        self.ax_leg = self.pmap.fig.add_axes([0.80, 0.08, 0.19, 0.25])
        self.preg = MplPanel((7, 5.5))
        fig = self.preg.fig
        gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.3, wspace=0.25)
        self.ax_reg = fig.add_subplot(gs[0, :2])
        self.ax_hist = fig.add_subplot(gs[0, 2])
        self.ax_pf = [fig.add_subplot(gs[1, k]) for k in range(3)]
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(self.pmap)
        sp.addWidget(self.preg)
        sp.setSizes([600, 700])
        lay = QHBoxLayout(self)
        lay.addWidget(scroll_wrap(ctrl))
        lay.addWidget(sp, 1)
        self.selector = None
        self.ck_rad.toggled.connect(self.update_region_text)
        self._draw_legend()

    # ---- 文件 ----
    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "打开 EBSD 数据", "",
                                           "EBSD (*.ctf *.ang *.csv *.txt);;所有文件 (*)")
        if not p:
            return
        unit = ["auto", "deg", "rad"][self.cb_unit.currentIndex()]
        self.main.run_worker(ec.load_ebsd, self.on_loaded, p, unit=unit)

    def on_loaded(self, m):
        self.m = m
        self.lb_info.setText(f"{m.name}\n{m.nx} × {m.ny} 像素, 步长 {m.xstep:.4g} × {m.ystep:.4g} um\n"
                             f"尺寸 {m.width:.4g} × {m.height:.4g} um, 标定率 {m.indexed.mean() * 100:.1f}%\n"
                             f"(按立方晶系 m-3m 处理)")
        self.ax_map.clear()
        self._im = None
        self.refresh_map(reset=True)
        self.select_full()

    def _draw_legend(self):
        ax = self.ax_leg
        ax.clear()
        rgba, ext, xm = ec.ipf_legend_image()
        ax.imshow(rgba, extent=ext, origin="lower")
        ax.text(0, -0.02, "001", ha="center", va="top", fontsize=7)
        ax.text(xm, -0.02, "101", ha="center", va="top", fontsize=7)
        ax.text(0.366, 0.366 + 0.01, "111", ha="center", va="bottom", fontsize=7)
        ax.set_xlim(-0.03, 0.45)
        ax.set_ylim(-0.06, 0.42)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("IPF-" + self.cb_ipf.currentText(), fontsize=8)

    def _img(self, sl=None):
        return ec.composite_image(self.m, sl, self.ck_bc.isChecked(), self.ck_ipf.isChecked(),
                                  self.ck_gb.isChecked(), self.cb_ipf.currentText(),
                                  self.sp_lagb.value(), self.sp_hagb.value())

    def refresh_all(self, *_):
        self._draw_legend()
        if self.m is None:
            self.pmap.canvas.draw_idle()
            return
        self.refresh_map()
        self.update_region()

    def refresh_map(self, reset=False):
        m = self.m
        img = self._img()
        ext = [0, m.width, m.height, 0]
        if reset or getattr(self, "_im", None) is None:
            self.ax_map.clear()
            self._im = self.ax_map.imshow(img, extent=ext, interpolation="nearest")
            self.ax_map.set_xlabel("X (um)")
            self.ax_map.set_ylabel("Y (um)")
            self.ax_map.set_title("EBSD: BC + IPF + GB  (拖动鼠标框选考核区域)")
            self.selector = RectangleSelector(self.ax_map, self.on_select, useblit=True, button=[1],
                                              minspanx=2 * m.xstep, minspany=2 * m.ystep,
                                              spancoords="data", interactive=True,
                                              props=dict(edgecolor="yellow", fill=False, lw=2))
        else:
            self._im.set_data(img)
        self.pmap.canvas.draw_idle()

    # ---- 区域 ----
    def on_select(self, eclick, erelease):
        x0, x1, y0, y1 = self.selector.extents
        self._set_region_um(x0, x1, y0, y1)

    def _set_region_um(self, x0, x1, y0, y1, move_selector=False):
        m = self.m
        j0 = int(np.clip(np.floor(x0 / m.xstep), 0, m.nx - 2))
        j1 = int(np.clip(np.ceil(x1 / m.xstep), j0 + 2, m.nx))
        i0 = int(np.clip(np.floor(y0 / m.ystep), 0, m.ny - 2))
        i1 = int(np.clip(np.ceil(y1 / m.ystep), i0 + 2, m.ny))
        self.sl = (i0, i1, j0, j1)
        for s, val in ((self.sp_x0, j0 * m.xstep), (self.sp_y0, i0 * m.ystep),
                       (self.sp_w, (j1 - j0) * m.xstep), (self.sp_h, (i1 - i0) * m.ystep)):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)
        if move_selector and self.selector is not None:
            self.selector.extents = (j0 * m.xstep, j1 * m.xstep, i0 * m.ystep, i1 * m.ystep)
            self.pmap.canvas.draw_idle()
        self.update_region()

    def apply_numeric_region(self):
        if self.m is None:
            return
        x0, y0 = self.sp_x0.value(), self.sp_y0.value()
        self._set_region_um(x0, x0 + self.sp_w.value(), y0, y0 + self.sp_h.value(), move_selector=True)

    def select_full(self):
        if self.m is None:
            return
        self._set_region_um(0, self.m.width, 0, self.m.height, move_selector=True)

    def update_region(self, *_):
        if self.m is None or self.sl is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.res = ec.segment_region(self.m, self.sl, self.sp_thr.value(), self.sp_minpx.value(),
                                         self.ck_edge.isChecked())
            self.draw_region()
            self.update_region_text()
        except Exception as e:
            QMessageBox.critical(self, "区域分析失败", f"{e}\n{traceback.format_exc()}")
        finally:
            QApplication.restoreOverrideCursor()

    def draw_region(self):
        m, r = self.m, self.res
        i0, i1, j0, j1 = self.sl
        ax = self.ax_reg
        ax.clear()
        ax.imshow(self._img(self.sl), extent=[j0 * m.xstep, j1 * m.xstep, i1 * m.ystep, i0 * m.ystep],
                  interpolation="nearest")
        ax.set_title(f"框选区域  {r.width:.4g} × {r.height:.4g} um,  {r.ngrains} 个晶粒", fontsize=9)
        ax.set_xlabel("X (um)")
        # 尺寸直方图
        ah = self.ax_hist
        ah.clear()
        if r.ngrains > 0:
            nb = int(np.clip(np.sqrt(r.ngrains) * 1.5, 5, 40))
            hist, e = np.histogram(r.ecd, bins=nb)
            ah.bar(e[:-1], hist / r.ngrains * 100, width=np.diff(e), align="edge", color="#7fb3d5",
                   edgecolor="k", lw=0.4)
            if r.ngrains >= 5:
                lg = np.log(r.ecd)
                mu, sg = lg.mean(), max(lg.std(), 1e-6)
                x = np.linspace(e[0], e[-1], 200)
                ah.plot(x, rc.lognormal_pdf(x, mu, sg) * (e[1] - e[0]) * 100, "r-", lw=1.2)
        ah.set_xlabel("ECD (um)")
        ah.set_ylabel("频率 (%)")
        ah.set_title("晶粒尺寸分布", fontsize=9)
        # 极图
        if self.cb_pf.currentIndex() == 0:
            cols = ec.ipf_colors(r.qmean, self.cb_ipf.currentText()) if r.ngrains else None
            plot_pole_figures(self.ax_pf, r.qmean, cols, density=False)
        else:
            qp = r.q_pixels
            if len(qp) > 30000:
                qp = qp[np.random.default_rng(0).choice(len(qp), 30000, replace=False)]
            plot_pole_figures(self.ax_pf, qp, density=True)
        self.preg.canvas.draw_idle()

    def euler_out(self):
        e = self.res.euler_rad
        return (e, "rad") if self.ck_rad.isChecked() else (np.degrees(e), "°")

    def update_region_text(self, *_):
        r = self.res
        if r is None:
            return
        s = [f"区域像素: {self.sl[3] - self.sl[2]} × {self.sl[1] - self.sl[0]}",
             f"区域尺寸: {r.width:.4g} × {r.height:.4g} um",
             f"晶粒数量: {r.ngrains}"]
        if r.ngrains:
            d = r.ecd
            lg = np.log(d)
            s += [f"ECD 数量平均 {d.mean():.4g} um, 中位数 {np.median(d):.4g} um, 标准差 {d.std():.4g} um",
                  f"ECD 面积加权平均 {(d * r.area).sum() / r.area.sum():.4g} um",
                  f"ECD 范围 {d.min():.4g} ~ {d.max():.4g} um",
                  f"对数正态拟合: μ = {lg.mean():.4f}, σ = {lg.std():.4f}"]
            e, u = self.euler_out()
            s.append(f"\n晶粒平均欧拉角 (Bunge, {u}), 前 30 个:")
            s.append(" No.   ECD(um)      φ1        Φ        φ2")
            for g in range(min(30, r.ngrains)):
                s.append(f"{g + 1:4d} {d[g]:9.3f} {e[g, 0]:9.4f} {e[g, 1]:9.4f} {e[g, 2]:9.4f}")
        self.txt.setPlainText("\n".join(s))

    def export_grains(self):
        if self.res is None or self.res.ngrains == 0:
            QMessageBox.warning(self, "提示", "请先加载 EBSD 并框选区域")
            return
        p, _ = QFileDialog.getSaveFileName(self, "导出晶粒表", "region_grains.csv", "CSV (*.csv)")
        if not p:
            return
        import pandas as pd
        e, u = self.euler_out()
        u = "rad" if u == "rad" else "deg"
        pd.DataFrame({"grain": np.arange(1, self.res.ngrains + 1), "ECD_um": self.res.ecd,
                      "area_um2": self.res.area, f"phi1_{u}": e[:, 0], f"Phi_{u}": e[:, 1],
                      f"phi2_{u}": e[:, 2]}).to_csv(p, index=False, encoding="utf-8-sig")
        self.main.statusBar().showMessage(f"已导出 {p}", 5000)

    def send_to_rve(self):
        r = self.res
        if r is None or r.ngrains < 2:
            QMessageBox.warning(self, "提示", "框选区域内有效晶粒不足 (至少 2 个)")
            return
        self.data_ready.emit(dict(
            source="ebsd", diams=r.ecd.copy(), euler_deg=np.degrees(r.euler_rad), region=r,
            desc=(f"EBSD: {self.m.name}, 区域 {r.width:.4g} × {r.height:.4g} um\n"
                  f"{r.ngrains} 个晶粒, ECD 均值 {r.ecd.mean():.3g} um, 取向 = 各晶粒平均欧拉角")))


# ----------------------------------------------------------------------------
# 页面 3: RVE 生成与导出
# ----------------------------------------------------------------------------
class RVETab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.gd = None
        self.rve = None
        self.mat = None
        self._mesh_vals = {"ndiv": 50, "size": 2.0, "total": 125000, "resolution": 4.0}
        ctrl = QWidget()
        v = QVBoxLayout(ctrl)

        g0 = QGroupBox("晶粒数据来源")
        l0 = QVBoxLayout(g0)
        self.lb_src = QLabel("尚未准备晶粒数据: 请在「晶粒尺寸统计」或「EBSD 分析」页生成")
        self.lb_src.setWordWrap(True)
        self.rb_stat = QRadioButton("统计重构: 周期加权 Voronoi (按尺寸/取向)")
        self.rb_direct = QRadioButton("EBSD 直接映射: 区域晶粒形貌 (裁剪为正方形)")
        self.rb_stat.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_stat)
        bg.addButton(self.rb_direct)
        self.rb_direct.setEnabled(False)
        self.rb_stat.toggled.connect(self.update_mesh_info)
        l0.addWidget(self.lb_src)
        l0.addWidget(self.rb_stat)
        l0.addWidget(self.rb_direct)
        v.addWidget(g0)

        g1 = QGroupBox("网格控制 (立方 RVE, 立方体素, 柱状晶轴向 = Z)")
        f1 = QFormLayout(g1)
        self.cb_mesh = QComboBox()
        for k, t in rc.MESH_MODES.items():
            self.cb_mesh.addItem(t, k)
        self.sp_mesh = dspin(50, 4, 400, 0, 1)
        self.sp_pct = dspin(5.0, 0.0, 50.0, 1, 1, " %")
        self.sp_pct.setToolTip("按该分位数的晶粒直径计算分辨率, 0 = 最小晶粒")
        self.sp_max = ispin(1_000_000, 1000, 2_000_000_000)
        self.sp_max.setSingleStep(100000)
        self.sp_max.setToolTip("总单元数上限, 超过时自动降低单边单元数")
        self.lb_mesh = QLabel()
        self.lb_mesh.setWordWrap(True)
        self.lb_mesh.setStyleSheet("background:#f4f6f8; padding:4px; font-family:Consolas,'Microsoft YaHei';")
        f1.addRow("控制方式", self.cb_mesh)
        self.lb_mesh_val = QLabel("单边单元数")
        f1.addRow(self.lb_mesh_val, self.sp_mesh)
        f1.addRow("分辨率参考分位数", self.sp_pct)
        f1.addRow("总单元数上限", self.sp_max)
        f1.addRow(self.lb_mesh)
        v.addWidget(g1)
        self.cb_mesh.currentIndexChanged.connect(self.on_mesh_mode)
        for w in (self.sp_mesh, self.sp_pct, self.sp_max):
            w.valueChanged.connect(self.on_mesh_value)

        g2 = QGroupBox("Voronoi 参数")
        f2 = QFormLayout(g2)
        self.sp_iter = ispin(80, 0, 1000)
        self.sp_seed = ispin(1, 0, 10 ** 9)
        f2.addRow("面积匹配迭代次数", self.sp_iter)
        f2.addRow("随机种子", self.sp_seed)
        bg_ = QPushButton("生成 RVE 并预览")
        bg_.setStyleSheet("font-weight:bold; padding:6px;")
        bg_.clicked.connect(self.generate)
        f2.addRow(bg_)
        v.addWidget(g2)

        g3 = QGroupBox("材料 (每晶粒一个 *Material / *User Material)")
        f3 = QFormLayout(g3)
        hb = QHBoxLayout()
        bm = QPushButton("导入材料参数表 ...")
        bm.clicked.connect(self.load_mat)
        bc_ = QPushButton("清除")
        bc_.clicked.connect(self.clear_mat)
        hb.addWidget(bm)
        hb.addWidget(bc_)
        self.lb_mat = QLabel("未导入: 每个晶粒材料常数写入 0 (仅区分晶粒)")
        self.lb_mat.setWordWrap(True)
        self.sp_depvar = ispin(0, 0, 100000)
        self.ck_app = QCheckBox("在材料常数末尾附加该晶粒欧拉角 (φ1, Φ, φ2)")
        self.ck_rad = QCheckBox("欧拉角采用弧度制 (默认角度制)")
        f3.addRow(hb)
        f3.addRow(self.lb_mat)
        f3.addRow("状态变量个数 (*Depvar)", self.sp_depvar)
        f3.addRow(self.ck_app)
        f3.addRow(self.ck_rad)
        v.addWidget(g3)

        g4 = QGroupBox("加载与输出")
        f4 = QFormLayout(g4)
        self.cb_load = QComboBox()
        self.cb_load.addItem("[001]  Z 向 (柱状晶轴向)", "z")
        self.cb_load.addItem("[100]  X 向", "x")
        self.cb_load.addItem("[010]  Y 向", "y")
        self.sp_strain = dspin(0.01, -1, 1, 4, 0.005)
        self.cb_el = QComboBox()
        self.cb_el.addItems(["C3D8", "C3D8R"])
        self.ck_nl = QCheckBox("几何非线性 (NLGEOM)")
        self.sp_frames = ispin(10, 1, 1000)
        f4.addRow("单轴拉伸方向", self.cb_load)
        f4.addRow("宏观应变", self.sp_strain)
        f4.addRow("单元类型", self.cb_el)
        f4.addRow(self.ck_nl)
        f4.addRow("场输出帧数", self.sp_frames)
        bx = QPushButton("导出 Abaqus INP ...")
        bx.setStyleSheet("font-weight:bold; padding:6px; background:#d5f5e3;")
        bx.clicked.connect(self.export)
        f4.addRow(bx)
        v.addWidget(g4)
        v.addStretch(1)

        self.plot = MplPanel((9, 4.5))
        fig = self.plot.fig
        self.ax_sec = fig.add_subplot(131)
        self.ax_cmp = fig.add_subplot(132)
        self.ax_pf = fig.add_subplot(133)
        self.txt = QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setMaximumHeight(150)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.plot, 1)
        rv.addWidget(self.txt)
        lay = QHBoxLayout(self)
        lay.addWidget(scroll_wrap(ctrl, 360))
        lay.addWidget(right, 1)
        self.on_mesh_mode(0)

    # ---- 数据 ----
    def set_grain_data(self, gd):
        self.gd = gd
        self.rve = None
        self.lb_src.setText(gd["desc"])
        self.rb_direct.setEnabled(gd["source"] == "ebsd")
        if gd["source"] != "ebsd":
            self.rb_stat.setChecked(True)
        self.update_mesh_info()

    def _L_and_diams(self):
        gd = self.gd
        if gd["source"] == "ebsd" and self.rb_direct.isChecked():
            r = gd["region"]
            return min(r.width, r.height), gd["diams"]
        return float(np.sqrt((np.pi * gd["diams"] ** 2 / 4).sum())), gd["diams"]

    # ---- 网格控制 ----
    def on_mesh_mode(self, i):
        key = self.cb_mesh.currentData()
        cfg = {"ndiv": (4, 400, 0, 1, ""), "size": (1e-4, 1e5, 4, 0.1, " um"),
               "total": (64, 2e9, 0, 10000, ""), "resolution": (1, 100, 1, 0.5, "")}[key]
        s = self.sp_mesh
        s.blockSignals(True)
        s.setRange(cfg[0], cfg[1])
        s.setDecimals(cfg[2])
        s.setSingleStep(cfg[3])
        s.setSuffix(cfg[4])
        s.setValue(self._mesh_vals[key])
        s.blockSignals(False)
        self.lb_mesh_val.setText(rc.MESH_MODES[key])
        self.sp_pct.setEnabled(key == "resolution")
        self.update_mesh_info()

    def on_mesh_value(self, *_):
        self._mesh_vals[self.cb_mesh.currentData()] = self.sp_mesh.value()
        self.update_mesh_info()

    def mesh_plan(self):
        L, d = self._L_and_diams()
        return rc.mesh_plan(L, d, self.cb_mesh.currentData(), self.sp_mesh.value(),
                            self.sp_pct.value(), self.sp_max.value())

    def update_mesh_info(self, *_):
        if self.gd is None:
            self.lb_mesh.setText("请先准备晶粒数据")
            return
        try:
            self.lb_mesh.setText(rc.mesh_plan_text(self.mesh_plan()))
        except Exception as e:
            self.lb_mesh.setText(f"错误: {e}")

    # ---- 生成 ----
    def generate(self):
        if self.gd is None:
            QMessageBox.warning(self, "提示", "请先准备晶粒数据")
            return
        plan = self.mesh_plan()
        if plan["n_elem"] > 2_000_000:
            if QMessageBox.question(self, "网格过大", f"单元数 {plan['n_elem']:,}, 生成与计算会很慢, 继续?") \
                    != QMessageBox.Yes:
                return
        gd = self.gd
        nd = plan["ndiv"]
        direct = gd["source"] == "ebsd" and self.rb_direct.isChecked()
        seed, nit = self.sp_seed.value(), self.sp_iter.value()

        def job(progress=None):
            if direct:
                progress(30, "EBSD 区域映射到体素 ...")
                vox, L = ec.region_to_voxel_labels(gd["region"], nd)
                lab, eul, dt, removed = rc.compact_labels(vox, gd["euler_deg"], gd["diams"])
                h = L / nd
                cnt = np.bincount(lab.ravel())
                return dict(labels=lab, L=L, h=h, euler=eul, target_d=dt,
                            achieved_d=np.sqrt(4 * cnt * h * h / np.pi), removed=removed, err=None,
                            mode="EBSD 直接映射")
            rng = np.random.default_rng(seed)
            r = rc.power_voronoi(gd["diams"], nd, rng, n_iter=nit, progress=progress)
            lab, eul, dt, da, removed = rc.compact_labels(r["labels"], gd["euler_deg"], gd["diams"],
                                                          r["achieved_d"])
            return dict(labels=lab, L=r["L"], h=r["h"], euler=eul, target_d=dt, achieved_d=da,
                        removed=removed, err=r["err"], mode="周期加权 Voronoi")

        self.main.run_worker(job, self.on_generated)

    def on_generated(self, r):
        self.rve = r
        self.draw_rve()
        n = len(r["euler"])
        s = [f"[{r['mode']}]  立方 RVE 边长 {r['L']:.4g} um, 体素 {r['h']:.4g} um, 网格 {r['labels'].shape[0]}³ "
             f"= {r['labels'].size * r['labels'].shape[0]:,} 单元, 晶粒 {n} 个 (柱状, 轴向 Z)"]
        if r["err"] is not None:
            s.append(f"面积匹配平均直径误差 {r['err'] * 100:.2f}%")
        if r["removed"]:
            why = ("位于正方形裁剪区外或网格过粗" if r["err"] is None else "网格过粗未分到体素")
            s.append(f"【注意】{r['removed']} 个晶粒因{why}已被删除 (如需保留小晶粒请加密网格)")
        px = r["achieved_d"] / r["h"]
        s.append(f"晶粒直径内单元数: 最小 {px.min():.1f}, 平均 {px.mean():.1f}")
        self.txt.setPlainText("\n".join(s))

    def draw_rve(self):
        r = self.rve
        lab = r["labels"]
        q = ec.euler2quat(np.radians(r["euler"]))
        cols = ec.ipf_colors(q, "Z")
        img = cols[lab.T]                                # [iy, ix]
        L = r["L"]
        a = self.ax_sec
        a.clear()
        a.imshow(img, origin="lower", extent=[0, L, 0, L], interpolation="nearest")
        from matplotlib.collections import LineCollection
        a.add_collection(LineCollection(boundary_segments(lab, r["h"]), colors="k", linewidths=0.8))
        a.set_xlim(0, L)
        a.set_ylim(0, L)
        a.set_title("RVE X-Y 截面 (IPF-Z 着色)\n柱状晶沿 Z 贯穿", fontsize=9)
        a.set_xlabel("X (um)")
        a.set_ylabel("Y (um)")
        b = self.ax_cmp
        b.clear()
        e = np.histogram_bin_edges(np.r_[r["target_d"], r["achieved_d"]], bins=20)
        b.hist(r["target_d"], bins=e, alpha=0.6, label="目标", color="#5dade2", edgecolor="k", lw=0.4)
        b.hist(r["achieved_d"], bins=e, histtype="step", lw=1.6, color="r", label="RVE 实际")
        b.set_xlabel("ECD (um)")
        b.set_ylabel("晶粒数")
        b.legend(fontsize=8)
        b.set_title("晶粒尺寸: 目标 vs RVE", fontsize=9)
        c = self.ax_pf
        c.clear()
        X, Y, idx = ec.pole_figure_xy(q, "100")
        c.scatter(X, -Y, s=8, c=cols[idx], edgecolors="k", linewidths=0.2)
        draw_pf_frame(c, "RVE {100} 极图")
        self.plot.fig.tight_layout()
        self.plot.canvas.draw_idle()

    # ---- 材料 ----
    def load_mat(self):
        p, _ = QFileDialog.getOpenFileName(self, "导入材料参数表 (每列一个晶粒)", "",
                                           "表格 (*.csv *.txt *.dat *.xlsx *.xls);;所有文件 (*)")
        if not p:
            return
        try:
            self.mat = rc.load_material_table(p)
        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))
            return
        self.lb_mat.setText(f"{os.path.basename(p)}: {self.mat.shape[0]} 个参数 × {self.mat.shape[1]} 个晶粒(列)")

    def clear_mat(self):
        self.mat = None
        self.lb_mat.setText("未导入: 每个晶粒材料常数写入 0 (仅区分晶粒)")

    # ---- 导出 ----
    def export(self):
        r = self.rve
        if r is None:
            QMessageBox.warning(self, "提示", "请先生成 RVE")
            return
        n = len(r["euler"])
        mat = self.mat
        if mat is not None:
            if mat.shape[1] < n:
                QMessageBox.critical(self, "材料表不匹配",
                                     f"材料参数表只有 {mat.shape[1]} 列, 但 RVE 有 {n} 个晶粒.\n"
                                     f"请补齐列数或清除材料表 (写入 0).")
                return
            if mat.shape[1] > n:
                if QMessageBox.question(self, "材料表列数多于晶粒数",
                                        f"材料表有 {mat.shape[1]} 列, RVE 有 {n} 个晶粒, 是否只使用前 {n} 列?") \
                        != QMessageBox.Yes:
                    return
        p, _ = QFileDialog.getSaveFileName(self, "保存 INP", "columnar_rve.inp", "Abaqus INP (*.inp)")
        if not p:
            return
        kw = dict(mat_table=mat, depvar=self.sp_depvar.value(), append_euler=self.ck_app.isChecked(),
                  radians=self.ck_rad.isChecked(), eltype=self.cb_el.currentText(),
                  load=self.cb_load.currentData(), strain=self.sp_strain.value(),
                  nlgeom=self.ck_nl.isChecked(), n_frames=self.sp_frames.value(),
                  heading=f"[{r['mode']}]")
        base = os.path.splitext(p)[0]

        def job(progress=None):
            info = rc.write_inp(p, r["labels"], r["h"], r["euler"], progress=progress, **kw)
            rc.write_grain_csv(base + "_grains.csv", r["euler"], r["target_d"], r["achieved_d"],
                               radians=kw["radians"])
            return info

        def done(info):
            self.plot.fig.savefig(base + "_preview.png", dpi=150)
            QMessageBox.information(self, "完成",
                                    f"已写出:\n{p}\n{base}_grains.csv\n{base}_preview.png\n\n"
                                    f"{info['n_elem']:,} 单元, {info['n_grains']} 个晶粒/材料")

        self.main.run_worker(job, done)


# ----------------------------------------------------------------------------
# 主窗口
# ----------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("柱状晶 RVE 生成工具  (Voronoi / EBSD → Abaqus INP)")
        self.resize(1500, 900)
        self.tabs = QTabWidget()
        self.size_tab = SizeTab(self)
        self.ebsd_tab = EBSDTab(self)
        self.rve_tab = RVETab(self)
        self.tabs.addTab(self.size_tab, "① 晶粒尺寸统计")
        self.tabs.addTab(self.ebsd_tab, "② EBSD 分析")
        self.tabs.addTab(self.rve_tab, "③ RVE 生成与 INP 导出")
        self.setCentralWidget(self.tabs)
        self.size_tab.data_ready.connect(self.on_data)
        self.ebsd_tab.data_ready.connect(self.on_data)
        # 弧度制复选框同步
        a, b = self.ebsd_tab.ck_rad, self.rve_tab.ck_rad
        a.toggled.connect(b.setChecked)
        b.toggled.connect(a.setChecked)
        self.pbar = QProgressBar()
        self.pbar.setMaximumWidth(300)
        self.pbar.setVisible(False)
        self.statusBar().addPermanentWidget(self.pbar)
        self._workers = []
        act = QAction("关于", self)
        act.triggered.connect(lambda: QMessageBox.information(
            self, "关于", "柱状晶 RVE 生成工具\n晶粒轴向 Z, 立方体素网格, 周期边界条件\n"
                        "欧拉角: Bunge (ZXZ), 晶体对称: 立方 m-3m"))
        self.menuBar().addAction(act)

    def on_data(self, gd):
        self.rve_tab.set_grain_data(gd)
        self.tabs.setCurrentWidget(self.rve_tab)
        self.statusBar().showMessage("晶粒数据已就绪, 请设置网格并生成 RVE", 8000)

    def run_worker(self, fn, on_done, *args, **kw):
        if any(w.isRunning() for w in self._workers):
            QMessageBox.information(self, "请稍候", "已有任务在运行")
            return
        w = Worker(fn, *args, **kw)
        self._workers = [w]
        self.pbar.setVisible(True)
        self.pbar.setValue(0)
        self.setCursor(Qt.BusyCursor)

        def prog(v, s):
            self.pbar.setValue(v)
            self.statusBar().showMessage(s)

        def fin():
            self.pbar.setVisible(False)
            self.unsetCursor()

        w.progress.connect(prog)
        w.done.connect(lambda r: (fin(), on_done(r)))
        w.failed.connect(lambda msg: (fin(), QMessageBox.critical(self, "错误", msg)))
        w.start()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    from PySide6.QtGui import QFont
    app.setFont(QFont("Microsoft YaHei", 9))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
