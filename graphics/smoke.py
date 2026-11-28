"""欧拉烟雾与移动障碍 —— 六个缺陷的修复实现。

本模块是一个自洽的纯 Python 三维欧拉流体（烟雾）模拟器，采用 MAC 网格
（u/v/w 三个面速度 + 单元中心密度/压力）。不使用 numpy：所有归约都走
:func:`ordered_sum` 的固定单元序，浮点运算次序在任何机器、任何线程调度下
都一致，从而保证逐位可复现。

六个修复与题目症状的对应关系
----------------------------
1. :func:`cfl_adaptive_substep`   库朗数自适应子步 + 障碍感知回扫，
   根治低帧率下烟柱一步穿过薄障碍。
2. :func:`obstacle_mask_version`  障碍掩码版本号 + 通量边界版本，
   异步压力投影消费旧掩码时直接拒绝并重派，根治向封闭房间漏烟。
3. :func:`interior_velocity_clear` 障碍移动后清零障碍内部残留面速度与密度，
   根治烟被卡在墙内打转后突然喷出。
4. :func:`upsample_vorticity_keep` 有限 Catmull-Rom 核上采样 + 涡量约束，
   替代固定三线性核，保留粗网格涡度、消除块状伪影。
5. :func:`volume_texture_fence`   体积纹理三缓冲 + 显式栅栏状态机，
   GPU 仍在采样的槽位 CPU 不可写入，根治画面撕裂。
6. :func:`smoke_reduction_order`  归约定序：全模块唯一的求和入口，
   配合 :func:`determinism_smoke` 保证同一初始烟雾两次模拟逐位相同。

网格索引约定（文档化，保证次序确定）
------------------------------------
单元中心量（density/pressure/solid），网格 Nx*Ny*Nz：
    idx(i,j,k) = i + Nx * (j + Ny * k)
面速度：
    u（x 面，(Nx+1)*Ny*Nz）：iu(i,j,k) = i + (Nx+1) * (j + Ny * k)
    v（y 面，Nx*(Ny+1)*Nz）：iv(i,j,k) = i + Nx   * (j + (Ny+1) * k)
    w（z 面，Nx*Ny*(Nz+1)）：iw(i,j,k) = i + Nx   * (j + Ny * k)
坐标以单元边长 dx 为单位，域边界为无通量墙。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 0. 基础工具：定序归约、确定性随机数、夹取
# ---------------------------------------------------------------------------

CFL_DEFAULT = 0.5
MAX_SUBSTEPS_DEFAULT = 32


def ordered_sum(values):
    """全模块唯一的浮点求和入口：严格从左到右、按规范单元序累加。

    浮点加法不满足结合律，线程池/分块归约的调度差异会让同一组数据得到
    不同舍入结果（烟雾形状逐帧发散的根源之一）。这里固定运算次序，
    任何调用方、任何线程划分下结果逐位相同。
    """
    total = 0.0
    for x in values:
        total += x
    return total


def ordered_dot(a, b):
    """定序点积，同样禁止并行分块重排。"""
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class DeterministicRNG:
    """确定性 LCG（Numerical Recipes 参数），替代线程调度敏感的默认随机源。"""

    def __init__(self, seed: int = 1234):
        self.state = seed & 0x7FFFFFFF

    def next_u32(self) -> int:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return self.state

    def unit(self) -> float:
        return self.next_u32() / 2147483648.0

    def permutation(self, n: int):
        """Fisher-Yates 洗牌，随机数来自确定性 LCG，结果可复现。"""
        idx = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.next_u32() % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        return idx


# ---------------------------------------------------------------------------
# 1. 网格状态与索引
# ---------------------------------------------------------------------------


@dataclass
class FluidState:
    """一帧欧拉流体状态（MAC 网格）。"""

    nx: int
    ny: int
    nz: int
    dx: float = 1.0
    density: list = field(default_factory=list)
    u: list = field(default_factory=list)
    v: list = field(default_factory=list)
    w: list = field(default_factory=list)
    pressure: list = field(default_factory=list)
    time: float = 0.0
    frame: int = 0
    seed: int = 1234
    ring: Any = None  # 延迟创建的 VolumeTextureRing

    # --- 单元索引 ---
    def ci(self, i, j, k):
        return i + self.nx * (j + self.ny * k)

    def inside(self, i, j, k):
        return 0 <= i < self.nx and 0 <= j < self.ny and 0 <= k < self.nz

    # --- 面索引 ---
    def iu(self, i, j, k):
        return i + (self.nx + 1) * (j + self.ny * k)

    def iv(self, i, j, k):
        return i + self.nx * (j + (self.ny + 1) * k)

    def iw(self, i, j, k):
        return i + self.nx * (j + self.ny * k)

    def clone(self):
        return FluidState(
            self.nx,
            self.ny,
            self.nz,
            self.dx,
            self.density.copy(),
            self.u.copy(),
            self.v.copy(),
            self.w.copy(),
            self.pressure.copy(),
            self.time,
            self.frame,
            self.seed,
            None,
        )


def sample_3d(arr, dims, x, y, z):
    """任意三维点阵上的三线性采样，越界夹紧（无通量域墙）。"""
    nx, ny, nz = dims
    x = clamp(x, 0.0, nx - 1.0)
    y = clamp(y, 0.0, ny - 1.0)
    z = clamp(z, 0.0, nz - 1.0)
    i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    i1, j1, k1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1), min(k0 + 1, nz - 1)
    tx, ty, tz = x - i0, y - j0, z - k0

    def id_(i, j, k):
        return i + nx * (j + ny * k)

    c000 = arr[id_(i0, j0, k0)]
    c100 = arr[id_(i1, j0, k0)]
    c010 = arr[id_(i0, j1, k0)]
    c110 = arr[id_(i1, j1, k0)]
    c001 = arr[id_(i0, j0, k1)]
    c101 = arr[id_(i1, j0, k1)]
    c011 = arr[id_(i0, j1, k1)]
    c111 = arr[id_(i1, j1, k1)]
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


def sample_3d_zero_ghost(arr, dims, x, y, z):
    """三线性采样，域外按零幽灵单元处理（平流专用）。

    与 :func:`sample_3d` 的夹紧语义不同：回扫点一旦越过域边界，说明该
    目标单元本帧的流体来源在封闭域之外（不存在），各越界权重乘零，
    从而在域墙处只做单方向流入、不复制边界质量。固体拦截由回扫阶段的
    夹停单独保证，二者互不干扰。
    """
    nx, ny, nz = dims
    if not (-1.0 <= x <= nx - 1.0 + 1e-9
            and -1.0 <= y <= ny - 1.0 + 1e-9
            and -1.0 <= z <= nz - 1.0 + 1e-9):
        return 0.0
    i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    tx, ty, tz = x - i0, y - j0, z - k0

    def get(i, j, k):
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            return 0.0  # 零幽灵单元（先判边界，避免负索引/越界）
        return arr[i + nx * (j + ny * k)]

    c000 = get(i0, j0, k0)
    c100 = get(i0 + 1, j0, k0)
    c010 = get(i0, j0 + 1, k0)
    c110 = get(i0 + 1, j0 + 1, k0)
    c001 = get(i0, j0, k0 + 1)
    c101 = get(i0 + 1, j0, k0 + 1)
    c011 = get(i0, j0 + 1, k0 + 1)
    c111 = get(i0 + 1, j0 + 1, k0 + 1)
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


def _catmull_rom_1d(p0, p1, p2, p3, t):
    """一维 Catmull-Rom 插值（有限 4 点核，替代固定三线性核）。"""
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t
    )


def sample_catmull_rom(arr, dims, x, y, z):
    """三维可分离 Catmull-Rom 采样：4 点核抑制块状伪影，边界夹紧。"""
    nx, ny, nz = dims
    x = clamp(x, 0.0, nx - 1.0)
    y = clamp(y, 0.0, ny - 1.0)
    z = clamp(z, 0.0, nz - 1.0)
    i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    tx, ty, tz = x - i0, y - j0, z - k0

    def get(i, j, k):
        i = clamp(i, 0, nx - 1)
        j = clamp(j, 0, ny - 1)
        k = clamp(k, 0, nz - 1)
        return arr[i + nx * (j + ny * k)]

    # x 方向 16 条线
    x_lines = [0.0] * 16
    n = 0
    for j in (j0 - 1, j0, j0 + 1, j0 + 2):
        for k in (k0 - 1, k0, k0 + 1, k0 + 2):
            x_lines[n] = _catmull_rom_1d(
                get(i0 - 1, j, k), get(i0, j, k),
                get(i0 + 1, j, k), get(i0 + 2, j, k), tx,
            )
            n += 1
    # y 方向 4 条
    y_lines = [0.0] * 4
    for k in range(4):
        a, b, c, d = x_lines[k], x_lines[k + 4], x_lines[k + 8], x_lines[k + 12]
        y_lines[k] = _catmull_rom_1d(a, b, c, d, ty)
    return _catmull_rom_1d(y_lines[0], y_lines[1], y_lines[2], y_lines[3], tz)


# ---------------------------------------------------------------------------
# 2. 修复①：库朗数自适应子步
# ---------------------------------------------------------------------------


def cfl_adaptive_substep(dt, state=None, cfl=CFL_DEFAULT,
                         max_substeps=MAX_SUBSTEPS_DEFAULT):
    """按库朗数把渲染帧 dt 切成满足 CFL 条件的子步。

    条件：``|u|*dt_sub/dx <= cfl``，故
    ``n = clamp(ceil(u_max*dt/(cfl*dx)), 1, max_substeps)``。
    返回规划字典；``clipped=True`` 表示触顶（调用方应走
    :func:`fallback_smoke` 的速度限幅降级），``steps`` 中每个子步的
    局部库朗数都不超过 ``cfl``。
    """
    if state is None or isinstance(state, int):
        state = load_smoke(state if isinstance(state, int) else 1)
    dx = state.dx
    u_max = 0.0
    for u in state.u:
        a = abs(u)
        if a > u_max:
            u_max = a
    for v in state.v:
        a = abs(v)
        if a > u_max:
            u_max = a
    for w in state.w:
        a = abs(w)
        if a > u_max:
            u_max = a

    required = 1 if u_max <= 0.0 else int(math.ceil(u_max * dt / (cfl * dx) - 1e-12))
    required = max(1, required)
    clipped = required > max_substeps
    n = min(required, max_substeps)
    dt_sub = dt / n
    local_cfl = u_max * dt_sub / dx if dx > 0 else 0.0
    steps = [
        {
            "substep": s,
            "dt": dt_sub,
            "cfl": local_cfl,
            "time_start": state.time + s * dt_sub,
        }
        for s in range(n)
    ]
    return {
        "frame_dt": dt,
        "u_max": u_max,
        "dx": dx,
        "cfl_limit": cfl,
        "substeps_required": required,
        "substeps": n,
        "clipped": clipped,
        "dt_sub": dt_sub,
        "max_local_cfl": local_cfl,
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# 3. 修复②：障碍掩码版本号 + 通量边界版本
# ---------------------------------------------------------------------------


class StaleMaskError(RuntimeError):
    """异步压力投影拿到的掩码版本与当前障碍位置不一致。"""


class VersionedMask:
    """带版本号的障碍掩码。

    - ``version``：障碍几何每提交一次移动就 +1；
    - ``flux_version``：面通量边界（solid_u/v/w）由几何重建后 +1；
    异步投影线程派发任务时快照这两个版本，消费时比对，不一致直接抛
    :class:`StaleMaskError` —— 杜绝“障碍已到新位置、通量还是旧掩码”。
    """

    def __init__(self, nx, ny, nz):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.solid = [0] * (nx * ny * nz)
        self.version = 0
        self.flux_version = 0
        self._pending = None
        self.solid_u = [0] * ((nx + 1) * ny * nz)
        self.solid_v = [0] * (nx * (ny + 1) * nz)
        self.solid_w = [0] * (nx * ny * (nz + 1))
        self._rebuild_flux()

    def ci(self, i, j, k):
        return i + self.nx * (j + self.ny * k)

    # --- 几何事务 ---
    def begin_move(self):
        self._pending = self.solid.copy()
        return self._pending

    def set_pending(self, i, j, k, value):
        self._pending[self.ci(i, j, k)] = 1 if value else 0

    def commit_move(self):
        """提交障碍移动：几何版本 +1 并重建通量边界（通量版本 +1）。"""
        if self._pending is None:
            raise RuntimeError("begin_move 尚未调用")
        self.solid = self._pending
        self._pending = None
        self.version += 1
        self._rebuild_flux()
        self.flux_version += 1
        return self.version

    def set_static(self, cells):
        """静态构造：直接写入并重建，版本同样推进。"""
        for (i, j, k) in cells:
            self.solid[self.ci(i, j, k)] = 1
        self.version += 1
        self._rebuild_flux()
        self.flux_version += 1

    def _rebuild_flux(self):
        """面只要邻接任一固体单元即视为固体面（无通量边界）。"""
        nx, ny, nz = self.nx, self.ny, self.nz
        su = self.solid_u
        sv = self.solid_v
        sw = self.solid_w
        solid = self.solid
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    if solid[self.ci(i, j, k)]:
                        # 六个邻接面
                        su[i + (nx + 1) * (j + ny * k)] = 1
                        su[(i + 1) + (nx + 1) * (j + ny * k)] = 1
                        sv[i + nx * (j + (ny + 1) * k)] = 1
                        sv[i + nx * ((j + 1) + (ny + 1) * k)] = 1
                        sw[i + nx * (j + ny * k)] = 1
                        sw[i + nx * (j + ny * (k + 1))] = 1

    def flux_in_sync(self, snapshot_flux_version):
        return snapshot_flux_version == self.flux_version

    def flux_matches_geometry(self):
        """校验固体面标志与当前固体几何严格一致（任一固体单元的六个
        邻接面都必须标记为固体面），用于发现“障碍已移动但通量边界未
        重建”的不一致状态。"""
        nx, ny, nz = self.nx, self.ny, self.nz
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    if not self.solid[self.ci(i, j, k)]:
                        continue
                    expected = (
                        self.solid_u[i + (nx + 1) * (j + ny * k)],
                        self.solid_u[(i + 1) + (nx + 1) * (j + ny * k)],
                        self.solid_v[i + nx * (j + (ny + 1) * k)],
                        self.solid_v[i + nx * ((j + 1) + (ny + 1) * k)],
                        self.solid_w[i + nx * (j + ny * k)],
                        self.solid_w[i + nx * (j + ny * (k + 1))],
                    )
                    if not all(expected):
                        return False
        return True

    def is_solid(self, i, j, k):
        if not (0 <= i < self.nx and 0 <= j < self.ny and 0 <= k < self.nz):
            return True  # 域外按墙处理
        return bool(self.solid[self.ci(i, j, k)])

    def solid_count(self):
        return ordered_sum(self.solid)


class ProjectionJob:
    """异步压力投影任务的派发快照。"""

    def __init__(self, job_id, mask_version, flux_version):
        self.job_id = job_id
        self.mask_version = mask_version
        self.flux_version = flux_version


class AsyncProjectionQueue:
    """模拟异步计算线程上的压力投影队列（带掩码版本校验）。"""

    def __init__(self):
        self._next_id = 0

    def dispatch(self, mask: VersionedMask):
        self._next_id += 1
        return ProjectionJob(self._next_id, mask.version, mask.flux_version)

    def consume(self, job: ProjectionJob, mask: VersionedMask):
        """消费任务前校验版本：旧掩码 → StaleMaskError，禁止写入错误通量。"""
        if job.mask_version != mask.version:
            raise StaleMaskError(
                f"job#{job.job_id} 掩码版本 {job.mask_version} 已过期，"
                f"当前版本 {mask.version}（障碍已移动）"
            )
        if not mask.flux_in_sync(job.flux_version):
            raise StaleMaskError(
                f"job#{job.job_id} 通量边界版本 {job.flux_version} 已过期，"
                f"当前 {mask.flux_version}"
            )


def obstacle_mask_version(n_or_mask=None):
    """修复②入口：演示障碍移动的版本推进与异步线程的旧掩码拒绝。

    场景：薄障碍板移动一格，期间在途的投影任务消费时被拒（StaleMaskError），
    调用方按当前掩码重建通量并重派后成功 —— 烟不会再漏进封闭房间。
    """
    if isinstance(n_or_mask, VersionedMask):
        mask = n_or_mask
    else:
        n = 12
        mask = VersionedMask(n, n, n)
        # 封闭房间（壳），内部空腔初始无烟雾
        room = _room_shell_cells(n, n - 3, 0, n - 3, 3, max(3, n // 3), 3)
        # 薄障碍板（1 单元厚）
        lo, hi = n // 4, 3 * n // 4
        slab = [(i, n // 2, k) for i in range(lo, hi) for k in range(lo, hi)]
        mask.set_static(room + slab)

    queue = AsyncProjectionQueue()
    events = []
    job_before = queue.dispatch(mask)
    events.append({
        "event": "dispatch",
        "job": job_before.job_id,
        "mask_version": job_before.mask_version,
        "flux_version": job_before.flux_version,
    })

    # 障碍移动到新位置：薄板整体 x 方向平移一格（相对尺寸，边界夹紧）
    n = mask.nx
    lo, hi = n // 4, 3 * n // 4
    pending = mask.begin_move()
    for i in range(lo, hi):
        for k in range(lo, hi):
            pending[mask.ci(i, n // 2, k)] = 0
    for i in range(lo + 1, min(hi + 1, n)):
        for k in range(lo, hi):
            pending[mask.ci(i, n // 2, k)] = 1
    mask.commit_move()
    events.append({"event": "obstacle_moved", "mask_version": mask.version,
                   "flux_version": mask.flux_version})

    stale_rejected = False
    try:
        queue.consume(job_before, mask)
    except StaleMaskError as exc:
        stale_rejected = True
        events.append({"event": "stale_rejected", "reason": str(exc)})

    # 按当前掩码重派（通量已随 commit 重建），消费成功
    job_after = queue.dispatch(mask)
    queue.consume(job_after, mask)
    events.append({"event": "redispatch_ok", "job": job_after.job_id,
                   "mask_version": job_after.mask_version})

    return {
        "mask_version": mask.version,
        "flux_version": mask.flux_version,
        "solid_cells": int(mask.solid_count()),
        "stale_rejected": stale_rejected,
        "redispatch_ok": True,
        "events": events,
        "mask": mask,
        "queue": queue,
    }


def _room_shell_cells(n, x0, y0, z0, sx, sy, sz):
    """轴对齐封闭房间的薄壳单元（1 单元厚墙，内部空腔）。"""
    cells = []
    for i in range(x0, min(x0 + sx, n)):
        for j in range(y0, min(y0 + sy, n)):
            for k in range(z0, min(z0 + sz, n)):
                edge = (
                    i in (x0, min(x0 + sx, n) - 1)
                    or j in (y0, min(y0 + sy, n) - 1)
                    or k in (z0, min(z0 + sz, n) - 1)
                )
                if edge:
                    cells.append((i, j, k))
    return cells


# ---------------------------------------------------------------------------
# 4. 修复③：障碍内部速度清零
# ---------------------------------------------------------------------------


def enforce_domain_no_flux(state: FluidState):
    """强制六面域墙零通量：所有落在域外边界上的法向面速度置零。

    半拉格朗日平流的边界夹紧会把内部速度“带”到域外面（例如域顶 v(n)），
    若不强制零通量，封闭域的总通量（散度之和）不为零，Neumann 压力方程
    无可解到零的解，投影必然残留一个等于总泄漏量的散度平台。
    """
    n = state.nx
    cleared = 0
    for j in range(n):
        for k in range(n):
            for i in (0, n):
                idx = state.iu(i, j, k)
                if state.u[idx] != 0.0:
                    state.u[idx] = 0.0
                    cleared += 1
    for i in range(n):
        for k in range(n):
            for j in (0, n):
                idx = state.iv(i, j, k)
                if state.v[idx] != 0.0:
                    state.v[idx] = 0.0
                    cleared += 1
    for i in range(n):
        for j in range(n):
            for k in (0, n):
                idx = state.iw(i, j, k)
                if state.w[idx] != 0.0:
                    state.w[idx] = 0.0
                    cleared += 1
    return cleared


def interior_velocity_clear(state: FluidState, mask: VersionedMask = None):
    """清零障碍内部残留的面速度与密度。

    障碍移动后，新墙体内可能保留着上一帧的速度场，烟会被卷在墙内打转、
    再在某一帧突然喷出。这里对每个固体单元的六个邻接面统一置零
    （固体面本身即无通量边界，置零对相邻流体侧也是正确边界条件），
    并清空固体单元内的密度。整数入口 ``interior_velocity_clear(1)``
    自动构造默认网格并演示一次清零。
    """
    if isinstance(state, int) or state is None:
        n = state if isinstance(state, int) and state >= 4 else 8
        state = load_smoke(n, n=n)
        mask = build_default_mask(n)
    if mask is None:
        mask = build_default_mask(state.nx)
    nx, ny, nz = state.nx, state.ny, state.nz
    cleared_faces = 0
    cleared_density = 0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if not mask.solid[state.ci(i, j, k)]:
                    continue
                iu0 = state.iu(i, j, k)
                iu1 = state.iu(i + 1, j, k)
                iv0 = state.iv(i, j, k)
                iv1 = state.iv(i, j + 1, k)
                iw0 = state.iw(i, j, k)
                iw1 = state.iw(i, j, k + 1)
                # 分别在三个面数组上清零（面索引在各自数组内）
                for idx in (iu0, iu1):
                    if state.u[idx] != 0.0:
                        cleared_faces += 1
                    state.u[idx] = 0.0
                for idx in (iv0, iv1):
                    if state.v[idx] != 0.0:
                        cleared_faces += 1
                    state.v[idx] = 0.0
                for idx in (iw0, iw1):
                    if state.w[idx] != 0.0:
                        cleared_faces += 1
                    state.w[idx] = 0.0
                cidx = state.ci(i, j, k)
                if state.density[cidx] != 0.0:
                    cleared_density += 1
                state.density[cidx] = 0.0
    return {
        "cleared_faces": cleared_faces,
        "cleared_density_cells": cleared_density,
        "mask_version": mask.version,
    }


# ---------------------------------------------------------------------------
# 5. 修复④：上采样涡度保持
# ---------------------------------------------------------------------------


def _curl(state: FluidState):
    """单元中心涡量 ω = curl u（MAC 面差分），返回 (wx, wy, wz) 三表。"""
    nx, ny, nz = state.nx, state.ny, state.nz
    h = state.dx
    wx = [0.0] * (nx * ny * nz)
    wy = [0.0] * nx * ny * nz
    wz = [0.0] * nx * ny * nz
    u, v, w = state.u, state.v, state.w
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                c = state.ci(i, j, k)
                # dw/dy - dv/dz
                dw_dy = (w[state.iw(i, clamp(j + 1, 0, ny - 1), k)]
                         - w[state.iw(i, clamp(j - 1, 0, ny - 1), k)]) / (2 * h)
                dv_dz = (v[state.iv(i, j, clamp(k + 1, 0, nz - 1))]
                         - v[state.iv(i, j, clamp(k - 1, 0, nz - 1))]) / (2 * h)
                # du/dz - dw/dx
                du_dz = (u[state.iu(i, j, clamp(k + 1, 0, nz - 1))]
                         - u[state.iu(i, j, clamp(k - 1, 0, nz - 1))]) / (2 * h)
                dw_dx = (w[state.iw(clamp(i + 1, 0, nx - 1), j, k)]
                         - w[state.iw(clamp(i - 1, 0, nx - 1), j, k)]) / (2 * h)
                # dv/dx - du/dy
                dv_dx = (v[state.iv(clamp(i + 1, 0, nx - 1), j, k)]
                         - v[state.iv(clamp(i - 1, 0, nx - 1), j, k)]) / (2 * h)
                du_dy = (u[state.iu(i, clamp(j + 1, 0, ny - 1), k)]
                         - u[state.iu(i, clamp(j - 1, 0, ny - 1), k)]) / (2 * h)
                wx[c] = dw_dy - dv_dz
                wy[c] = du_dz - dw_dx
                wz[c] = dv_dx - du_dy
    return wx, wy, wz


def enstrophy(state: FluidState):
    """拟涡能 0.5*Σ|ω|²，定序归约。"""
    wx, wy, wz = _curl(state)
    total = 0.0
    for a, b, c in zip(wx, wy, wz):
        total += 0.5 * (a * a + b * b + c * c)
    return total


def upsample_vorticity_keep(coarse=None, factor=2, epsilon=0.35, dt=1.0):
    """多分辨率上采样：有限核插值 + 涡量约束补回粗网格丢失的涡度。

    步骤：
    1. 密度/三向面速度用 Catmull-Rom 有限核上采样（固定三线性核的 2 点
       支撑抹平高频涡、产生块状伪影；4 点核保留梯度）；
    2. 在细网格上计算 curl，施加涡量约束力
       ``f = ε h (N×ω)/|N|, N=∇|ω|``（Fedkiw 涡量约束）；
    3. 返回与“纯三线性上采样”的拟涡能对比，证明涡度被保留。
    上采样过程全部定序，两次调用结果逐位相同。
    """
    if coarse is None or isinstance(coarse, int):
        coarse = load_smoke(coarse if isinstance(coarse, int) else 1, n=8)
    f = int(factor)
    nx, ny, nz = coarse.nx * f, coarse.ny * f, coarse.nz * f

    fine = FluidState(nx, ny, nz, coarse.dx / f)
    fine.density = [0.0] * (nx * ny * nz)
    fine.u = [0.0] * ((nx + 1) * ny * nz)
    fine.v = [0.0] * (nx * (ny + 1) * nz)
    fine.w = [0.0] * (nx * ny * (nz + 1))
    fine.pressure = [0.0] * (nx * ny * nz)

    def to_coarse(x):
        return (x + 0.5) / f - 0.5

    # --- 有限核上采样 ---
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                fine.density[fine.ci(i, j, k)] = sample_catmull_rom(
                    coarse.density, (coarse.nx, coarse.ny, coarse.nz),
                    to_coarse(i), to_coarse(j), to_coarse(k))
    for k in range(nz):
        for j in range(ny):
            for i in range(nx + 1):
                fine.u[fine.iu(i, j, k)] = sample_catmull_rom(
                    coarse.u, (coarse.nx + 1, coarse.ny, coarse.nz),
                    to_coarse(i), to_coarse(j + 0.5), to_coarse(k + 0.5))
    for k in range(nz):
        for j in range(ny + 1):
            for i in range(nx):
                fine.v[fine.iv(i, j, k)] = sample_catmull_rom(
                    coarse.v, (coarse.nx, coarse.ny + 1, coarse.nz),
                    to_coarse(i + 0.5), to_coarse(j), to_coarse(k + 0.5))
    for k in range(nz + 1):
        for j in range(ny):
            for i in range(nx):
                fine.w[fine.iw(i, j, k)] = sample_catmull_rom(
                    coarse.w, (coarse.nx, coarse.ny, coarse.nz + 1),
                    to_coarse(i + 0.5), to_coarse(j + 0.5), to_coarse(k))

    # --- 对照：纯三线性上采样（旧方案），仅用于拟涡能对比 ---
    tri = FluidState(nx, ny, nz, fine.dx)
    tri.density = fine.density.copy()
    tri.u = [0.0] * len(fine.u)
    tri.v = [0.0] * len(fine.v)
    tri.w = [0.0] * len(fine.w)
    tri.pressure = [0.0] * (nx * ny * nz)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx + 1):
                tri.u[tri.iu(i, j, k)] = sample_3d(
                    coarse.u, (coarse.nx + 1, coarse.ny, coarse.nz),
                    to_coarse(i), to_coarse(j + 0.5), to_coarse(k + 0.5))
    for k in range(nz):
        for j in range(ny + 1):
            for i in range(nx):
                tri.v[tri.iv(i, j, k)] = sample_3d(
                    coarse.v, (coarse.nx, coarse.ny + 1, coarse.nz),
                    to_coarse(i + 0.5), to_coarse(j), to_coarse(k + 0.5))
    for k in range(nz + 1):
        for j in range(ny):
            for i in range(nx):
                tri.w[tri.iw(i, j, k)] = sample_3d(
                    coarse.w, (coarse.nx, coarse.ny, coarse.nz + 1),
                    to_coarse(i + 0.5), to_coarse(j + 0.5), to_coarse(k))

    enstrophy_trilinear = enstrophy(tri)
    enstrophy_before = enstrophy(fine)

    # --- 涡量约束：N×ω 力回注 ---
    wx, wy, wz = _curl(fine)
    omega_mag = [math.sqrt(a * a + b * b + c * c)
                 for a, b, c in zip(wx, wy, wz)]
    nx_, ny_, nz_ = nx, ny, nz
    grad = [[0.0, 0.0, 0.0] for _ in range(nx_ * ny_ * nz_)]
    for k in range(nz_):
        for j in range(ny_):
            for i in range(nx_):
                c = fine.ci(i, j, k)
                gx = (omega_mag[fine.ci(clamp(i + 1, 0, nx_ - 1), j, k)]
                      - omega_mag[fine.ci(clamp(i - 1, 0, nx_ - 1), j, k)]) / (2 * fine.dx)
                gy = (omega_mag[fine.ci(i, clamp(j + 1, 0, ny_ - 1), k)]
                      - omega_mag[fine.ci(i, clamp(j - 1, 0, ny_ - 1), k)]) / (2 * fine.dx)
                gz = (omega_mag[fine.ci(i, j, clamp(k + 1, 0, nz_ - 1))]
                      - omega_mag[fine.ci(i, j, clamp(k - 1, 0, nz_ - 1))]) / (2 * fine.dx)
                gm = math.sqrt(gx * gx + gy * gy + gz * gz)
                if gm > 1e-12:
                    grad[c] = [gx / gm, gy / gm, gz / gm]
    # f = ε h (N × ω)
    fx = [0.0] * (nx_ * ny_ * nz_)
    fy = [0.0] * (nx_ * ny_ * nz_)
    fz = [0.0] * (nx_ * ny_ * nz_)
    scale = epsilon * fine.dx
    for c in range(nx_ * ny_ * nz_):
        nxn, nyn, nzn = grad[c]
        ox, oy, oz = wx[c], wy[c], wz[c]
        fx[c] = scale * (nyn * oz - nzn * oy)
        fy[c] = scale * (nzn * ox - nxn * oz)
        fz[c] = scale * (nxn * oy - nyn * ox)
    # 单元中心力平均到面（确定性的邻接平均），再积分一个力步
    for k in range(nz_):
        for j in range(ny_):
            for i in range(nx_ + 1):
                a = fx[fine.ci(clamp(i - 1, 0, nx_ - 1), j, k)]
                b = fx[fine.ci(clamp(i, 0, nx_ - 1), j, k)]
                fine.u[fine.iu(i, j, k)] += 0.5 * (a + b) * dt
    for k in range(nz_):
        for j in range(ny_ + 1):
            for i in range(nx_):
                a = fy[fine.ci(i, clamp(j - 1, 0, ny_ - 1), k)]
                b = fy[fine.ci(i, clamp(j, 0, ny_ - 1), k)]
                fine.v[fine.iv(i, j, k)] += 0.5 * (a + b) * dt
    for k in range(nz_ + 1):
        for j in range(ny_):
            for i in range(nx_):
                a = fz[fine.ci(i, j, clamp(k - 1, 0, nz_ - 1))]
                b = fz[fine.ci(i, j, clamp(k, 0, nz_ - 1))]
                fine.w[fine.iw(i, j, k)] += 0.5 * (a + b) * dt

    enstrophy_after = enstrophy(fine)
    return {
        "fine": fine,
        "trilinear_reference": tri,
        "factor": f,
        "enstrophy_trilinear": enstrophy_trilinear,
        "enstrophy_kernel_before_confinement": enstrophy_before,
        "enstrophy_after_confinement": enstrophy_after,
        "vorticity_recovered": enstrophy_after - enstrophy_trilinear,
        "kernel": "catmull_rom_4point+vorticity_confinement",
    }


# ---------------------------------------------------------------------------
# 6. 修复⑤：体积纹理栅栏（三缓冲）
# ---------------------------------------------------------------------------


class TextureStall(RuntimeError):
    """三缓冲全部在飞、栅栏超时仍无可用槽位。"""


class VolumeTextureRing:
    """三缓冲体积纹理环 + 显式栅栏状态机。

    槽位状态：
    - ``unused``  栅栏已 signal，CPU 可写入；
    - ``in_flight`` CPU 已写入并发布，栅栏 unsignal，GPU 可能正在采样，
      CPU 禁止再写（写了就是撕裂）；
    - ``ready``   GPU 采样完成、栅栏 signal，可供 present 采样。

    不变量：任何时刻被 :meth:`sample` 返回的槽位绝不会同时被
    :meth:`acquire` 交给 CPU 写入。
    """

    def __init__(self, slots=3):
        self.slots = [
            {"id": s, "state": "unused", "fence_signaled": True,
             "data": None, "frame": -1}
            for s in range(slots)
        ]
        self.history = []
        self.waits = 0
        self.timeouts = 0

    def acquire(self, frame, timeout_ticks=2):
        """取一个可写槽位；全部在飞则等栅栏，超时抛 TextureStall。"""
        for slot in self.slots:
            if slot["state"] == "unused" and slot["fence_signaled"]:
                self.history.append({"frame": frame, "op": "acquire",
                                     "slot": slot["id"], "waited": 0})
                return slot
        # 模拟栅栏等待：最多 timeout_ticks 个 GPU tick
        for tick in range(1, timeout_ticks + 1):
            self.advance_gpu()
            self.waits += 1
            for slot in self.slots:
                if slot["state"] == "unused" and slot["fence_signaled"]:
                    self.history.append({"frame": frame, "op": "acquire",
                                         "slot": slot["id"], "waited": tick})
                    return slot
        self.timeouts += 1
        raise TextureStall(
            f"帧 {frame}：{len(self.slots)} 个体积纹理全部在飞，"
            "栅栏等待超时（应走 fallback_smoke 复用上一就绪帧）"
        )

    def publish(self, slot, data, frame):
        """发布：槽位进入在飞状态，栅栏置 unsignal，CPU 写权限收回。"""
        assert slot["state"] == "unused" and slot["fence_signaled"]
        slot["data"] = data
        slot["frame"] = frame
        slot["state"] = "in_flight"
        slot["fence_signaled"] = False
        self.history.append({"frame": frame, "op": "publish", "slot": slot["id"]})

    def advance_gpu(self):
        """模拟 GPU 完成一帧采样：最老的在飞槽位栅栏 signal。"""
        for slot in self.slots:
            if slot["state"] == "in_flight":
                slot["state"] = "ready"
                slot["fence_signaled"] = True
                self.history.append({"op": "gpu_signal", "slot": slot["id"],
                                     "frame": slot["frame"]})
                return slot
        return None

    def sample(self):
        """返回最新就绪槽位；绝不返回在飞（可能正被撕裂写入）的槽位。"""
        best = None
        for slot in self.slots:
            if slot["state"] == "ready" and slot["fence_signaled"]:
                if best is None or slot["frame"] > best["frame"]:
                    best = slot
        return best

    def release(self, slot):
        """present 完成后归还为可写。"""
        if slot is not None and slot["state"] == "ready":
            slot["state"] = "unused"


def volume_texture_fence(frames=None):
    """修复⑤入口：脚本化演示三缓冲栅栏，含 GPU 拖慢导致的等待与超时。"""
    if frames is None or isinstance(frames, int):
        frames = 6
    ring = VolumeTextureRing(slots=3)
    log = []
    stall_frames = []
    for frame in range(frames):
        try:
            # 前 4 帧故意不推进 GPU，制造在飞积压
            if frame >= 4:
                ring.advance_gpu()
            slot = ring.acquire(frame, timeout_ticks=1)
            ring.publish(slot, {"frame": frame, "snapshot": f"volume#{frame}"}, frame)
            sampled = ring.sample()
            log.append({
                "frame": frame,
                "written_slot": slot["id"],
                "sampled_slot": None if sampled is None else sampled["id"],
                "torn": (sampled is not None and sampled["id"] == slot["id"]),
            })
        except TextureStall as exc:
            stall_frames.append(frame)
            log.append({"frame": frame, "stall": True, "reason": str(exc),
                        "fallback": "reuse_last_ready_frame"})
            # 降级：推进 GPU 并复用上一就绪帧
            ring.advance_gpu()
    # 不变量校验：任何采样到的槽位都不是当帧正在写入的槽位
    no_torn = all(not e.get("torn", False) for e in log)
    return {
        "frames": frames,
        "log": log,
        "stall_frames": stall_frames,
        "waits": ring.waits,
        "timeouts": ring.timeouts,
        "no_tearing_invariant_held": no_torn,
        "ring": ring,
    }


# ---------------------------------------------------------------------------
# 7. 修复⑥：归约定序
# ---------------------------------------------------------------------------


def smoke_reduction_order(values=None):
    """演示并固化归约定序策略。

    - ``canonical``：规范单元序左到右累加（全模块统一入口）；
    - ``permuted``：按确定性 LCG 洗牌后的次序累加；
    - ``chunked_k*``：模拟 k 路线程分块归约（块内有序、块间再求和）。
    浮点加法不结合，重排会产生舍入漂移；本函数如实暴露漂移量，并验证
    规范序在任意次重复下逐位一致 —— 模拟器只允许走规范序。
    """
    if values is None or isinstance(values, int):
        # 跨数量级的确定性数据，重排时舍入差异可被观测
        rng = DeterministicRNG(2026)
        values = []
        for i in range(4096):
            mag = 1e6 if i % 97 == 0 else (1e-3 if i % 53 == 0 else 1.0)
            values.append(mag * (0.5 + rng.unit()))

    canonical_r1 = ordered_sum(values)
    canonical_r2 = ordered_sum(values)  # 第二次：必须逐位相同

    rng = DeterministicRNG(777)
    perm = rng.permutation(len(values))
    permuted = 0.0
    for idx in perm:
        permuted += values[idx]

    chunked = {}
    for k in (2, 4, 8):
        partials = [0.0] * k
        for i, x in enumerate(values):
            partials[i % k] += x
        chunked[f"chunked_k{k}"] = ordered_sum(partials)

    drifts = {name: abs(canonical_r1 - val)
              for name, val in [("permuted", permuted), *chunked.items()]}
    return {
        "n": len(values),
        "canonical": canonical_r1,
        "canonical_repeat": canonical_r2,
        "canonical_bit_stable": canonical_r1 == canonical_r2,
        "permuted": permuted,
        **chunked,
        "unordered_drift": drifts,
        "policy": "所有流体归约强制 ordered_sum 规范单元序，禁止分块重排",
    }


# ---------------------------------------------------------------------------
# 8. 流水线：装载 / 平流 / 压力投影 / 呈现
# ---------------------------------------------------------------------------


def _coerce_n(x, default=12):
    if isinstance(x, FluidState):
        return x
    if isinstance(x, int) and x >= 4:
        return x
    return default


def load_smoke(x=None, n=12, seed=1234):
    """装载初始场景：底部烟羽 + 向上浮力速度场 + 薄板障碍 + 封闭房间。"""
    if isinstance(x, FluidState):
        return x.clone()
    if isinstance(x, int) and x >= 4:
        n = x
    state = FluidState(n, n, n, 1.0)
    state.seed = seed
    ncells = n * n * n
    state.density = [0.0] * ncells
    state.pressure = [0.0] * ncells
    state.u = [0.0] * ((n + 1) * n * n)
    state.v = [0.0] * (n * (n + 1) * n)
    state.w = [0.0] * (n * n * (n + 1))

    rng = DeterministicRNG(seed)
    # 底部两层烟羽，居中，带确定性微扰
    for k in range(n):
        for j in (0, 1):
            for i in range(n):
                radial = ((i - n / 2) ** 2 + (k - n / 2) ** 2)
                if radial <= (n / 3.0) ** 2:
                    state.density[state.ci(i, j, k)] = 1.0 + 0.05 * (rng.unit() - 0.5)
    # 初始向上速度（平滑剖面），让低帧率大 dt 场景天然具有高超库朗数
    for k in range(n):
        for j in range(n + 1):
            for i in range(n):
                radial = ((i - n / 2) ** 2 + (k - n / 2) ** 2)
                prof = max(0.0, 1.0 - radial / ((n / 2.5) ** 2))
                state.v[state.iv(i, j, k)] = 1.2 * prof
    return state


def build_default_mask(n):
    """默认障碍：中部薄隔板 + 角落封闭房间（薄壳）。"""
    mask = VersionedMask(n, n, n)
    slab = [(i, n // 2, k) for i in range(n // 4, 3 * n // 4)
            for k in range(n // 4, 3 * n // 4)]
    room = _room_shell_cells(n, n - 3, 0, n - 3, 3, n // 3, 3)
    mask.set_static(slab + room)
    return mask


def _backtrace_clamped(state, mask, x, y, z, dt_sub, mini_steps=8):
    """面速度自平流用的障碍感知半拉格朗日回扫，返回 ``(px, py, pz, blocked)``。

    沿速度场从面采样点回扫，分 ``mini_steps`` 小段前进，段内速度用零幽灵
    采样（:func:`sample_3d_zero_ghost`，域外速度按 0，与无通量墙一致）：
    - 小段进入固体/域外：``blocked=True``，停在最后一个流体位置，调用方
      把该面速度置零（障碍拦截，墙内永不残留速度）；
    - 否则返回回扫坐标，由调用方做零幽灵三线性采样。

    密度平流不走这里，而走 :func:`advect_smoke` 内的守恒通量形式（CSL）。
    CFL<1 时单步位移不足一个单元，配合细分段，1 单元厚薄板也不会被跨过。
    """
    h = state.dx
    u_dims = (state.nx + 1, state.ny, state.nz)
    v_dims = (state.nx, state.ny + 1, state.nz)
    w_dims = (state.nx, state.ny, state.nz + 1)
    px, py, pz = x, y, z
    seg = dt_sub / mini_steps
    blocked = False
    for _ in range(mini_steps):
        u = sample_3d_zero_ghost(state.u, u_dims, px, py - 0.5 * h, pz - 0.5 * h)
        v = sample_3d_zero_ghost(state.v, v_dims, px - 0.5 * h, py, pz - 0.5 * h)
        w = sample_3d_zero_ghost(state.w, w_dims, px - 0.5 * h, py - 0.5 * h, pz)
        nx_ = px - u * seg
        ny_ = py - v * seg
        nz_ = pz - w * seg
        ci = (int(round(nx_)), int(round(ny_)), int(round(nz_)))
        if mask.is_solid(*ci):
            blocked = True
            break  # 撞固体（含域外）：夹停在上一个流体位置
        px, py, pz = nx_, ny_, nz_
    return px, py, pz, blocked


def advect_smoke(x=None, dt=0.5, mask=None, buoyancy=0.8,
                 cfl=CFL_DEFAULT, max_substeps=MAX_SUBSTEPS_DEFAULT):
    """一个渲染帧的平流：CFL 子步循环 + 障碍感知回扫 + 浮力 + 内部清零。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    if mask is None:
        mask = build_default_mask(state.nx)
    plan = cfl_adaptive_substep(dt, state, cfl, max_substeps)
    n = state.nx
    u_dims = (n + 1, n, n)
    v_dims = (n, n + 1, n)
    w_dims = (n, n, n + 1)

    for step in plan["steps"]:
        dt_sub = step["dt"]
        new_density = [0.0] * len(state.density)
        new_u = state.u.copy()
        new_v = state.v.copy()
        new_w = state.w.copy()

        # --- 密度：守恒半拉格朗日（CSL）通量形式（迎风来源）---
        # 朴素半拉格朗日在无通量墙处会“复制”边界质量（封闭域质量虚增），
        # 中心插值通量在尖锐烟界又会产生负密度过冲。这里用面通量平衡 +
        # 迎风来源：每个面沿速度回扫一个子步，定位到紧邻上游单元取其密度
        # （CFL<1 时回扫位移不足一个单元，上游单元唯一确定）；单元按净
        # 流入更新，固体面/域墙面通量恒为零 → 严格守恒、单调无过冲、
        # 烟不穿墙。
        flux_u = [0.0] * len(state.u)
        flux_v = [0.0] * len(state.v)
        flux_w = [0.0] * len(state.w)
        rdt = dt_sub / state.dx

        def upstream(dim_index, src):
            return clamp(int(round(src)), 0, dim_index - 1)

        for k in range(n):
            for j in range(n):
                for i in range(n + 1):
                    fid = state.iu(i, j, k)
                    if mask.solid_u[fid] or i in (0, n):
                        continue  # 固体面/域墙：零通量
                    vel = state.u[fid]
                    if vel == 0.0:
                        continue
                    si = upstream(n, (i - 0.5) - vel * rdt)
                    flux_u[fid] = vel * state.density[state.ci(si, j, k)]
        for k in range(n):
            for j in range(n + 1):
                for i in range(n):
                    fid = state.iv(i, j, k)
                    if mask.solid_v[fid] or j in (0, n):
                        continue
                    vel = state.v[fid]
                    if vel == 0.0:
                        continue
                    sj = upstream(n, (j - 0.5) - vel * rdt)
                    flux_v[fid] = vel * state.density[state.ci(i, sj, k)]
        for k in range(n + 1):
            for j in range(n):
                for i in range(n):
                    fid = state.iw(i, j, k)
                    if mask.solid_w[fid] or k in (0, n):
                        continue
                    vel = state.w[fid]
                    if vel == 0.0:
                        continue
                    sk = upstream(n, (k - 0.5) - vel * rdt)
                    flux_w[fid] = vel * state.density[state.ci(i, j, sk)]
        # 单元更新：density -= dt/h * (出面通量 - 入面通量)
        for k in range(n):
            for j in range(n):
                for i in range(n):
                    c = state.ci(i, j, k)
                    if mask.solid[c]:
                        continue
                    net = ((flux_u[state.iu(i + 1, j, k)] - flux_u[state.iu(i, j, k)])
                           + (flux_v[state.iv(i, j + 1, k)] - flux_v[state.iv(i, j, k)])
                           + (flux_w[state.iw(i, j, k + 1)] - flux_w[state.iw(i, j, k)]))
                    val = state.density[c] - dt_sub / state.dx * net
                    new_density[c] = val  # 不做负截断：截断会破坏通量守恒

        # 面速度自平流（动量，半拉格朗日）；撞固体/出域的面置零，无通量一致
        for k in range(n):
            for j in range(n):
                for i in range(n + 1):
                    px, py, pz, blocked = _backtrace_clamped(
                        state, mask, float(i), j + 0.5, k + 0.5, dt_sub)
                    new_u[state.iu(i, j, k)] = (
                        sample_3d_zero_ghost(state.u, u_dims, px, py - 0.5, pz - 0.5)
                        if not blocked else 0.0)
        for k in range(n):
            for j in range(n + 1):
                for i in range(n):
                    px, py, pz, blocked = _backtrace_clamped(
                        state, mask, i + 0.5, float(j), k + 0.5, dt_sub)
                    new_v[state.iv(i, j, k)] = (
                        sample_3d_zero_ghost(state.v, v_dims, px - 0.5, py, pz - 0.5)
                        if not blocked else 0.0)
        for k in range(n + 1):
            for j in range(n):
                for i in range(n):
                    px, py, pz, blocked = _backtrace_clamped(
                        state, mask, i + 0.5, j + 0.5, float(k), dt_sub)
                    new_w[state.iw(i, j, k)] = (
                        sample_3d_zero_ghost(state.w, w_dims, px - 0.5, py - 0.5, pz)
                        if not blocked else 0.0)

        # 浮力：v += dt * b * density（单元中心密度平均到 y 面）
        if buoyancy > 0.0:
            for k in range(n):
                for j in range(n + 1):
                    for i in range(n):
                        d0 = state.density[state.ci(i, clamp(j - 1, 0, n - 1), k)]
                        d1 = state.density[state.ci(i, clamp(j, 0, n - 1), k)]
                        new_v[state.iv(i, j, k)] += buoyancy * 0.5 * (d0 + d1) * dt_sub

        state.density, state.u, state.v, state.w = new_density, new_u, new_v, new_w
        # 修复③：每个子步后清墙内残留；并强制域墙零通量保持总通量守恒
        interior_velocity_clear(state, mask)
        enforce_domain_no_flux(state)
        state.time += dt_sub

    state.frame += 1
    return state, plan


def project_pressure(x=None, mask=None, iterations=12, queue=None):
    """压力投影（Jacobi），固体感知边界 + 异步队列掩码版本校验。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    if mask is None:
        mask = build_default_mask(state.nx)
    if queue is None:
        queue = AsyncProjectionQueue()
    n, h = state.nx, state.dx

    events = []
    job = queue.dispatch(mask)
    try:
        queue.consume(job, mask)
    except StaleMaskError as exc:  # 旧掩码：重建通量后重派（修复②的运行时路径）
        events.append({"event": "stale_rejected", "reason": str(exc)})
        mask._rebuild_flux()
        mask.flux_version += 1
        job = queue.dispatch(mask)
        queue.consume(job, mask)
        events.append({"event": "redispatch_ok", "job": job.job_id})

    solid = mask.solid
    # 投影前确保封闭域总通量守恒（固体面 + 域外面均为零通量）
    interior_velocity_clear(state, mask)
    enforce_domain_no_flux(state)
    # 初始散度（仅流体单元；固体面/域外面速度已被清零）
    div = [0.0] * (n * n * n)
    for k in range(n):
        for j in range(n):
            for i in range(n):
                c = state.ci(i, j, k)
                if solid[c]:
                    continue
                du = (state.u[state.iu(i + 1, j, k)] - state.u[state.iu(i, j, k)]) / h
                dv = (state.v[state.iv(i, j + 1, k)] - state.v[state.iv(i, j, k)]) / h
                dw = (state.w[state.iw(i, j, k + 1)] - state.w[state.iw(i, j, k)]) / h
                div[c] = du + dv + dw
    div_before = sum(abs(d) for d in div)

    # 红黑 Gauss-Seidel 求解 ∇²p = ∇·u，无通量（Neumann）边界。
    # 无通量面（贴固体/域外）的压力梯度恒为零，对离散拉普拉斯无贡献，
    # 分母只数“活动流体邻居面数”。红黑两阶段各自按规范单元序原地更新：
    # 同色单元互不相邻、可并行，且更新次序固定 → 结果逐位可复现；
    # 相比 Jacobi 收敛约快一倍，且无需额外缓冲。
    p = [0.0] * (n * n * n)
    h2 = h * h
    neighbors = ((-1, 0, 0), (1, 0, 0), (0, -1, 0),
                 (0, 1, 0), (0, 0, -1), (0, 0, 1))
    for _ in range(iterations):
        for color in (0, 1):
            for k in range(n):
                for j in range(n):
                    for i in range(n):
                        if (i + j + k) & 1 != color:
                            continue
                        c = state.ci(i, j, k)
                        if solid[c]:
                            continue
                        acc = 0.0
                        active = 0
                        for (di, dj, dk) in neighbors:
                            ni, nj, nk = i + di, j + dj, k + dk
                            if not state.inside(ni, nj, nk) or solid[state.ci(ni, nj, nk)]:
                                continue  # 无通量面：梯度=0，不进入算子
                            acc += p[state.ci(ni, nj, nk)]
                            active += 1
                        if active > 0:
                            p[c] = (acc - div[c] * h2) / active
    state.pressure = p

    # 速度修正：逐面去重更新；贴固体面/域外面是无通量边界，保持零不动。
    dt_ref = 1.0
    for k in range(n):
        for j in range(n):
            for i in range(n):
                # u(i,j,k)：面左侧单元 (i-1,j,k)，右侧 (i,j,k)
                left_in = state.inside(i - 1, j, k)
                right_in = state.inside(i, j, k)
                if (left_in and right_in
                        and not solid[state.ci(i - 1, j, k)]
                        and not solid[state.ci(i, j, k)]):
                    state.u[state.iu(i, j, k)] -= (
                        dt_ref / h * (p[state.ci(i, j, k)]
                                      - p[state.ci(i - 1, j, k)]))
                # v(i,j,k)：下侧 (i,j-1,k)，上侧 (i,j,k)
                down_in = state.inside(i, j - 1, k)
                up_in = state.inside(i, j, k)
                if (down_in and up_in
                        and not solid[state.ci(i, j - 1, k)]
                        and not solid[state.ci(i, j, k)]):
                    state.v[state.iv(i, j, k)] -= (
                        dt_ref / h * (p[state.ci(i, j, k)]
                                      - p[state.ci(i, j - 1, k)]))
                # w(i,j,k)：后侧 (i,j,k-1)，前侧 (i,j,k)
                back_in = state.inside(i, j, k - 1)
                front_in = state.inside(i, j, k)
                if (back_in and front_in
                        and not solid[state.ci(i, j, k - 1)]
                        and not solid[state.ci(i, j, k)]):
                    state.w[state.iw(i, j, k)] -= (
                        dt_ref / h * (p[state.ci(i, j, k)]
                                      - p[state.ci(i, j, k - 1)]))
    interior_velocity_clear(state, mask)

    div_after = 0.0
    for k in range(n):
        for j in range(n):
            for i in range(n):
                c = state.ci(i, j, k)
                if solid[c]:
                    continue
                du = (state.u[state.iu(i + 1, j, k)] - state.u[state.iu(i, j, k)]) / h
                dv = (state.v[state.iv(i, j + 1, k)] - state.v[state.iv(i, j, k)]) / h
                dw = (state.w[state.iw(i, j, k + 1)] - state.w[state.iw(i, j, k)]) / h
                div_after += abs(du + dv + dw)

    return {
        "state": state,
        "mask": mask,
        "mask_version": mask.version,
        "flux_version": mask.flux_version,
        "divergence_before": div_before,
        "divergence_after": div_after,
        "iterations": iterations,
        "events": events,
    }


def present_smoke(x=None):
    """把当前密度场经三缓冲栅栏呈现为一帧（修复⑤的流水线接入）。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    if state.ring is None:
        state.ring = VolumeTextureRing(slots=3)
    ring = state.ring
    fallback_used = False
    try:
        slot = ring.acquire(state.frame, timeout_ticks=2)
    except TextureStall:
        fallback_used = True
        ring.advance_gpu()
        slot = ring.acquire(state.frame, timeout_ticks=2)
    snapshot = state.density.copy()
    ring.publish(slot, snapshot, state.frame)
    sampled = ring.sample()
    descriptor = {
        "frame": state.frame,
        "slot": slot["id"],
        "fence_signaled_when_sampled": sampled["fence_signaled"] if sampled else None,
        "sampled_slot": None if sampled is None else sampled["id"],
        "fallback_used": fallback_used,
        "mass_on_present": ordered_sum(snapshot),
    }
    if sampled is not None:
        ring.release(sampled)
    return descriptor


# ---------------------------------------------------------------------------
# 9. 校验 / 指标 / 审计 / 降级 / 确定性
# ---------------------------------------------------------------------------


def validate_smoke(x=None, mask=None):
    """完整性校验：有限值、墙内无烟无速度、掩码与通量版本一致。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    if mask is None:
        mask = build_default_mask(state.nx)
    problems = []

    for name, arr in (("density", state.density), ("u", state.u),
                      ("v", state.v), ("w", state.w), ("pressure", state.pressure)):
        for idx, val in enumerate(arr):
            if not math.isfinite(val):
                problems.append(f"{name}[{idx}] 非有限值 {val}")
                break

    n = state.nx
    smoke_in_wall = 0
    for c in range(n * n * n):
        if mask.solid[c] and state.density[c] != 0.0:
            smoke_in_wall += 1
    if smoke_in_wall:
        problems.append(f"{smoke_in_wall} 个固体单元内残留烟雾密度")

    dirty_faces = 0
    for k in range(n):
        for j in range(n):
            for i in range(n):
                if not mask.solid[state.ci(i, j, k)]:
                    continue
                for idx in (state.iu(i, j, k), state.iu(i + 1, j, k)):
                    if state.u[idx] != 0.0:
                        dirty_faces += 1
                for idx in (state.iv(i, j, k), state.iv(i, j + 1, k)):
                    if state.v[idx] != 0.0:
                        dirty_faces += 1
                for idx in (state.iw(i, j, k), state.iw(i, j, k + 1)):
                    if state.w[idx] != 0.0:
                        dirty_faces += 1
    if dirty_faces:
        problems.append(f"{dirty_faces} 个固体面残留非零速度")

    # 域墙无通量
    boundary_leak = 0.0
    for j in range(n):
        for k in range(n):
            boundary_leak += abs(state.u[state.iu(0, j, k)])
            boundary_leak += abs(state.u[state.iu(n, j, k)])
    if boundary_leak > 0.0:
        problems.append("域边界 x 面出现非零通量")

    # 通量面标志必须与当前障碍几何一致（旧掩码漏烟的根因检查）
    geometry_in_sync = mask.flux_matches_geometry()
    if not geometry_in_sync:
        problems.append("固体面通量标志与障碍几何不一致（掩码已过期）")

    return {
        "ok": not problems,
        "problems": problems,
        "mask_version": mask.version,
        "flux_version": mask.flux_version,
        "flux_in_sync": geometry_in_sync,
        "cells": n ** 3,
    }


def metrics_smoke(x=None, mask=None):
    """关键物理指标，全部定序归约。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    if mask is None:
        mask = build_default_mask(state.nx)
    mass = ordered_sum(state.density)
    vmax = 0.0
    for arr in (state.u, state.v, state.w):
        for val in arr:
            a = abs(val)
            if a > vmax:
                vmax = a
    plan = cfl_adaptive_substep(1.0, state)
    return {
        "mass": mass,
        "v_max": vmax,
        "enstrophy": enstrophy(state),
        "cfl_for_unit_dt": plan["max_local_cfl"],
        "substeps_for_unit_dt": plan["substeps"],
        "pressure_peak": max((abs(p) for p in state.pressure), default=0.0),
    }


def fallback_smoke(x=None):
    """三类安全降级，返回触发证据。"""
    state = x if isinstance(x, FluidState) else load_smoke(x)
    n = state.nx
    report = {"fallbacks": []}

    # 1) CFL 子步触顶 → 速度限幅到最大允许库朗数
    big_dt = 10.0
    plan = cfl_adaptive_substep(big_dt, state, cfl=0.5, max_substeps=4)
    if plan["clipped"]:
        target = 0.5 * state.dx / plan["dt_sub"]
        scaled = 0
        for arr in (state.u, state.v, state.w):
            for idx in range(len(arr)):
                if abs(arr[idx]) > target:
                    arr[idx] = target if arr[idx] > 0 else -target
                    scaled += 1
        replan = cfl_adaptive_substep(big_dt, state, 0.5, 4)
        report["fallbacks"].append({
            "type": "velocity_clamp",
            "clamped_components": scaled,
            "cfl_after": replan["max_local_cfl"],
            "clipped_after": replan["clipped"],
        })

    # 2) 纹理栅栏超时 → 推进 GPU 释放最老在飞槽位、复用上一就绪帧
    ring = VolumeTextureRing(slots=2)
    s0 = ring.acquire(0)
    ring.publish(s0, {"frame": 0}, 0)
    s1 = ring.acquire(1)
    ring.publish(s1, {"frame": 1}, 1)
    stall = False
    reused = None
    try:
        ring.acquire(2, timeout_ticks=0)  # 两槽全在飞，立即判定超时
    except TextureStall:
        stall = True
        # 降级动作：等 GPU 完成最老一帧 → 该槽位变 ready → 安全复用
        ring.advance_gpu()
        reused = ring.sample()
    report["fallbacks"].append({
        "type": "texture_reuse_last_ready",
        "stall_detected": stall,
        "stall_handled": stall and reused is not None,
        "reused_frame": None if reused is None else reused["frame"],
    })

    # 3) 投影掩码过期 → 重建通量并重派
    mask = build_default_mask(n)
    queue = AsyncProjectionQueue()
    job = queue.dispatch(mask)
    pending = mask.begin_move()
    pending[mask.ci(1, n // 2, 1)] = 1
    mask.commit_move()
    stale = False
    try:
        queue.consume(job, mask)
    except StaleMaskError:
        stale = True
    mask._rebuild_flux()
    mask.flux_version += 1
    new_job = queue.dispatch(mask)
    queue.consume(new_job, mask)
    report["fallbacks"].append({
        "type": "projection_redispatch",
        "stale_detected": stale,
        "redispatch_version": mask.version,
    })
    report["all_handled"] = all(
        (f["type"] == "velocity_clamp" and not f["clipped_after"])
        or (f["type"] == "texture_reuse_last_ready" and f["stall_handled"])
        or (f["type"] == "projection_redispatch"
            and f["stale_detected"] and f["redispatch_version"] is not None)
        for f in report["fallbacks"]
    )
    return report


def determinism_smoke(x=None, frames=3, dt=0.4):
    """同种子两次完整模拟逐位比对（含上采样与归约）。"""
    n = _coerce_n(x, 8)

    def run():
        state = load_smoke(n, n=n)
        mask = build_default_mask(n)
        for _ in range(frames):
            state, _ = advect_smoke(state, dt, mask)
            project_pressure(state, mask, iterations=6)
        up = upsample_vorticity_keep(load_smoke(n, n=n), factor=2)
        return state, up["fine"]

    a, a_fine = run()
    b, b_fine = run()
    first_diff = None
    for name, xa, xb in (
        ("density", a.density, b.density),
        ("u", a.u, b.u),
        ("v", a.v, b.v),
        ("w", a.w, b.w),
        ("fine_density", a_fine.density, b_fine.density),
    ):
        for idx, (p, q) in enumerate(zip(xa, xb)):
            if p != q:
                first_diff = {"field": name, "index": idx, "a": p, "b": q}
                break
        if first_diff:
            break
    reduction = smoke_reduction_order(list(range(1, 513)))
    return {
        "bit_identical": first_diff is None,
        "first_difference": first_diff,
        "frames": frames,
        "reduction_canonical_stable": reduction["canonical_bit_stable"],
    }


def audit_smoke(x=None):
    """端到端审计：把题目五个症状逐一对照修复证据。"""
    n = 8
    state = load_smoke(n, n=n)
    mask = build_default_mask(n)
    report = {"symptoms": []}

    # 症状1：低帧率大 dt 穿薄板 → 自适应子步 + 回扫夹停
    tunnel = _tunneling_check(n)
    report["symptoms"].append({
        "symptom": "低帧率烟柱一步穿过薄障碍",
        "fix": "cfl_adaptive_substep + 障碍感知回扫",
        "evidence": tunnel,
        "passed": tunnel["density_behind_slab"] == 0.0
        and tunnel["plan"]["max_local_cfl"] <= tunnel["plan"]["cfl_limit"] + 1e-12,
    })

    # 症状2：异步投影用旧掩码漏烟 → 版本拒绝+重派
    mv = obstacle_mask_version(mask)
    report["symptoms"].append({
        "symptom": "移动障碍后压力投影仍用旧通量掩码",
        "fix": "obstacle_mask_version",
        "evidence": {"stale_rejected": mv["stale_rejected"],
                     "redispatch_ok": mv["redispatch_ok"]},
        "passed": mv["stale_rejected"] and mv["redispatch_ok"],
    })

    # 症状3：墙内残留速度 → 内部清零
    state2 = load_smoke(n, n=n)
    mask2 = build_default_mask(n)
    pending = mask2.begin_move()
    pending[mask2.ci(2, 2, 2)] = 1  # 新墙盖在有烟有速度的流体单元上
    mask2.commit_move()
    cleared = interior_velocity_clear(state2, mask2)
    validation = validate_smoke(state2, mask2)
    report["symptoms"].append({
        "symptom": "障碍内部残留上一帧速度，烟卡墙内打转喷出",
        "fix": "interior_velocity_clear",
        "evidence": {"cleared": cleared, "validate_ok": validation["ok"]},
        "passed": validation["ok"],
    })

    # 症状4：三线性上采样丢涡、块状伪影、两次模拟不一致
    up = upsample_vorticity_keep(load_smoke(n, n=n), factor=2)
    det = determinism_smoke(n, frames=2)
    report["symptoms"].append({
        "symptom": "粗网格涡度丢失、细网格块状伪影、形状不可复现",
        "fix": "upsample_vorticity_keep + smoke_reduction_order",
        "evidence": {
            "enstrophy_trilinear": up["enstrophy_trilinear"],
            "enstrophy_after": up["enstrophy_after_confinement"],
            "vorticity_recovered": up["vorticity_recovered"],
            "bit_identical_runs": det["bit_identical"],
        },
        "passed": up["enstrophy_after_confinement"] >= up["enstrophy_trilinear"]
        and det["bit_identical"],
    })

    # 症状5：三缓冲复用撕裂 → 栅栏
    fence = volume_texture_fence(6)
    report["symptoms"].append({
        "symptom": "GPU 采样中 CPU 覆写体积纹理，画面撕裂",
        "fix": "volume_texture_fence",
        "evidence": {"timeouts": fence["timeouts"],
                     "no_tearing": fence["no_tearing_invariant_held"]},
        "passed": fence["no_tearing_invariant_held"],
    })

    report["all_passed"] = all(s["passed"] for s in report["symptoms"])
    return report


def _tunneling_check(n):
    """专项：高速烟柱 + 大 dt + 薄板，断言板后无烟（无隧道效应）。"""
    state = load_smoke(n, n=n)
    # 静止、均匀高速上升场，烟只放在薄板正下方
    state.v = [0.0] * len(state.v)
    state.density = [0.0] * len(state.density)
    slab_y = n // 2
    for k in range(n):
        for j in range(n):
            for i in range(n):
                state.v[state.iv(i, j, k)] = 3.0  # 单帧 dt=1 → 名义 CFL=3
    for k in range(n // 4, 3 * n // 4):
        for i in range(n // 4, 3 * n // 4):
            state.density[state.ci(i, slab_y - 1, k)] = 1.0

    mask = VersionedMask(n, n, n)
    slab = [(i, slab_y, k) for i in range(n // 4, 3 * n // 4)
            for k in range(n // 4, 3 * n // 4)]
    mask.set_static(slab)

    plan = cfl_adaptive_substep(1.0, state, cfl=0.5, max_substeps=16)
    state, _ = advect_smoke(state, 1.0, mask, buoyancy=0.0,
                            cfl=0.5, max_substeps=16)
    behind = 0.0
    for k in range(n // 4, 3 * n // 4):
        for j in range(slab_y + 1, n):
            for i in range(n // 4, 3 * n // 4):
                behind += state.density[state.ci(i, j, k)]
    return {
        "density_behind_slab": behind,
        "nominal_single_step_cfl": 3.0,
        "plan": {"substeps": plan["substeps"],
                 "max_local_cfl": plan["max_local_cfl"],
                 "cfl_limit": plan["cfl_limit"]},
    }
