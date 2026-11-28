"""六个修复的物理/工程不变量专项测试。

契约测试 ``test_smoke.py`` 只验证入口返回非 None；这里针对题目列出的
六个症状，断言可观测的修复证据：

1. CFL 自适应子步：任意帧 dt 下局部库朗数不越限，烟不穿过薄板；
2. 障碍掩码版本：异步投影消费旧掩码被拒、按新掩码重派成功；
3. 内部速度清零：新墙覆盖的流体单元内速度/密度全部归零；
4. 上采样涡度保持：有限核 + 涡量约束的拟涡能不低于三线性，且可复现；
5. 体积纹理栅栏：被采样槽位绝不与当帧写入槽位重叠（无撕裂）；
6. 归约定序：规范序逐位稳定，两次完整模拟逐位相同。

另含平流质量守恒、压力投影降散度、域墙零通量等底层不变量。
"""

import pytest

import graphics.smoke as mod


# --- 修复①：库朗数自适应子步 + 障碍感知回扫 ---

def test_cfl_never_exceeds_limit_even_for_huge_dt():
    state = mod.load_smoke(10, n=10)
    plan = mod.cfl_adaptive_substep(10.0, state, cfl=0.5, max_substeps=64)
    assert plan["max_local_cfl"] <= 0.5 + 1e-12
    assert plan["substeps"] >= 2
    # 触顶时如实上报 clipped，交给 fallback 限幅
    clipped = mod.cfl_adaptive_substep(1000.0, state, cfl=0.5, max_substeps=4)
    assert clipped["clipped"] is True


def test_smoke_does_not_tunnel_through_thin_slab():
    result = mod._tunneling_check(10)
    # 名义单步 CFL=3（必然穿板的恶劣条件），自适应子步后板后无烟
    assert result["density_behind_slab"] == 0.0
    assert result["plan"]["max_local_cfl"] <= result["plan"]["cfl_limit"] + 1e-12
    assert result["plan"]["substeps"] >= 6


# --- 修复②：障碍掩码版本 ---

def test_stale_mask_rejected_and_redispatched():
    report = mod.obstacle_mask_version()
    assert report["stale_rejected"] is True
    assert report["redispatch_ok"] is True
    # 每次移动都推进几何版本，通量重建推进通量版本
    assert report["mask_version"] >= 2
    assert report["flux_version"] >= 2


def test_projection_uses_current_mask_after_obstacle_moves():
    n = 8
    mask = mod.build_default_mask(n)
    queue = mod.AsyncProjectionQueue()
    stale_job = queue.dispatch(mask)
    pending = mask.begin_move()
    pending[mask.ci(2, n // 2, 2)] = 1
    mask.commit_move()
    with pytest.raises(mod.StaleMaskError):
        queue.consume(stale_job, mask)
    fresh = queue.dispatch(mask)
    queue.consume(fresh, mask)  # 不抛异常即版本一致


def test_flux_geometry_consistency_detects_stale_boundary():
    # 正常提交移动会重建通量 → 几何与面标志一致
    n = 8
    mask = mod.VersionedMask(n, n, n)
    mask.set_static([(4, 4, 4)])
    assert mask.flux_matches_geometry() is True
    # 直接篡改几何而不重建通量 → 一致性检查必须报警
    mask.solid[mask.ci(2, 2, 2)] = 1
    assert mask.flux_matches_geometry() is False


# --- 修复③：障碍内部速度清零 ---

def test_interior_velocity_and_density_cleared_inside_new_wall():
    n = 8
    state = mod.load_smoke(n, n=n)
    mask = mod.build_default_mask(n)
    target = (2, 2, 2)
    pending = mask.begin_move()
    pending[mask.ci(*target)] = 1
    mask.commit_move()
    mod.interior_velocity_clear(state, mask)
    i, j, k = target
    assert state.density[state.ci(i, j, k)] == 0.0
    # 该单元六个邻接面（在各自面数组中的索引）必须全部为零
    solid_face_values = (
        state.u[state.iu(i, j, k)], state.u[state.iu(i + 1, j, k)],
        state.v[state.iv(i, j, k)], state.v[state.iv(i, j + 1, k)],
        state.w[state.iw(i, j, k)], state.w[state.iw(i, j, k + 1)],
    )
    assert all(value == 0.0 for value in solid_face_values)
    validation = mod.validate_smoke(state, mask)
    assert validation["ok"] is True


def test_interior_velocity_clear_integer_entry_point():
    # 契约入口 interior_velocity_clear(1) 必须可独立运行
    report = mod.interior_velocity_clear(1)
    assert report["cleared_faces"] >= 0
    assert "mask_version" in report


# --- 修复④：上采样涡度保持 ---

def test_upsample_preserves_vorticity_better_than_trilinear():
    up = mod.upsample_vorticity_keep(mod.load_smoke(8, n=8), factor=2)
    assert up["enstrophy_after_confinement"] >= up["enstrophy_trilinear"]
    assert up["vorticity_recovered"] > 0.0
    fine = up["fine"]
    assert fine.nx == 16 and fine.ny == 16 and fine.nz == 16


def test_upsample_is_deterministic():
    a = mod.upsample_vorticity_keep(mod.load_smoke(8, n=8), factor=2)
    b = mod.upsample_vorticity_keep(mod.load_smoke(8, n=8), factor=2)
    assert a["fine"].density == b["fine"].density
    assert a["fine"].u == b["fine"].u


# --- 修复⑤：体积纹理栅栏 ---

def test_texture_fence_never_returns_slot_being_written():
    report = mod.volume_texture_fence(8)
    assert report["no_tearing_invariant_held"] is True
    for entry in report["log"]:
        if "written_slot" in entry and entry["sampled_slot"] is not None:
            assert entry["sampled_slot"] != entry["written_slot"]


def test_texture_fence_stall_is_signaled_not_silently_overwritten():
    report = mod.volume_texture_fence(6)
    # 前几帧 GPU 不推进必然耗尽三缓冲，应显式上报 stall 而非覆写
    assert len(report["stall_frames"]) >= 1
    assert report["timeouts"] >= 1


# --- 修复⑥：归约定序 + 确定性 ---

def test_ordered_sum_is_bit_stable():
    report = mod.smoke_reduction_order(1)
    assert report["canonical"] == report["canonical_repeat"]
    assert report["canonical_bit_stable"] is True


def test_two_runs_are_bit_identical():
    det = mod.determinism_smoke(8, frames=3)
    assert det["bit_identical"] is True
    assert det["first_difference"] is None


# --- 底层物理不变量 ---

def test_advection_conserves_mass_in_empty_domain():
    n = 10
    state = mod.load_smoke(n, n=n)
    empty = mod.VersionedMask(n, n, n)
    mass0 = mod.ordered_sum(state.density)
    for _ in range(5):
        state, _ = mod.advect_smoke(state, 0.5, empty, buoyancy=0.0)
    mass1 = mod.ordered_sum(state.density)
    assert abs(mass1 - mass0) / mass0 < 1e-9
    assert min(state.density) >= 0.0  # 单调无过冲


def test_no_smoke_inside_obstacles_after_advection():
    n = 10
    state = mod.load_smoke(n, n=n)
    mask = mod.build_default_mask(n)
    state, _ = mod.advect_smoke(state, 0.6, mask, buoyancy=0.5)
    in_wall = sum(state.density[c] for c in range(n ** 3) if mask.solid[c])
    assert in_wall == 0.0


def test_pressure_projection_reduces_divergence():
    n = 10
    state = mod.load_smoke(n, n=n)
    mask = mod.build_default_mask(n)
    state, _ = mod.advect_smoke(state, 0.6, mask)
    report = mod.project_pressure(state, mask, iterations=25)
    assert report["divergence_after"] < report["divergence_before"]
    assert report["divergence_after"] / report["divergence_before"] < 0.5


def test_domain_walls_have_zero_flux():
    n = 8
    state = mod.load_smoke(n, n=n)
    mask = mod.VersionedMask(n, n, n)
    state, _ = mod.advect_smoke(state, 0.6, mask)
    mod.enforce_domain_no_flux(state)
    for j in range(n):
        for k in range(n):
            assert state.u[state.iu(0, j, k)] == 0.0
            assert state.u[state.iu(n, j, k)] == 0.0


def test_fallback_paths_all_handled():
    report = mod.fallback_smoke(8)
    assert report["all_handled"] is True
    kinds = {f["type"] for f in report["fallbacks"]}
    assert kinds == {"velocity_clamp", "texture_reuse_last_ready",
                     "projection_redispatch"}
