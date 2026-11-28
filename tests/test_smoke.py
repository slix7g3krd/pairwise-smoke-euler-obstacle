import pytest
import graphics.smoke as mod

CASES = [
    ("cfl_adaptive_substep", (1,)),
    ("obstacle_mask_version", (1,)),
    ("interior_velocity_clear", (1,)),
    ("upsample_vorticity_keep", (1,)),
    ("volume_texture_fence", (1,)),
    ("smoke_reduction_order", (1,)),
    ("load_smoke", (1,)),
    ("advect_smoke", (1,)),
    ("project_pressure", (1,)),
    ("present_smoke", (1,)),
    ("validate_smoke", (1,)),
    ("metrics_smoke", (1,)),
    ("audit_smoke", (1,)),
    ("fallback_smoke", (1,)),
    ("determinism_smoke", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
