"""Verify the V30 plant overlay independently of the native simulator."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.pitch_transfer import sample_transfer, transfer_effort, validate_transfer
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE, specification,
)


def config():
    return specification(REAL2SIM_V30_PROFILE)["jump_pitch_transfer"]


def test_v30_retains_v29_course_controls_rewards_and_calibration():
    old, new = map(specification, (REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE))
    assert new["base_profile"] == REAL2SIM_V29_PROFILE
    assert {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)} == {
        "base_profile", "schema", "status", "changes", "jump_pitch_transfer"}
    assert specification(REAL2SIM_V30_PROFILE, 10000)["total_updates"] == 10000


@pytest.mark.parametrize("key,value", [
    ("peak_fraction", .17), ("rear_fraction", 1.), ("start_s", -.1),
    ("end_s", .7), ("extension_rate_rad_s", [4., 4.]), ("full_load_bw", float("nan"))])
def test_invalid_transfer(key, value):
    with pytest.raises(ValueError):
        validate_transfer({**config(), key: value})


def test_signed_sampling_preserves_nominal_and_global_rng():
    amplitude = torch.ones(1024, 1)
    amplitude[::4] = 0.
    state = torch.get_rng_state()
    draw = sample_transfer(config(), amplitude, 173)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(draw, sample_transfer(config(), amplitude, 173))
    assert not draw[::4].any()
    assert -.16 <= draw.min() < -.14 and .14 < draw.max() <= .16


def test_bilateral_support_and_load_transfer_limits():
    effort = torch.tensor([[-30., 30., 30., -30.]]).repeat(10, 1)
    velocity = torch.zeros_like(effort)
    velocity[1] = effort[1] / 5.
    support = torch.full((10, 2), 100.)
    support[2:4] = torch.tensor([[0., 0.], [100., 0.]])
    elapsed = torch.full((10,), .38)
    elapsed[4:6] = torch.tensor([.05, .50])
    fraction = torch.full((10,), .16)
    fraction[6] = 0.
    strength = torch.ones_like(effort)
    strength[7] = torch.tensor([1.16, .84, 1.16, .84])
    effort[8] = 40.
    effort[9] = 0.
    result = transfer_effort(config(), effort, velocity, support, torch.full((10,), 230.),
                             elapsed, fraction, strength, .16)
    torch.testing.assert_close(result[0], effort[0] * strength[7])
    torch.testing.assert_close(result[1], effort[1] * strength[7].flip(0))
    assert torch.equal(result[2:8], effort[2:8])
    assert result.abs().max() <= 40. and not result[9].any()
