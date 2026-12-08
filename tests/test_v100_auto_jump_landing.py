import pytest
import torch

from wheeled_tasks.wheelbipe_port.auto_jump_landing import LandingMonitor, tread_margin


def sample(monitor, tick, x, force, *, height=(0., 0.), airborne=True):
    xy = torch.tensor([[[x[0], .21], [x[1], -.21]]])
    monitor.observe(age=torch.tensor([tick*.005]), active=torch.tensor([True]), airborne=torch.tensor([airborne]),
                     wheel_xy=xy, extent_xy=torch.tensor([[[.06, .016], [.06, .016]]]),
                     height_error=torch.tensor([height]), force_z=torch.tensor([force]), calm=torch.tensor([True]))


def test_rolling_onto_the_deck_does_not_reclassify_first_touchdown():
    monitor = LandingMonitor(1, "cpu", .005, 1.2, 1.5)
    sample(monitor, 0, (-.01, -.01), (100., 100.), height=(.03, .03), airborne=False)
    sample(monitor, 1, (.04, .15), (12., 0.))
    sample(monitor, 2, (.10, .16), (12., 20.))
    for tick in range(3, 54):
        sample(monitor, tick, (.24, .26), (12., 20.))
    assert monitor.stable_on_deck.item()
    assert monitor.stable_inside.item()
    assert monitor.clears_edge.item()
    assert not monitor.safe_touchdown.item()
    torch.testing.assert_close(monitor.first_touchdown_x, torch.tensor([[.04, .16]]))
    torch.testing.assert_close(monitor.first_touchdown_margin, torch.tensor([[-.02, .10]]))


def test_interior_touchdown_checks_both_wheels_and_interpolates_crossings():
    monitor = LandingMonitor(1, "cpu", .005, 1.2, 1.5)
    sample(monitor, 0, (-.02, -.01), (0., 0.), height=(.01, .030))
    sample(monitor, 1, (.02, .02), (0., 0.), height=(.05, .009))
    for tick in range(2, 53):
        sample(monitor, tick, (.16, .13), (30., 15.))
    assert monitor.safe_touchdown.item()
    assert monitor.stable_on_deck.item()
    assert monitor.stable_inside.item()
    assert monitor.clearance[0, 0].item() == pytest.approx(.03)
    assert monitor.clearance[0, 1].item() == pytest.approx(.023)


def test_margin_includes_the_back_and_side_edges():
    centers = torch.tensor([[[1.15, 0.], [.25, .76]]])
    extents = torch.tensor([[[.06, .015], [.06, .015]]])
    torch.testing.assert_close(tread_margin(centers, extents, 1.2, 1.5), torch.tensor([[-.01, -.025]]))


def test_stable_support_must_remain_inside_the_margin():
    monitor = LandingMonitor(1, "cpu", .005, 1.2, 1.5)
    sample(monitor, 0, (.16, .18), (15., 15.))
    for tick in range(1, 53):
        sample(monitor, tick, (1.14, 1.15), (15., 15.))
    assert monitor.safe_touchdown.item()
    assert monitor.stable_on_deck.item()
    assert not monitor.stable_inside.item()
