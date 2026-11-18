import pytest
import torch

from wheeled_tasks.wheelbipe_port.leg_transmission import LegTransmission


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_split_armature_and_pass_through():
    armature, fraction = tensor([[.016, .020]]), tensor([[.75, 0.]])
    drive = LegTransmission(armature, fraction, tensor([[1000., 0.]]), tensor([[.2, 0.]]), .005)
    torch.testing.assert_close(drive.native_armature+drive.rotor_inertia, armature)
    q, dq, torque = tensor([[.5, .6]]), tensor([[.1, .2]]), tensor([[5., 6.]])
    effort = drive.step(q, dq, torque)
    assert effort[0, 1] == torque[0, 1]
    active_q, active_dq = drive.feedback(q+1., dq+2.)
    assert active_q[0, 1] == q[0, 1]+1.
    assert active_dq[0, 1] == dq[0, 1]+2.


def test_split_step_balance_uses_same_reaction_on_both_ports():
    dt = .005
    inertia, stiffness, damping = .015795, 950., .35
    drive = LegTransmission(tensor([[inertia]]), tensor([[1.]]), tensor([[stiffness]]), tensor([[damping]]), dt)
    q_link, dq_link, torque = tensor([[.52]]), tensor([[.28]]), tensor([[4.3]])
    q0, dq0 = tensor([[.515]]), tensor([[.7]])
    drive.position.copy_(q0)
    drive.velocity.copy_(dq0)
    drive.pending.zero_()
    reaction = drive.step(q_link, dq_link, torque)
    energy_before = .5*inertia*dq0.square()+.5*stiffness*(q0-q_link).square()
    energy_after = .5*inertia*drive.velocity.square()+.5*stiffness*(
        drive.position-q_link-dt*dq_link).square()
    midpoint = .5*(dq0+drive.velocity)
    work = dt*(torque*midpoint-reaction*dq_link-damping*(midpoint-dq_link).square())
    torch.testing.assert_close(inertia*(drive.velocity-dq0), dt*(torque-reaction))
    torch.testing.assert_close(energy_after-energy_before, work, rtol=1.e-10, atol=1.e-11)


def test_reset_reseeds_only_selected_lanes():
    q, dq = tensor([[.1], [.2]]), tensor([[.5], [.6]])
    drive = LegTransmission(tensor([[.016], [.016]]), tensor([1.]), tensor([1000.]), tensor([.2]), .005)
    drive.step(q, dq, torch.full_like(q, 4.))
    old_q, old_dq = drive.position.clone(), drive.velocity.clone()
    drive.reset(torch.tensor([1]))
    measured_q, measured_dq = drive.feedback(q+1., dq+2.)
    torch.testing.assert_close(measured_q, torch.cat((old_q[:1], q[1:]+1.)))
    torch.testing.assert_close(measured_dq, torch.cat((old_dq[:1], dq[1:]+2.)))


def test_rigid_lane_cannot_have_stored_spring_or_damper():
    with pytest.raises(ValueError, match="rigid"):
        LegTransmission(tensor([.016]), tensor([0.]), tensor([1000.]), tensor([.2]), .005)
