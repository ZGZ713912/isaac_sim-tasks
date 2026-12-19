import json
from pathlib import Path
import pytest
import torch
from wheeled_tasks.wheelbipe_port.perceptive_depth import AsyncDepthTransport, depth_realism_preset
from wheeled_tasks.wheelbipe_port.terrain_memory import (
    MemoryActor, MemoryLayout, optical_pose, register_frame, tunnel_profile,
)


def test_pose_and_delayed_motion():
    zero = torch.zeros(1)
    p = torch.tensor([.109489, .044013, .209216])
    r, lens = optical_pose(zero, zero, p)
    torch.testing.assert_close(lens[0], p)
    r, lens = optical_pose(zero + torch.pi/2, zero, p)
    assert lens[0, 0] < -.04 and lens[0, 1] > .10
    r, _ = optical_pose(zero, zero+.3, p)
    assert r[0, 2, 0] > .29
    pose = torch.tensor([[0.,0.,0.,.3,0.,0.,-1.,0.,0.]])
    xy, z, valid = register_frame(torch.ones(1,1,1), torch.tensor([[1.,0.,0.]]), p,
                                  pose, torch.tensor([[1.2,0.,0.]]))
    assert valid.all() and xy[0,0,0] < 0
    assert z.item() == pytest.approx(.509216)


def test_reorder_and_reset():
    t = AsyncDepthTransport(1, "cpu", depth_realism_preset("ideal"))
    for j in range(2):
        t.enqueue(torch.tensor([True]), torch.tensor([j*.05]), torch.full_like(t.latest_depth,j+1),
                  torch.full_like(t.latest_pose, j+1))
    t._q_deliv_time[0, 0] = .2
    for time in (.1,.25):
        t.deliver(torch.tensor([time]))
        assert (t.latest_pose == 2).all() and (t.latest_depth == 2).all()
    t.reset(torch.tensor([0]))
    assert not t.latest_pose.any() and not t._q_pending.any()


def test_blind_branch_and_padded_replay():
    layout = MemoryLayout(proprio_frames=5)
    actor = MemoryActor(layout).eval()
    with torch.no_grad():
        actor.actor_head.delta[-2].weight.normal_()
        obs = torch.rand(3, layout.actor_dim)
        obs[:, -1] = 1
        actor.act_inference(obs)
        obs[:, -1] = 0
        obs[1, -10] = torch.nan
        out = actor.act_inference(obs)
        assert not actor._hidden_a.any()
        actor.reset()
        obs[:,175:] = 0
        torch.testing.assert_close(out, actor.act_inference(obs), rtol=0., atol=0.)
    batch = torch.rand(4,3,layout.actor_dim)
    batch[2,:,-1] = 0
    actor.act(batch, masks=torch.ones(4,3,dtype=torch.bool), hidden_states=torch.zeros(1,3,128))
    actor.action_mean.sum().backward()
    assert actor.action_mean.shape == (12,6)
    assert actor.tracks[0].weight.grad.abs().sum() > 0


def test_lip_is_total_280mm():
    tunnel = json.loads((Path(__file__).parents[1]/"contracts/wheelbipe_terrain_memory.json").read_text())["tunnel"]
    p = tunnel_profile(tunnel, span_m=.4, lip_start_m=.1, lip_end_m=.2, grade=.1)
    assert max(z-.1*x for x,z in p) == pytest.approx(.28)
    with pytest.raises(ValueError):
        tunnel_profile(tunnel, span_m=.4, lip_start_m=.35, lip_end_m=.41)


def test_balance_prior_and_metric_history():
    from wheeled_tasks.wheelbipe_port.terrain_memory import BalancedMemoryActor, balance_prior, track_observations
    cfg = json.loads((Path(__file__).parents[1]/"contracts/wheelbipe_memory_balance.json").read_text())
    layout = MemoryLayout(proprio_frames=5)
    actor = BalancedMemoryActor(layout, feedback=cfg["feedback"]).eval()
    x = torch.zeros(3, layout.actor_dim)
    x[:, 0] = .6
    x[:, 20:22] = torch.tensor([1., -1.])
    x[:, 35:70] = 5.  # Older sample must not enter the feedback.
    x[:, -1] = 1
    strips = x[:, -244:-4].reshape(3, 2, 40, 3)
    strips[:, 0, 28:, :2] = torch.tensor([.4, 1.])
    assert track_observations(x)[0, 31].item() == pytest.approx(.4)
    assert not track_observations(x)[:, 32:].any()
    expected = torch.tensor([[1., -1.]]).expand(3, 2)
    torch.testing.assert_close(balance_prior(x, cfg["feedback"]), expected)
    with torch.no_grad():
        torch.testing.assert_close(actor.act_inference(x)[:, -2:], expected)
        actor.actor_head.delta[-1].weight.normal_()
        x[:, -1] = 0.
        blind = actor.act_inference(x)
        x[:, -1] = 1.
        x[:, -20] = torch.nan
        torch.testing.assert_close(actor.act_inference(x), blind, atol=0., rtol=0.)
        assert not actor._hidden_a.any()
    batch = torch.rand(4, 3, layout.actor_dim)
    mask = torch.tensor([[1,1,1],[1,1,1],[1,0,1],[1,0,0]], dtype=torch.bool)
    batch[1, :, -1] = 0.
    actor.act(batch, masks=mask, hidden_states=torch.zeros(1,3,128))
    c = torch.rand(4, 3, layout.critic_dim)
    loss, metrics = actor.compute_aux_loss(c, mask)
    assert torch.isfinite(loss) and metrics["Aux/nonflat_active_samples"] == 6
    loss.backward()
    assert actor.tracks[0].weight.grad.abs().sum() > 0
