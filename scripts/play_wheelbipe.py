#!/usr/bin/env python3
"""Keyboard inference of a Wheelbipe V8 actor in a flat arena with a 20 cm step."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=.75)
    parser.add_argument("--yaw-rate", type=float, default=1.5)
    parser.add_argument("--spin-rpm", type=float, default=80.)
    parser.add_argument("--step-height", type=float, default=.2)
    parser.add_argument("--step-distance", type=float, default=2.)
    parser.add_argument("--step-jump", action="store_true", help="SPACE starts a declared step jump; J toggles flat/step")
    parser.add_argument("--jump-apex", type=float, default=.5)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="Bounded smoke test; 0 runs until the window closes")
    parser.add_argument("--smoke-jump-at", type=float, default=None, help="Trigger one request at simulated seconds")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", help=argparse.SUPPRESS)
    parser.add_argument("--fixed-camera", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    import importlib.metadata
    if not importlib.metadata.version("isaacsim").startswith("5.1."):
        parser.error("V8 playback requires its Isaac Sim 5.1 environment; set WHEELED_RL_PYTHON")
    if (not args.checkpoint.is_file() or args.steps < 0 or (args.headless and not args.steps)
            or not .46 <= args.jump_apex <= .54 or args.step_distance < 1.
            or (args.smoke_jump_at is not None and args.smoke_jump_at < 0.)):
        parser.error("Require a checkpoint, valid V8 targets, and positive --steps for headless checks")
    from wheeled_tasks.wheelbipe_port.keyboard import KeyboardCommand, JumpRequest
    commands = KeyboardCommand(args.speed, args.yaw_rate, args.spin_rpm, args.step_height)
    commands.step_jump = args.step_jump
    output = args.output or ROOT/".opencode/report/wheelbipe_play"/datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    from wheeled_tasks.wheelbipe_port.model import expose_source
    expose_source()
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=args.headless, device=args.device, enable_cameras=False)).app
    env = panel = input_api = subscription = writer = None
    receipt = dict(status="starting", checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        training_profile="foundation-jump-v8", policy_hz=50, physics_hz=200,
        hardware_io=False, ppo_updates=0, optimizer_created=False, behavior_qualified=False,
        step_height_m=args.step_height, step_near_edge_x_m=args.step_distance,
        keyboard=dict(W="forward", S="reverse", A="left turn", D="right turn", Q="left spin",
            E="right spin", SPACE="jump", J="toggle flat/step jump", T="raise", G="lower", X="stop",
            P="pause", R="reset", ESCAPE="close"))
    try:
        import torch
        from torch.utils.tensorboard import SummaryWriter
        import isaaclab.sim as sim
        from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
        from wheeled_tasks.wheelbipe_port.environment import WheelbipePortEnv
        from wheeled_tasks.wheelbipe_port.training_profile import configure_profile, specification
        from wheeled_tasks.wheelbipe_port.motion import actor_from_state_dict
        torch.set_num_threads(4)
        jump = JumpRequest(specification("foundation-jump-v8"), args.device)

        class KeyboardEnv(WheelbipePortEnv):
            def _spawn_task_terrain(self):
                origin = self.terrain.env_origins[0].cpu().tolist()
                cfg = sim.CuboidCfg(size=(1.2, 2., args.step_height),
                    collision_props=sim.CollisionPropertiesCfg(),
                    physics_material=self.cfg.terrain.physics_material,
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.85, .42, .12)))
                cfg.func(self.scene.env_prim_paths[0]+"/ManualStep", cfg,
                    translation=(origin[0]+args.step_distance+.6, origin[1], origin[2]+args.step_height/2))

            def clock(self, physics=False):
                now = float(self.episode_length_buf[0])*self.step_dt
                if physics:
                    now += ((self.port_physics_calls-1) % self.cfg.decimation)*self.physics_dt
                return now

            def _on_command_updated(self):
                super()._on_command_updated()
                if hasattr(self, "eval_command"):
                    self.command_generator.vel_command_b.copy_(self.command)
                    self.command_generator.is_standing_env.zero_()
                    self.command_generator.is_heading_env.zero_()
                    self.command_generator.special_mode_id.fill_(-1)
                    ref = jump.reference(self.clock())
                    if ref is not None:
                        self.height_cmd.copy_(ref["height"])

            def _get_ctrl_mode_obs_raw(self):
                return jump.context(super()._get_ctrl_mode_obs_raw(), self.clock())

            def _tuck_compensation_eligible(self):
                ref = jump.reference(self.clock(physics=True))
                return (ref["flight"] if ref is not None else
                        torch.zeros(self.num_envs, device=self.device, dtype=torch.bool))

            def _leg_target_overtravel_mask(self, *, physics=False):
                return torch.full((self.num_envs,), jump.active(self.clock(physics)),
                    device=self.device, dtype=torch.bool)

            def _reset_idx(self, ids):
                jump.clear()
                super()._reset_idx(ids)

        cfg = WheelbipePortFlatCfg()
        cfg.scene.num_envs, cfg.seed = 1, 211
        cfg.sim.device = args.device
        cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .005, 4, 4
        cfg.sim.physx.solver_type = 1
        cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = 64
        cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = 32
        cfg.robot_cfg.actuators["legs_act"].armature = .015795
        configure_profile(cfg, "foundation-jump-v8")
        cfg.port_randomization_profile, cfg.port_randomization_strength = "nominal", 0.
        cfg.port_record_peaks = True
        cfg.use_leg_random_start = False
        cfg.events.reset_base.params["pose_range"] = {}
        cfg.events.reset_base.params["velocity_range"] = {}
        cfg.commands.special_modes = {}
        cfg.episode_length_s = 36000.
        if cfg.port_real2sim is not None:
            limit = cfg.port_real2sim["leg_friction"]["native_effort_limit_nm"]
            cfg.robot_cfg.actuators["legs_act"].effort_limit = limit
            cfg.robot_cfg.actuators["legs_act"].effort_limit_sim = limit
        env = KeyboardEnv(cfg)
        env.eval_command = (0., 0., .305)
        from pxr import UsdGeom, UsdPhysics
        step_prim = env.sim.stage.GetPrimAtPath(env.scene.env_prim_paths[0]+"/ManualStep")
        collision_prims = [p for p in env.sim.stage.Traverse()
            if str(p.GetPath()).startswith(str(step_prim.GetPath())) and p.HasAPI(UsdPhysics.CollisionAPI)]
        if not step_prim.IsValid() or not collision_prims:
            raise ValueError("The manual step has no native collision geometry")
        bounds = UsdGeom.BBoxCache(0., [UsdGeom.Tokens.default_]).ComputeWorldBound(step_prim).ComputeAlignedRange()
        actual_height = float(bounds.GetMax()[2]-bounds.GetMin()[2])
        if abs(actual_height-args.step_height) > 1e-5:
            raise ValueError("Native step height differs from the requested scene")
        receipt["step_collision_verified"] = True
        receipt["step_native_height_m"] = actual_height
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        actor = actor_from_state_dict(state["model_state_dict"], 35, args.device)
        receipt["checkpoint_iteration"] = state.get("iter")
        receipt["domain"] = env.domain_receipt
        receipt["control"] = dict(kp=cfg.port_leg_kp, kd=cfg.port_leg_kd,
            overtravel_rad=cfg.port_leg_target_overtravel_rad,
            overtravel_scope=cfg.port_leg_target_overtravel_scope,
            tuck_compensation=cfg.port_tuck_spring_compensation)
        writer = SummaryWriter(str(output/"events"))
        obs, _ = env.reset()
        if not args.headless:
            import carb.input
            import carb.windowing
            import omni.appwindow
            import omni.ui as ui
            from wheeled_tasks.chassis.teleop import KeyboardCommand as EventParser
            native = omni.appwindow.get_default_app_window()
            keyboard = native.get_keyboard()
            input_api = carb.input.acquire_input_interface()
            windowing = carb.windowing.acquire_windowing_interface()
            windowing.set_window_title(native.get_window(), "V8 policy | WASD + SPACE jump | 20 cm step")

            def on_key(event, *_):
                key, kind = EventParser.event_fields(event)
                if key is not None:
                    commands.event(key, kind)
                return key not in commands.KEYS

            subscription = input_api.subscribe_to_keyboard_events(keyboard, on_key)
            panel = ui.Window("V8 keyboard drive", width=440, height=330)
            with panel.frame:
                with ui.VStack(spacing=8):
                    ui.Label("W/S: forward/reverse    A/D: turn\nQ/E: spin left/right    SPACE: jump\nJ: flat/20 cm step jump    T/G: height\nX: stop    P: pause    R: reset    ESC: close\nClick viewport for keyboard focus. Release keys to brake.", height=115)
                    label = ui.Label("Ready", height=110, word_wrap=True)
                    with ui.HStack(height=28):
                        ui.Button("Stop", clicked_fn=commands.stop)
                        ui.Button("Flat / step jump", clicked_fn=lambda: commands.event("J", "KEY_PRESS"))
                        ui.Button("Reset", clicked_fn=lambda: commands.event("R", "KEY_PRESS"))
            receipt["keyboard_subscribed"] = True
        step = resets = requests = 0
        smoke_sent = False
        peak_gap = 0.
        with torch.inference_mode():
            while app.is_running() and not commands.close_requested and (not args.steps or step < args.steps):
                started = time.monotonic()
                if not args.headless and not windowing.is_window_focused(native.get_window()):
                    commands.stop()
                if commands.reset_requested:
                    obs, _ = env.reset()
                    commands.reset_requested = False
                if commands.paused:
                    app.update()
                    time.sleep(.01)
                    continue
                env.eval_command = commands.advance(env.step_dt)
                if args.smoke_jump_at is not None and step*env.step_dt >= args.smoke_jump_at and not smoke_sent:
                    commands.jump_requested, smoke_sent = True, True
                if commands.jump_requested:
                    requests += int(jump.trigger(env.clock(), args.step_height if commands.step_jump else 0., args.jump_apex))
                    commands.jump_requested = False
                # The environment builds exactly one new sensor/action-history
                # frame per tick. Operator changes enter that next frame.
                if obs["policy"].shape != (1, 35):
                    raise ValueError("V8 actor requires exactly one 35D sensor/command frame")
                obs, reward, terminate, timeout, _ = env.step(actor(obs["policy"]))
                if not all(torch.isfinite(t).all() for t in [*obs.values(), env.robot.data.root_state_w,
                        env.robot.data.joint_pos, env.robot.data.joint_vel, env.motor_effort]):
                    raise ValueError("Nonfinite playback state")
                step += 1
                resets += int((terminate | timeout).sum())
                gap = float(env.constraint_gaps().max())
                peak_gap = max(peak_gap, gap)
                if step % 5 == 0:
                    position = env.robot.data.root_pos_w[0].cpu().tolist()
                    relative = [position[i]-float(env.terrain.env_origins[0, i]) for i in range(3)]
                    values = dict(speed_m_s=float(env.robot.data.root_lin_vel_b[0, 0]),
                        yaw_rad_s=float(env.robot.data.root_ang_vel_b[0, 2]), height_m=relative[2],
                        command_vx_m_s=env.eval_command[0], command_yaw_rad_s=env.eval_command[1],
                        height_reference_m=float(env.height_cmd[0]), jump_active=int(jump.active(env.clock())),
                        constraint_gap_m=gap)
                    for key, value in values.items():
                        writer.add_scalar("Play/"+key, value, step)
                    if not args.headless:
                        mode = "20 cm STEP" if commands.step_jump else "FLAT"
                        label.text = (f"{args.checkpoint.name} | {mode} jump\n"
                            f"vx {values['speed_m_s']:+.2f} / {env.eval_command[0]:+.2f} m/s\n"
                            f"yaw {values['yaw_rad_s']:+.2f} / {env.eval_command[1]:+.2f} rad/s\n"
                            f"height {relative[2]:.3f} m | jump {'ACTIVE' if jump.active(env.clock()) else 'ready'}\n"
                            f"step near edge x={args.step_distance:.1f} m | robot x={relative[0]:.2f} m")
                    if not args.fixed_camera:
                        env.sim.set_camera_view((position[0]-2., position[1]-3., position[2]+1.6), position)
                if not args.headless:
                    time.sleep(max(0., env.step_dt-(time.monotonic()-started)))
        receipt.update(status="complete", policy_steps=step, resets=resets, jump_requests=requests,
            max_constraint_gap_m=peak_gap, all_state_finite=True)
    except Exception as error:
        receipt.update(status="failed", error=str(error))
        raise
    finally:
        (output/"receipt.json").write_text(json.dumps(receipt, indent=2, default=str)+"\n")
        if subscription is not None:
            input_api.unsubscribe_to_keyboard_events(keyboard, subscription)
        if panel is not None:
            panel.destroy()
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        app.close()
        print("Playback receipt:", output/"receipt.json", flush=True)


if __name__ == "__main__":
    main()
