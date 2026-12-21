#!/usr/bin/env python3
"""Run the trained V28 (foundation-jump-v28) Wheelbipe policy on RMUC2027 in Isaac Sim.

Supports both interactive GUI mode (keyboard teleop: W/S/A/D/Q/E, Space, R)
and headless scripted verification (--headless --steps N --vx V).
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

V28_SOURCE = Path(
    "/home/noir/Documents/workspace/isaac_wheeled_rl_train/.gemini/artifacts/"
    "v28_formal_20261217_071731/source"
)
DEFAULT_CHECKPOINT = Path(
    "/home/noir/Documents/workspace/isaac_wheeled_rl_train/.gemini/artifacts/"
    "v28_formal_20261217_071731/session/attempts/0001-55aecadb7f88/train/model_24999.pt"
)
DEFAULT_RMUC_USD = Path(
    "/home/noir/Documents/workspace/数据库/RMUC2027_field/RMUC2027_training_scene_m_zup.usda"
)

sys.path.insert(0, str(V28_SOURCE / "src"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--rmuc-usd", type=Path, default=DEFAULT_RMUC_USD)
    p.add_argument("--spawn", choices=("north_tunnel", "south_tunnel", "center"), default="north_tunnel")
    p.add_argument("--vx", type=float, default=1.0, help="Initial forward velocity command (m/s)")
    p.add_argument("--wz", type=float, default=0.0, help="Initial yaw rate command (rad/s)")
    p.add_argument("--height", type=float, default=0.26, help="Initial body height command (m, 0.23..0.42)")
    p.add_argument("--steps", type=int, default=0, help="Max policy steps (50 Hz); 0 = run until GUI closed")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--real-time", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    from wheeled_tasks.wheelbipe_port.model import expose_source
    expose_source()

    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(dict(headless=args.headless, device=args.device, enable_cameras=False))
    sim_app = app_launcher.app

    env = None
    try:
        import torch
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
        from wheeled_tasks.wheelbipe_port.mixed_environment import WheelbipeMixedEnv
        from wheeled_tasks.wheelbipe_port.motion import observation_contract, actor_from_state_dict
        from wheeled_tasks.wheelbipe_port.training_profile import (
            apply_simulation_clock, apply_control_overrides, apply_phase,
            configure_profile, physics_frequency, solver_settings, specification,
        )

        torch.set_num_threads(4)
        cfg = WheelbipePortFlatCfg()
        cfg.scene.num_envs = 1
        cfg.seed = 107

        spec = specification("foundation-jump-v28", None)
        apply_simulation_clock(cfg, physics_frequency(spec))
        solver = solver_settings(
            spec, solver_type="tgs", position_iterations=64, velocity_iterations=0,
            default_position_iterations=64, default_velocity_iterations=32,
        )
        cfg.sim.physx.solver_type = {"pgs": 0, "tgs": 1}[solver["type"]]
        cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = solver["position_iterations"]
        cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = solver["velocity_iterations"]
        cfg.robot_cfg.actuators["legs_act"].armature = 0.015795
        cfg.port_leg_kp, cfg.port_leg_kd = 40.0, 1.8

        configure_profile(cfg, "foundation-jump-v28")
        apply_control_overrides(cfg, kp=None, kd=None)
        cfg.port_start_completed_updates = 24999
        apply_phase(cfg, 24999)
        cfg.use_leg_random_start = False

        # Pin single-robot play quota to 'stand' so num_envs=1 works cleanly
        from wheeled_tasks.wheelbipe_port import mixed_curriculum as mc
        mc.quota_counts = lambda count, sp: {
            name: (count if name == "stand" else 0) for name in mc.tasks_for(sp)
        }
        cfg.port_mixed_spec["evaluation"] = False
        cfg.episode_length_s = 1e6

        rmuc_usd = str(args.rmuc_usd.resolve())
        spawn_presets = {
            # In front of North 250mm tunnel, facing +X into the tunnel
            "north_tunnel": ((-2.20, 8.5486, -1.622593), +1.5, 0.0),
            # In front of South 250mm tunnel, facing -X into the tunnel
            "south_tunnel": ((+2.20, -5.2999, -1.622593), +1.5, 180.0),
            # Center highland
            "center": ((-1.80, 1.624, -1.35), 0.0, 0.0),
        }
        origin_xyz, tilt_x_deg, yaw_z_deg = spawn_presets[args.spawn]

        cmd_state = {"vx": args.vx, "wz": args.wz, "h": args.height, "reset": False}

        class RmucV28Env(WheelbipeMixedEnv):
            def _mixed_commands(self):
                if not self._mixed_enabled():
                    return
                self.command[0, 0] = cmd_state["vx"]
                self.command[0, 1] = 0.0
                self.command[0, 2] = cmd_state["wz"]
                self.height_cmd[0] = cmd_state["h"]
                self.command_generator.vel_command_b.copy_(self.command)
                self.command_generator.is_standing_env.zero_()
                self.command_generator.is_heading_env.zero_()
                self.command_generator.special_mode_id.fill_(-1)

            def _spawn_task_terrain(self):
                import numpy as np
                from pxr import Vt
                stage = self.sim.stage

                # Collect and merge all collision meshes from RMUC2027 into ONE static mesh
                # (100x faster in PhysX/IsaacLab than 374 separate CollisionAPI prims).
                rmuc_src = Usd.Stage.Open(rmuc_usd)
                xc = UsdGeom.XformCache()
                all_verts = []
                all_tris = []
                v_offset = 0

                # Build rigid transform from RMUC world -> IsaacLab local (spawn at (0,0,0), horizontal)
                m_align = Gf.Matrix4d(1.0)
                m_align = Gf.Matrix4d().SetTranslate(Gf.Vec3d(-origin_xyz[0], -origin_xyz[1], -origin_xyz[2]))
                if abs(tilt_x_deg) > 1e-6:
                    m_align = m_align * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), tilt_x_deg))
                if abs(yaw_z_deg) > 1e-6:
                    m_align = m_align * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -yaw_z_deg))
                m_align_np = np.array([[m_align[i][j] for j in range(4)] for i in range(4)])

                for p in rmuc_src.Traverse():
                    if not p.IsA(UsdGeom.Mesh) or not p.IsActive():
                        continue
                    ps_str = str(p.GetPath())
                    if "Collisions" not in ps_str and not p.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    mesh = UsdGeom.Mesh(p)
                    pts = mesh.GetPointsAttr().Get()
                    fvc = mesh.GetFaceVertexCountsAttr().Get()
                    fvi = mesh.GetFaceVertexIndicesAttr().Get()
                    if not pts or not fvc or not fvi:
                        continue
                    xf = xc.GetLocalToWorldTransform(p)
                    xf_np = np.array([[xf[i][j] for j in range(4)] for i in range(4)])
                    pts_w = (np.array(pts, dtype=np.float64) @ xf_np[:3, :3] + xf_np[3, :3])
                    pts_aligned = pts_w @ m_align_np[:3, :3] + m_align_np[3, :3]
                    all_verts.append(pts_aligned.astype(np.float32))
                    # Triangulate fan if needed (all baked meshes are already triangles)
                    idx = 0
                    for c in fvc:
                        for k in range(1, c - 1):
                            all_tris.append((v_offset + fvi[idx], v_offset + fvi[idx + k], v_offset + fvi[idx + k + 1]))
                        idx += c
                    v_offset += len(pts_aligned)

                merged_pts = np.concatenate(all_verts, axis=0)
                merged_tris = np.asarray(all_tris, dtype=np.int32)
                print(f"[V28-RMUC2027] Merged {len(merged_tris)} collision triangles into single static mesh", flush=True)

                # Replace the default flat ground mesh geometry with our merged RMUC collision mesh
                # (or create /World/ground/RMUC2027_Collision and disable default flat plane).
                gp = stage.GetPrimAtPath(self.cfg.terrain.prim_path)
                if gp.IsValid():
                    for child in gp.GetChildren():
                        if "Collision" in child.GetName() or child.GetName() == "GroundPlane":
                            UsdGeom.Imageable(child).MakeInvisible()
                            for sub in Usd.PrimRange(child):
                                if sub.HasAPI(UsdPhysics.CollisionAPI):
                                    UsdPhysics.CollisionAPI(sub).CreateCollisionEnabledAttr(False)
                                    sub.RemoveAPI(UsdPhysics.CollisionAPI)

                col_mesh = UsdGeom.Mesh.Define(stage, f"{self.cfg.terrain.prim_path}/RMUC2027_Collision")
                col_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in merged_pts]))
                col_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(merged_tris)))
                col_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(merged_tris.reshape(-1).tolist()))
                col_mesh.CreateOrientationAttr("rightHanded")
                col_mesh.CreateSubdivisionSchemeAttr("none")
                col_mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                UsdPhysics.CollisionAPI.Apply(col_mesh.GetPrim())
                pm = UsdPhysics.MeshCollisionAPI.Apply(col_mesh.GetPrim())
                pm.CreateApproximationAttr("none")

                # Add visual-only RMUC map reference (with collisions stripped)
                vis_prim = stage.DefinePrim(f"{self.cfg.terrain.prim_path}/RMUC2027_Visual", "Xform")
                vis_prim.GetReferences().AddReference(rmuc_usd.replace("_training_scene_", "_preview_"))
                xf = UsdGeom.Xformable(vis_prim)
                xf.ClearXformOpOrder()
                if abs(yaw_z_deg) > 1e-6:
                    xf.AddRotateZOp().Set(-yaw_z_deg)
                if abs(tilt_x_deg) > 1e-6:
                    xf.AddRotateXOp().Set(tilt_x_deg)
                xf.AddTranslateOp().Set(Gf.Vec3d(-origin_xyz[0], -origin_xyz[1], -origin_xyz[2]))

        env = RmucV28Env(cfg)
        saved = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
        state = saved.get("model_state_dict", saved)
        obs_abi = observation_contract(cfg.port_mixed_spec)
        actor = actor_from_state_dict(state, obs_abi["actor_dim"], env.device)

        # Force standing flat mode on lane 0
        if hasattr(env, "task_schedule"):
            for t in env.task_schedule.tasks:
                env.task_schedule.mask(t)[0] = (t == "stand")

        # Keyboard teleop when GUI is enabled
        if not args.headless:
            try:
                import carb.input
                import omni.appwindow
                app_window = omni.appwindow.get_default_app_window()
                kb = app_window.get_keyboard()
                inp = carb.input.acquire_input_interface()

                def on_key(event):
                    if event.type != carb.input.KeyboardEventType.KEY_PRESS:
                        return True
                    k = event.input
                    if k == carb.input.KeyboardInput.W:
                        cmd_state["vx"] = min(2.0, cmd_state["vx"] + 0.25)
                    elif k == carb.input.KeyboardInput.S:
                        cmd_state["vx"] = max(-1.5, cmd_state["vx"] - 0.25)
                    elif k == carb.input.KeyboardInput.A:
                        cmd_state["wz"] = min(3.0, cmd_state["wz"] + 0.4)
                    elif k == carb.input.KeyboardInput.D:
                        cmd_state["wz"] = max(-3.0, cmd_state["wz"] - 0.4)
                    elif k == carb.input.KeyboardInput.Q:
                        cmd_state["h"] = min(0.42, cmd_state["h"] + 0.02)
                    elif k == carb.input.KeyboardInput.E:
                        cmd_state["h"] = max(0.23, cmd_state["h"] - 0.02)
                    elif k == carb.input.KeyboardInput.SPACE:
                        cmd_state["vx"], cmd_state["wz"] = 0.0, 0.0
                    elif k == carb.input.KeyboardInput.R:
                        cmd_state["reset"] = True
                    return True

                inp.subscribe_to_keyboard_events(kb, on_key)
                print("[V28-RMUC2027] Controls: W/S=vx, A/D=yaw, Q/E=height, Space=stop, R=reset", flush=True)
            except Exception as exc:
                print(f"[V28-RMUC2027] Keyboard init skipped: {exc}", flush=True)

        with torch.inference_mode():
            obs, _ = env.reset()
            step = 0
            t0 = time.monotonic()
            while sim_app.is_running():
                if cmd_state["reset"]:
                    cmd_state["reset"] = False
                    obs, _ = env.reset()
                    step = 0
                    t0 = time.monotonic()

                action = actor(obs["policy"])
                obs, _, terminated, truncated, _ = env.step(action)
                step += 1

                pos = env.robot.data.root_pos_w[0].cpu().tolist()
                vel = env.robot.data.root_lin_vel_b[0].cpu().tolist()

                if not args.headless and step % 2 == 0:
                    env.sim.set_camera_view(
                        (pos[0] - 1.8, pos[1] - 1.6, pos[2] + 0.85),
                        (pos[0] + 0.4, pos[1], pos[2] - 0.05),
                    )

                if step % 25 == 0:
                    print(
                        f"[step {step:4d} | t={step*0.02:5.2f}s] "
                        f"pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}) "
                        f"vx={vel[0]:+.2f} m/s cmd=({cmd_state['vx']:+.2f}, {cmd_state['wz']:+.2f}, h={cmd_state['h']:.2f}) "
                        f"term={bool(terminated[0])}",
                        flush=True,
                    )

                if bool(terminated[0]) and args.headless:
                    print(f"[V28-RMUC2027] Terminated at step {step}", flush=True)
                    break
                if args.steps > 0 and step >= args.steps:
                    break
                if not args.headless and args.real_time:
                    dt_wall = time.monotonic() - t0
                    sleep_s = step * 0.02 - dt_wall
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.02))
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        sim_app.close()


if __name__ == "__main__":
    main()
