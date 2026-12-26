"""Capture fixed-shape GPU sampling math while PhysX retains native stepping."""
from __future__ import annotations

import torch

from wheeled_tasks.chassis.tensor_cuda_graph import TensorCudaGraph


class StatefulCudaGraph:
    """Replay an in-place tensor state transition with stable GPU storage.

    The owner supplies every mutated buffer; neither graph capture nor its
    warmup may advance the simulated clock or consume random samples.
    """
    @torch.inference_mode()
    def __init__(self, function, state, *examples, random=False):
        self.inputs = tuple(value.clone() for value in examples)
        self.layouts = tuple((value.shape, value.dtype, value.device) for value in examples)
        snapshot = tuple((target, target.clone()) for target in state)
        device = examples[0].device
        rng_state = torch.cuda.get_rng_state(device) if random else None
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                function(*self.inputs)
        torch.cuda.current_stream(device).wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = function(*self.inputs)
        for target, original in snapshot:
            target.copy_(original)
        if rng_state is not None:
            torch.cuda.set_rng_state(rng_state, device)

    @torch.inference_mode()
    def __call__(self, *inputs):
        if len(inputs) != len(self.layouts) or any(
                (value.shape, value.dtype, value.device) != layout for value, layout in zip(inputs, self.layouts)):
            raise ValueError("CUDA sampling graph input layout changed")
        for target, value in zip(self.inputs, inputs):
            target.copy_(value)
        self.graph.replay()
        if self.outputs is None:
            return None
        if isinstance(self.outputs, tuple):
            return tuple(value.clone() for value in self.outputs)
        return self.outputs.clone()


def install(env, backend):
    if backend not in ("eager", "cuda-graph", "gpu-compiled"):
        raise ValueError("Unknown Wheelbipe sampling backend")
    from isaacsim.core.simulation_manager import SimulationManager
    import carb
    scene = env.cfg.sim.physics_prim_path
    settings = carb.settings.get_settings()
    physics = dict(device=SimulationManager.get_physics_sim_device(),
        gpu_dynamics=bool(SimulationManager.is_gpu_dynamics_enabled(scene)),
        broadphase=str(SimulationManager.get_broadphase_type(scene)),
        suppress_readback=settings.get_as_bool("/physics/suppressReadback"),
        fabric=settings.get_as_bool("/physics/fabricEnabled"),
        joint_state_device=str(env.robot.data.joint_pos.device))
    captured, compiled = [], []
    compiler_version = None
    if backend == "gpu-compiled":
        import triton
        compiler_version = triton.__version__
        if torch.__version__.split("+")[0] == "2.7.0" and compiler_version != "3.3.0":
            raise ValueError(f"PyTorch 2.7.0 requires Triton 3.3.0 for Inductor; found {compiler_version}")
    if backend != "eager":
        if (torch.device(env.device).type != "cuda" or physics["device"] != str(env.device)
                or not physics["gpu_dynamics"] or physics["broadphase"] != "GPU"
                or not physics["suppress_readback"] or not physics["fabric"]
                or physics["joint_state_device"] != str(env.device)):
            raise ValueError(f"GPU sampling requires live GPU dynamics and Fabric: {physics}")
        with torch.inference_mode():
            if env.ekf_imu is not None:
                env.ekf_imu.enable_cuda_graph()
                captured.append("imu_ekf_200hz")
            env.control.async_finite_check = True
            q = env.robot.data.joint_pos[:, env._motor_index]
            legs = q[:, env._leg_output_index]
            power = getattr(env, "wheel_power", None)
            if power is not None:
                wheels = q[:, 2::3]
                power.project = TensorCudaGraph(power._project, wheels, wheels, power.buffer, power.blend)
                captured.append("wheel_power")
            timing = env.leg_timing
            if timing is not None:
                timing.update_replay = StatefulCudaGraph(timing._update,
                    (timing.pending, timing.filtered, timing.history_q, timing.history_v,
                     timing.history_torque, timing.filtered_torque), legs, legs)
                actuation_state = [timing.history_torque, timing.filtered_torque]
                if timing.motor is not None:
                    actuation_state.append(timing.motor.state)
                timing.actuate_replay = StatefulCudaGraph(timing._actuate, actuation_state, legs)
                captured.extend(("leg_feedback_delay", "leg_actuation_delay"))
            action_delay = getattr(env, "policy_action_delay", None)
            if action_delay is not None:
                action_delay.apply_replay = StatefulCudaGraph(action_delay._apply,
                    (action_delay.pending, action_delay.history_leg, action_delay.history_wheel), legs, q[:, 2::3])
                captured.append("policy_action_delay")
            gas = env.control.gas_compensation
            if getattr(env.cfg, "port_gas_feedforward", True) or env.tuck_compensation["mode"] != "off":
                gas.tensor_replay = TensorCudaGraph(gas._evaluate, legs)
                captured.append("gas_spring_feedforward")
            plant = env.plant_gas
            compression = env.control.s0-env.robot.data.joint_pos[:, env._spring_index]
            plant.force_tensor_replay = TensorCudaGraph(plant._evaluate_force, compression)
            plant.async_finite_check = True
            captured.append("gas_spring_force")
    if backend == "gpu-compiled":
        # Observe methods consume already-read GPU tensors. Inductor can fuse
        # their physics-rate arithmetic and state transitions as one full graph,
        # while native PhysX read/write calls remain outside compilation.
        for name in ("jump_observer", "terrain_objectives"):
            observer = getattr(env, name, None)
            if observer is not None:
                observer.observe = torch.compile(observer.observe, fullgraph=True, dynamic=False)
                compiled.append(name)
    env.port_sampling_backend = backend
    return dict(backend=backend, captured=captured, compiled=compiled, triton_version=compiler_version, physics=physics,
                policy_step_remains_native=True, diagnostics="device peak snapshot")


def sampling_profiler(env, output):
    """Record a bounded post-warmup native sampling trace for a preflight."""
    from functools import wraps

    def label(owner, method, name):
        function = getattr(owner, method)

        @wraps(function)
        def measured(*args, **kwargs):
            with torch.profiler.record_function(name):
                return function(*args, **kwargs)

        setattr(owner, method, measured)

    for method in ("_step_imu_ekf", "_apply_motor_control", "_apply_plant_efforts", "_observe_jump",
                   "_get_rewards", "_get_dones", "_get_observations", "_reset_idx"):
        if hasattr(env, method):
            label(env, method, "Wheelbipe/"+method)
    label(env.sim, "step", "PhysX/step")
    label(env.scene, "write_data_to_sim", "PhysX/write_data")
    label(env.scene, "update", "PhysX/update_scene")

    def save_trace(profiler):
        profiler.export_chrome_trace(str(output/"sampling_trace.json"))
        summary = profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=60)
        (output/"sampling_profile.txt").write_text(summary+"\n")

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.device(env.device).type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(activities=activities,
        schedule=torch.profiler.schedule(wait=2, warmup=2, active=4, repeat=1),
        on_trace_ready=save_trace)
