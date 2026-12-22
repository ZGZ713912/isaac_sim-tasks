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
    if backend not in ("eager", "cuda-graph"):
        raise ValueError("Unknown Wheelbipe sampling backend")
    captured = []
    if backend == "cuda-graph":
        if torch.device(env.device).type != "cuda":
            raise ValueError("CUDA graph sampling requires GPU physics and tensors")
        with torch.inference_mode():
            if env.ekf_imu is not None:
                env.ekf_imu.enable_cuda_graph()
                captured.append("imu_ekf_200hz")
            q = env.robot.data.joint_pos[:, env.motor_ids]
            legs = q[:, (0, 1, 3, 4)]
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
            compression = env.control.s0-env.robot.data.joint_pos[:, env.spring_ids]
            plant.force_tensor_replay = TensorCudaGraph(plant._evaluate_force, compression)
            plant.async_finite_check = True
            captured.append("gas_spring_force")
    env.port_sampling_backend = backend
    return dict(backend=backend, captured=captured, physics_device=str(env.device),
                policy_step_remains_native=True, diagnostics="device peak snapshot")
