"""Live telemetry broadcaster for Foxglove Studio (native Foxglove WebSocket v1 + optional ROS2 rclpy)."""
from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
from typing import Any

import websockets


def _json_schema_for_fields(title: str, fields: list[str]) -> str:
    props = {f: {"type": "number"} for f in fields}
    return json.dumps({"title": title, "type": "object", "properties": props})


class FoxgloveBroadcaster:
    """Non-blocking Foxglove WebSocket v1 server (json encoding, zero ROS2 dependency)."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host = host
        self.port = int(port)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._clients: dict[Any, dict[int, int]] = {}  # ws -> {channel_id: subscription_id}
        self._ready = threading.Event()

        self.channels = [
            {
                "id": 1,
                "topic": "/mujoco/chassis",
                "encoding": "json",
                "schemaName": "mujoco.Chassis",
                "schema": _json_schema_for_fields(
                    "Chassis",
                    [
                        "t",
                        "height_m",
                        "height_cmd",
                        "vx_m_s",
                        "vx_cmd",
                        "wz_rad_s",
                        "wz_cmd",
                        "tilt_deg",
                        "eq_viol_m",
                        "torque_peak_nm",
                    ],
                ),
            },
            {
                "id": 2,
                "topic": "/mujoco/joints",
                "encoding": "json",
                "schemaName": "mujoco.Joints",
                "schema": _json_schema_for_fields(
                    "Joints",
                    [
                        "L_hip_q",
                        "L_knee_q",
                        "R_hip_q",
                        "R_knee_q",
                        "L_wheel_dq",
                        "R_wheel_dq",
                        "L_hip_torque",
                        "L_knee_torque",
                        "R_hip_torque",
                        "R_knee_torque",
                        "L_wheel_torque",
                        "R_wheel_torque",
                    ],
                ),
            },
            {
                "id": 3,
                "topic": "/mujoco/targets",
                "encoding": "json",
                "schemaName": "mujoco.Targets",
                "schema": _json_schema_for_fields(
                    "Targets",
                    [
                        "L_hip_target",
                        "L_knee_target",
                        "R_hip_target",
                        "R_knee_target",
                        "L_wheel_target",
                        "R_wheel_target",
                    ],
                ),
            },
        ]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        async def _serve():
            async with websockets.serve(
                self._handler,
                self.host,
                self.port,
                subprotocols=["foxglove.websocket.v1"],
            ):
                self._ready.set()
                await asyncio.Future()

        try:
            self._loop.run_until_complete(_serve())
        except Exception as exc:
            print(f"[foxglove] server stopped: {exc}")
            self._ready.set()

    async def _handler(self, ws) -> None:
        self._clients[ws] = {}
        try:
            await ws.send(
                json.dumps(
                    {
                        "op": "serverInfo",
                        "name": "mujoco-sim2sim",
                        "capabilities": [],
                        "supportedEncodings": ["json"],
                    }
                )
            )
            await ws.send(json.dumps({"op": "advertise", "channels": self.channels}))
            async for raw in ws:
                if isinstance(raw, str):
                    msg = json.loads(raw)
                    op = msg.get("op")
                    if op == "subscribe":
                        subs = self._clients.get(ws)
                        if subs is not None:
                            for s in msg.get("subscriptions", []):
                                subs[int(s["channelId"])] = int(s["id"])
                    elif op == "unsubscribe":
                        subs = self._clients.get(ws)
                        if subs is not None:
                            sub_ids = set(int(x) for x in msg.get("subscriptionIds", []))
                            for cid in [k for k, v in subs.items() if v in sub_ids]:
                                del subs[cid]
        except Exception:
            pass
        finally:
            self._clients.pop(ws, None)

    def publish(self, channel_id: int, payload: dict[str, float]) -> None:
        if self._loop is None or not self._clients:
            return
        ts_ns = time.time_ns()
        body = json.dumps(payload).encode("utf-8")

        async def _send_all():
            for ws, subs in list(self._clients.items()):
                sub_id = subs.get(channel_id)
                if sub_id is None:
                    continue
                frame = struct.pack("<BIQ", 1, sub_id, ts_ns) + body
                try:
                    await ws.send(frame)
                except Exception:
                    pass

        asyncio.run_coroutine_threadsafe(_send_all(), self._loop)

    def close(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)


class Ros2ValueBroadcaster:
    """Optional ROS 2 std_msgs/Float64 publisher (mirrors RMCS ValueBroadcaster when rclpy is available)."""

    def __init__(self, prefix: str = "/mujoco"):
        import rclpy
        from std_msgs.msg import Float64

        self._rclpy = rclpy
        self._Float64 = Float64
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("mujoco_value_broadcaster")
        self.prefix = prefix.rstrip("/")
        self._pubs: dict[str, Any] = {}

    def publish_dict(self, data: dict[str, float]) -> None:
        for k, v in data.items():
            pub = self._pubs.get(k)
            if pub is None:
                pub = self.node.create_publisher(self._Float64, f"{self.prefix}/{k}", 10)
                self._pubs[k] = pub
            msg = self._Float64()
            msg.data = float(v)
            pub.publish(msg)

    def close(self) -> None:
        try:
            self.node.destroy_node()
        except Exception:
            pass
