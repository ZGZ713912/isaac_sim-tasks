"""Isaac Sim viewport for the V100 depth-trigger demonstration."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np


PALETTE = ((.98, .23, .08), (.98, .45, .08), (.98, .69, .10), (.86, .84, .12),
           (.35, .78, .22), (.08, .74, .53), (.04, .71, .85), (.16, .46, .96), (.40, .23, .91))


def create_camera(stage, path, eye, target):
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateHorizontalApertureAttr(24.)
    camera.CreateFocalLengthAttr(20.)
    camera.AddTransformOp().Set(Gf.Matrix4d(1.).SetLookAt(
        Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0., 0., 1.)).GetInverse())
    return camera


def _capture(env, viewport):
    from omni.kit.viewport.utility import capture_viewport_to_buffer
    from PIL import Image

    result = {}

    def on_pixels(buffer, size, width, height, pixel_format):
        try:
            try:
                raw = memoryview(buffer).tobytes()
            except TypeError:
                pointer = ctypes.pythonapi.PyCapsule_GetPointer
                pointer.restype = ctypes.c_void_p
                pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                raw = ctypes.string_at(pointer(buffer, None), size)
            if size != width*height*4 or len(raw) != size:
                raise ValueError(f"Expected RGBA8 from the viewport, got {pixel_format}")
            result["image"] = Image.frombytes("RGBA", (width, height), raw).convert("RGB")
        except Exception as error:
            result["error"] = error

    job = capture_viewport_to_buffer(viewport, on_pixels)
    for _ in range(60):
        env.sim.render()
        if result:
            break
    if "error" in result:
        raise result["error"]
    if not result:
        raise RuntimeError(f"Isaac viewport capture did not return pixels ({job!r})")
    return result["image"]


class JumpViewer:
    def __init__(self, env, output: Path, *, video=False):
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import UsdGeom

        self.env, self.output = env, output
        self.encoder, self.encoder_log = None, None
        self.frames = 0
        self.status = "APPROACH"
        self.detail = ""
        stage = env.sim.stage
        root = "/World/V100DepthDisplay"
        self.cloud = UsdGeom.PointInstancer.Define(stage, root)
        targets = []
        for i, color in enumerate(PALETTE):
            point = UsdGeom.Sphere.Define(stage, f"{root}/Color{i}")
            point.CreateRadiusAttr(.0028)
            point.CreateDisplayColorAttr([color])
            targets.append(point.GetPath())
        self.cloud.CreatePrototypesRel().SetTargets(targets)
        self.viewport = get_active_viewport()
        if self.viewport is None:
            raise RuntimeError("Isaac Sim has no active viewport")
        camera = create_camera(stage, "/World/V100Overview", (1.25, -2.25, 1.30), (-.18, 0., .18))
        self.viewport.set_active_camera(camera.GetPath())
        self.viewport.resolution = (960, 540)
        self.panel = ui.Window("V100 automatic step jump", width=450, height=108)
        with self.panel.frame:
            with ui.VStack(spacing=4):
                self.label = ui.Label("", word_wrap=True)
        if video:
            self.encoder_log = (output/"ffmpeg.log").open("xb")
            try:
                self.encoder = subprocess.Popen([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                    "-pixel_format", "rgb24", "-video_size", "960x540", "-framerate", "25",
                    "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-threads", "2", "-movflags", "+faststart", str(output/"auto_jump.mp4"),
                ], stdin=subprocess.PIPE, stdout=self.encoder_log, stderr=self.encoder_log)
            except BaseException:
                self.encoder_log.close()
                raise

    def update(self, step):
        if step % 2:
            return
        self._refresh()
        if self.encoder is not None:
            self._frame()

    def _refresh(self):
        from pxr import Vt

        env = self.env
        points, ranges = env.sensor.display_points()
        color_idx = np.clip(((ranges-.07)/.43*len(PALETTE)).astype(np.int32), 0, len(PALETTE)-1)
        self.cloud.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        self.cloud.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(color_idx))
        requested = int(env.request_count[0]) > 0
        if bool(env.succeeded[0]):
            self.status = "STABLE ON PLATFORM"
        elif bool(env.terminated[0]):
            self.status = "TERMINATED"
        elif bool(env.entered_air[0]):
            self.status = "FLIGHT / LANDING"
        elif requested:
            self.status = "JUMP REQUESTED"
        self.detail = f"{env.common_step_counter*env.step_dt:.2f} s | valid display points {len(points)}"
        if requested:
            self.detail += f" | request at {float(env.request_dx[0])*100:.1f} cm (sim)"
        elif env.perception is not None:
            step_prob, distance, request_prob = (float(t[0]) for t in env.perception)
            if step_prob >= .5:
                self.detail += f" | edge estimate {distance*100:.1f} cm | step {step_prob:.2f} | timing {request_prob:.2f}"
        self.label.text = self.status+"\n"+self.detail+"\nRadial depth  7 cm (warm) to 50 cm (cool)"

    def _frame(self):
        from PIL import ImageDraw

        image = _capture(self.env, self.viewport).resize((960, 540))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 475, 960, 540), fill=(19, 27, 38))
        draw.text((14, 484), f"V100   {self.status}\n{self.detail}\nDepth: warm (7 cm) to cool (50 cm)", fill="white")
        if self.encoder is not None:
            self.encoder.stdin.write(image.tobytes())
            self.frames += 1
        return image

    def save(self):
        self._refresh()
        self._frame().save(self.output/"viewport.png")

    def close(self):
        try:
            if self.encoder is not None:
                self.encoder.stdin.close()
                if self.encoder.wait(timeout=15) != 0:
                    raise RuntimeError(f"ffmpeg failed with exit status {self.encoder.returncode}")
        finally:
            if self.encoder_log is not None:
                self.encoder_log.close()
            self.panel.destroy()
