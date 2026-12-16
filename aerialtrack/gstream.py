"""GStreamer pipelines for the drone video path.

Two parts:

  Pipeline string builders      pure functions that return gst-launch style descriptions, testable without
                                GStreamer. They cover a file or test source, RTSP in and out, and a Jetson
                                variant with hardware decode and encode.
  GstBridge                     a Python bridge: appsink hands frames to a callback (detector, tracker,
                                privacy filter, drawing) and appsrc pushes the result downstream. It needs
                                PyGObject (Ubuntu: python3-gi gir1.2-gst-plugins-base-1.0).

Tested here: the string builders, and the bridge with videotestsrc to a file on a Linux CPU with
GStreamer 1.24. NOT tested here: RTSP sources and sinks, any network stream, the Jetson hardware
elements (nvv4l2decoder, nvvidconv, nvv4l2h264enc) and macOS.

Privacy order matters: the privacyblur element sits before anything that stores or sends frames.
In the bridge the callback receives frames that are already blurred if the pipeline contains the element.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import numpy as np

CAPS_BGR = "video/x-raw,format=BGR"


def polygon_arg(poly: Sequence[Sequence[float]], fmt: str = "{:.1f}") -> str:
    """Polygon to the string form that the privacyblur element expects: x,y;x,y;..."""
    return ";".join(f"{fmt.format(x)},{fmt.format(y)}" for x, y in poly)


def privacy_element(poly: Optional[Sequence[Sequence[float]]] = None, normalized: bool = False, mode: str = "outside", block: int = 16) -> str:
    parts = ["privacyblur"]
    if poly is not None:
        parts.append(f'polygon="{polygon_arg(poly, "{:.4f}" if normalized else "{:.1f}")}"')
        parts.append(f"normalized={'true' if normalized else 'false'}")
    parts += [f"mode={mode}", f"block-size={block}"]
    return " ".join(parts)


def source_element(source: str, rtsp_latency_ms: int = 100) -> str:
    """File path, rtsp:// URL, or the literal 'test' for videotestsrc."""
    if source == "test":
        return "videotestsrc is-live=false pattern=ball ! video/x-raw,width=640,height=480,framerate=30/1"
    if source.startswith("rtsp://"):
        return f"rtspsrc location={source} latency={rtsp_latency_ms} ! rtph264depay ! h264parse ! avdec_h264"
    if not os.path.splitext(source)[1]:
        raise ValueError("source must be 'test', an rtsp:// URL or a file with an extension")
    return f"filesrc location={source} ! decodebin"


def sink_element(sink: str, bitrate_kbps: int = 2000) -> str:
    """'display', 'null', an rtsp:// URL to publish to (needs an RTSP server such as MediaMTX) or a .mp4 path."""
    if sink == "display":
        return "videoconvert ! autovideosink"
    if sink == "null":
        return "fakesink sync=false"
    if sink.startswith("rtsp://"):
        return f"videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast bitrate={bitrate_kbps} ! h264parse ! rtspclientsink location={sink}"
    if sink.endswith(".mp4"):
        return f"videoconvert ! x264enc speed-preset=ultrafast bitrate={bitrate_kbps} ! h264parse ! mp4mux ! filesink location={sink}"
    raise ValueError("sink must be display, null, an rtsp:// URL or a .mp4 path")


def privacy_pipeline(source: str, sink: str, poly: Optional[Sequence[Sequence[float]]] = None, normalized: bool = False, mode: str = "outside", block: int = 16) -> str:
    """Source, blur, sink. With poly=None the blur element passes frames through."""
    return " ! ".join([source_element(source), "videoconvert", CAPS_BGR, privacy_element(poly, normalized, mode, block), sink_element(sink)])


def jetson_rtsp_pipeline(rtsp_in: str, rtsp_out: str, poly: Optional[Sequence[Sequence[float]]] = None, normalized: bool = True, bitrate_bps: int = 4_000_000) -> str:
    """Hardware decode and encode. The blur runs on the CPU in system memory between nvvidconv and the encoder.
    NOT tested: written from the element names in NVIDIA's documentation. Check them with gst-inspect-1.0 on the device."""
    return " ! ".join([
        f"rtspsrc location={rtsp_in} latency=100", "rtph264depay", "h264parse", "nvv4l2decoder",
        "nvvidconv", "video/x-raw,format=BGRx", "videoconvert", CAPS_BGR,
        privacy_element(poly, normalized), "videoconvert", "video/x-raw,format=I420", "nvvidconv",
        "nvv4l2h264enc bitrate=%d" % bitrate_bps, "h264parse", f"rtspclientsink location={rtsp_out}",
    ])


def gst_available() -> bool:
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # noqa: F401

        return True
    except Exception:
        return False


class GstBridge:
    """appsink -> callback(frame_bgr, frame_index) -> appsrc.

    The input description must end in a video/x-raw,format=BGR caps filter (privacy_pipeline does that
    up to the blur). The output description starts at appsrc. The callback returns the frame to send on,
    or None to drop it.
    """

    def __init__(self, input_desc: str, output_desc: str, callback: Callable[[np.ndarray, int], Optional[np.ndarray]], fps: int = 30):
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp  # noqa: F401  (GstApp adds the appsink methods)

        Gst.init(None)
        self.Gst = Gst
        self.callback, self.fps = callback, fps
        self.input = Gst.parse_launch(input_desc + " ! appsink name=sink emit-signals=false sync=false max-buffers=4 drop=false")
        self.sink = self.input.get_by_name("sink")
        self.output_desc = output_desc
        self.output = None
        self.src = None
        self.frames_in = self.frames_out = 0

    def _open_output(self, w: int, h: int) -> None:
        Gst = self.Gst
        self.output = Gst.parse_launch(f"appsrc name=src is-live=false format=time caps=video/x-raw,format=BGR,width={w},height={h},framerate={self.fps}/1 ! {self.output_desc}")
        self.src = self.output.get_by_name("src")
        self.output.set_state(Gst.State.PLAYING)

    def run(self, max_frames: Optional[int] = None, timeout_s: float = 60.0) -> int:
        Gst = self.Gst
        self.input.set_state(Gst.State.PLAYING)
        dur = Gst.SECOND // self.fps
        try:
            while max_frames is None or self.frames_in < max_frames:
                sample = self.sink.try_pull_sample(int(timeout_s * Gst.SECOND))
                if sample is None:
                    break
                caps = sample.get_caps().get_structure(0)
                w, h = caps.get_value("width"), caps.get_value("height")
                buf = sample.get_buffer()
                ok, info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                frame = np.frombuffer(info.data, dtype=np.uint8).reshape(h, w, 3).copy()
                buf.unmap(info)
                idx = self.frames_in
                self.frames_in += 1
                out = self.callback(frame, idx)
                if out is None:
                    continue
                if self.output is None:
                    self._open_output(w, h)
                ob = Gst.Buffer.new_wrapped(np.ascontiguousarray(out, dtype=np.uint8).tobytes())
                ob.pts, ob.duration = self.frames_out * dur, dur
                self.src.emit("push-buffer", ob)
                self.frames_out += 1
        finally:
            self.input.set_state(Gst.State.NULL)
            if self.output is not None:
                self.src.emit("end-of-stream")
                bus = self.output.get_bus()
                bus.timed_pop_filtered(10 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
                self.output.set_state(Gst.State.NULL)
        return self.frames_out
