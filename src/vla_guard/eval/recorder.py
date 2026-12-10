"""Annotated HUD GIF recorder for portfolio demos and side-by-side ablation replays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_STATUS_COLORS = {
    "NORMAL": (56, 189, 248),
    "ALERT": (248, 113, 113),
    "RECOVERING": (251, 191, 36),
    "SUCCESS": (52, 211, 153),
    "ABORTED_SAFE": (244, 114, 182),
}


class EpisodeGifRecorder:
    """Captures RGB episode frames with HUD overlays and exports lightweight portfolio GIFs."""

    def __init__(self, label: str, frame_size: int = 240) -> None:
        self.label = label
        self.frame_size = frame_size
        self.frames: list[Image.Image] = []

    def add_frame(
        self,
        rgb: np.ndarray | None,
        step: int,
        status: str = "NORMAL",
        banner: str = "",
    ) -> None:
        if rgb is None:
            base = Image.new("RGB", (self.frame_size, self.frame_size), color=(24, 24, 30))
        else:
            arr = np.asarray(rgb, dtype=np.uint8)
            base = Image.fromarray(arr).resize(
                (self.frame_size, self.frame_size), Image.Resampling.NEAREST
            )

        header_h = 26
        footer_h = 24
        canvas = Image.new(
            "RGB",
            (self.frame_size, self.frame_size + header_h + footer_h),
            color=(15, 23, 42),
        )
        canvas.paste(base, (0, header_h))
        draw = ImageDraw.Draw(canvas)

        color = _STATUS_COLORS.get(status, (148, 163, 184))
        draw.rectangle([0, 0, self.frame_size, header_h], fill=(15, 23, 42))
        draw.rectangle([0, header_h - 2, self.frame_size, header_h], fill=color)
        draw.text((8, 6), f"{self.label} | t={step:03d}", fill=(241, 245, 249))
        draw.text((self.frame_size - 86, 6), status[:12], fill=color)

        y_foot = header_h + self.frame_size
        draw.rectangle([0, y_foot, self.frame_size, y_foot + footer_h], fill=(15, 23, 42))
        footer_text = (banner or "Nominal execution")[:36]
        draw.text((8, y_foot + 5), footer_text, fill=(203, 213, 225))
        self.frames.append(canvas)

    def save_gif(self, path: Path, fps: int = 10, stride: int = 1, colors: int = 64) -> Path:
        if not self.frames:
            raise ValueError("Cannot save GIF with zero recorded frames.")
        path.parent.mkdir(parents=True, exist_ok=True)
        sampled = self.frames[:: max(1, stride)]
        if sampled[-1] is not self.frames[-1]:
            sampled.append(self.frames[-1])
        quantized = [f.quantize(colors=colors, dither=Image.Dither.NONE) for f in sampled]
        duration_ms = max(20, int(1000 / max(1, fps)))
        quantized[0].save(
            path,
            save_all=True,
            append_images=quantized[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return path


def save_side_by_side_gif(
    left: EpisodeGifRecorder,
    right: EpisodeGifRecorder,
    output_path: Path,
    fps: int = 10,
    gap_px: int = 12,
    stride: int = 2,
    colors: int = 64,
) -> Path:
    """Stitch two EpisodeGifRecorders (e.g. No-Guard vs VLA-Guard) into one compact GIF."""
    if not left.frames or not right.frames:
        raise ValueError("Both recorders must contain at least one frame.")

    total = max(len(left.frames), len(right.frames))
    w_l, h_l = left.frames[0].size
    w_r, h_r = right.frames[0].size
    out_w = w_l + gap_px + w_r
    out_h = max(h_l, h_r)

    indices = list(range(0, total, max(1, stride)))
    if indices[-1] != total - 1:
        indices.append(total - 1)

    combined: list[Image.Image] = []
    for i in indices:
        fl = left.frames[min(i, len(left.frames) - 1)]
        fr = right.frames[min(i, len(right.frames) - 1)]
        canvas = Image.new("RGB", (out_w, out_h), color=(11, 17, 32))
        canvas.paste(fl, (0, 0))
        canvas.paste(fr, (w_l + gap_px, 0))
        combined.append(canvas.quantize(colors=colors, dither=Image.Dither.NONE))

    # Hold final frame briefly so viewers can read the outcome
    combined.extend([combined[-1]] * max(4, fps // 2))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(1000 / max(1, fps)))
    combined[0].save(
        output_path,
        save_all=True,
        append_images=combined[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return output_path
