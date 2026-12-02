from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "journey" / "optimized"

CANVAS = (1600, 900)
VIDEO_SIZE = (1280, 720)
FPS = 30
DURATION_SECONDS = 12
FRAME_COUNT = FPS * DURATION_SECONDS


@dataclass(frozen=True)
class StageAsset:
    index: int
    slug: str
    phase: str
    subtitle: str
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    motif: str


STAGES: list[StageAsset] = [
    StageAsset(0, "foundation", "Foundation", "Early clarity before the company exists", ((118, 188, 255), (255, 205, 130), (255, 248, 235)), "book"),
    StageAsset(1, "problem-insight", "Problem insight", "Turn frustration into a sharp problem statement", ((127, 228, 205), (255, 179, 120), (247, 255, 250)), "spark"),
    StageAsset(2, "discovery", "Discovery", "Interview, listen, and refine the signal", ((146, 235, 200), (255, 176, 122), (248, 255, 241)), "chat"),
    StageAsset(3, "icp", "ICP", "Aim at the buyer who can really care", ((160, 226, 255), (255, 210, 136), (245, 252, 255)), "target"),
    StageAsset(4, "cofounder", "Co-founder", "Align two people around one story", ((188, 240, 220), (255, 176, 146), (246, 255, 249)), "duo"),
    StageAsset(5, "prototype", "Prototype", "Make the first build feel believable", ((132, 234, 246), (255, 191, 120), (240, 252, 255)), "window"),
    StageAsset(6, "first-revenue", "First revenue", "Handle real objections and win trust", ((255, 196, 124), (255, 134, 149), (255, 248, 232)), "chart"),
    StageAsset(7, "pre-seed", "Pre-seed", "Pitch under pressure with conviction", ((255, 214, 148), (142, 236, 214), (255, 251, 235)), "pitch"),
    StageAsset(8, "seed", "Seed", "Spread the product narrative across the team", ((133, 246, 220), (138, 190, 255), (242, 255, 250)), "nodes"),
    StageAsset(9, "series-abc", "Series A/B/C", "Scale one clear story across the org", ((255, 192, 133), (168, 145, 255), (255, 247, 240)), "skyline"),
    StageAsset(10, "exit", "Exit", "High-stakes communication at maximum visibility", ((255, 232, 176), (152, 246, 255), (255, 252, 240)), "burst"),
]


def lerp_color(start: tuple[int, int, int], end: tuple[int, int, int], ratio: float) -> tuple[int, int, int]:
    return tuple(round(start[idx] + (end[idx] - start[idx]) * ratio) for idx in range(3))


def make_gradient(size: tuple[int, int], start: tuple[int, int, int], end: tuple[int, int, int]) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size)
    px = image.load()
    for y in range(height):
        vertical = y / max(height - 1, 1)
        for x in range(width):
            horizontal = x / max(width - 1, 1)
            ratio = min(1.0, max(0.0, (vertical * 0.74) + (horizontal * 0.26)))
            px[x, y] = lerp_color(start, end, ratio)
    return image


def add_soft_glow(layer: Image.Image, center: tuple[float, float], radius: float, color: tuple[int, int, int], alpha: int) -> None:
    x, y = center
    glow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(*color, alpha))
    glow = glow.filter(ImageFilter.GaussianBlur(radius / 3.2))
    layer.alpha_composite(glow)


def add_noise_dots(draw: ImageDraw.ImageDraw, width: int, height: int, accent: tuple[int, int, int]) -> None:
    for idx in range(28):
        cx = (idx * 173) % width
        cy = (idx * 97 + 80) % height
        r = 2 + (idx % 3)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*accent, 42))


def add_bands(draw: ImageDraw.ImageDraw, width: int, height: int, accent: tuple[int, int, int]) -> None:
    for idx in range(6):
        top = int(height * (0.12 + idx * 0.12))
        draw.rounded_rectangle((72 + idx * 44, top, width - 80 - idx * 12, top + 12), radius=6, fill=(*accent, 30))


def draw_book(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    w = 170 * scale
    h = 200 * scale
    draw.rounded_rectangle((cx - w, cy - h * 0.55, cx - 10, cy + h * 0.45), radius=26, fill=(*fill, 195), outline=(*accent, 210), width=4)
    draw.rounded_rectangle((cx + 10, cy - h * 0.55, cx + w, cy + h * 0.45), radius=26, fill=(*fill, 185), outline=(*accent, 210), width=4)
    draw.line((cx, cy - h * 0.58, cx, cy + h * 0.48), fill=(*accent, 210), width=5)
    for offset in range(4):
        y = cy - h * 0.35 + offset * 36 * scale
        draw.line((cx - w * 0.72, y, cx - w * 0.18, y), fill=(*accent, 160), width=3)
        draw.line((cx + w * 0.18, y, cx + w * 0.72, y), fill=(*accent, 160), width=3)


def draw_spark(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    points = [
        (cx - 18 * scale, cy - 112 * scale),
        (cx + 26 * scale, cy - 18 * scale),
        (cx - 4 * scale, cy - 18 * scale),
        (cx + 20 * scale, cy + 110 * scale),
        (cx - 58 * scale, cy + 10 * scale),
        (cx - 18 * scale, cy + 10 * scale),
    ]
    draw.polygon(points, fill=(*fill, 210), outline=(*accent, 230))
    draw.ellipse((cx - 150 * scale, cy - 150 * scale, cx + 150 * scale, cy + 150 * scale), outline=(*accent, 92), width=5)


def draw_chat(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    box = (cx - 180 * scale, cy - 84 * scale, cx + 120 * scale, cy + 46 * scale)
    box2 = (cx - 40 * scale, cy - 10 * scale, cx + 190 * scale, cy + 120 * scale)
    draw.rounded_rectangle(box, radius=36, fill=(*fill, 205), outline=(*accent, 215), width=4)
    draw.rounded_rectangle(box2, radius=36, fill=(*fill, 175), outline=(*accent, 160), width=4)
    draw.polygon([(cx - 88 * scale, cy + 46 * scale), (cx - 42 * scale, cy + 110 * scale), (cx - 22 * scale, cy + 42 * scale)], fill=(*fill, 205), outline=(*accent, 215))
    draw.polygon([(cx + 98 * scale, cy + 120 * scale), (cx + 144 * scale, cy + 172 * scale), (cx + 152 * scale, cy + 114 * scale)], fill=(*fill, 175), outline=(*accent, 160))
    for offset in (-58, 0, 58):
        draw.ellipse((cx + offset * scale - 12, cy - 18 * scale - 12, cx + offset * scale + 12, cy - 18 * scale + 12), fill=(*accent, 180))


def draw_target(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    for radius, alpha in ((180, 70), (124, 96), (70, 124), (26, 200)):
        draw.ellipse((cx - radius * scale, cy - radius * scale, cx + radius * scale, cy + radius * scale), outline=(*accent, alpha), width=10)
    draw.line((cx - 210 * scale, cy, cx + 210 * scale, cy), fill=(*accent, 130), width=4)
    draw.line((cx, cy - 210 * scale, cx, cy + 210 * scale), fill=(*accent, 130), width=4)
    draw.ellipse((cx - 24 * scale, cy - 24 * scale, cx + 24 * scale, cy + 24 * scale), fill=(*fill, 220))


def draw_duo(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    for offset in (-110, 110):
        draw.ellipse((cx + offset * scale - 52, cy - 160 * scale - 52, cx + offset * scale + 52, cy - 160 * scale + 52), fill=(*fill, 210), outline=(*accent, 210), width=4)
        draw.rounded_rectangle((cx + offset * scale - 76, cy - 92 * scale, cx + offset * scale + 76, cy + 160 * scale), radius=46, fill=(*fill, 170), outline=(*accent, 180), width=4)
    draw.line((cx - 18 * scale, cy - 30 * scale, cx + 18 * scale, cy + 12 * scale), fill=(*accent, 220), width=12)
    draw.line((cx + 18 * scale, cy - 30 * scale, cx - 18 * scale, cy + 12 * scale), fill=(*accent, 220), width=12)


def draw_window(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    w = 380 * scale
    h = 250 * scale
    draw.rounded_rectangle((cx - w, cy - h, cx + w, cy + h), radius=36, fill=(*fill, 185), outline=(*accent, 205), width=5)
    draw.line((cx - w, cy - h * 0.55, cx + w, cy - h * 0.55), fill=(*accent, 175), width=4)
    draw.line((cx, cy - h * 0.55, cx, cy + h), fill=(*accent, 150), width=4)
    draw.line((cx - w * 0.5, cy, cx + w * 0.5, cy), fill=(*accent, 150), width=4)
    draw.rounded_rectangle((cx - w * 0.72, cy - h * 0.32, cx - w * 0.16, cy - h * 0.02), radius=18, fill=(*accent, 130))
    draw.rounded_rectangle((cx + w * 0.12, cy + h * 0.06, cx + w * 0.7, cy + h * 0.36), radius=18, fill=(*accent, 88))


def draw_chart(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    heights = [120, 190, 280, 350]
    widths = [74, 74, 74, 74]
    x0 = cx - 190 * scale
    for idx, height in enumerate(heights):
        left = x0 + idx * 112 * scale
        draw.rounded_rectangle((left, cy + 170 * scale - height * scale, left + widths[idx] * scale, cy + 170 * scale), radius=18, fill=(*fill, 195), outline=(*accent, 190), width=4)
    draw.line((cx - 240 * scale, cy + 170 * scale, cx + 230 * scale, cy - 170 * scale), fill=(*accent, 210), width=12)
    draw.polygon([(cx + 230 * scale, cy - 170 * scale), (cx + 162 * scale, cy - 178 * scale), (cx + 202 * scale, cy - 112 * scale)], fill=(*accent, 220))


def draw_pitch(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    draw.rounded_rectangle((cx - 260 * scale, cy - 180 * scale, cx + 240 * scale, cy + 120 * scale), radius=30, fill=(*fill, 190), outline=(*accent, 210), width=5)
    draw.line((cx - 10 * scale, cy + 120 * scale, cx - 10 * scale, cy + 220 * scale), fill=(*accent, 210), width=8)
    draw.line((cx - 90 * scale, cy + 220 * scale, cx + 70 * scale, cy + 220 * scale), fill=(*accent, 210), width=8)
    draw.ellipse((cx - 360 * scale, cy - 10 * scale, cx - 300 * scale, cy + 50 * scale), fill=(*fill, 210), outline=(*accent, 210), width=4)
    draw.line((cx - 330 * scale, cy + 48 * scale, cx - 330 * scale, cy + 200 * scale), fill=(*accent, 210), width=7)
    draw.line((cx - 330 * scale, cy + 100 * scale, cx - 280 * scale, cy + 150 * scale), fill=(*accent, 190), width=6)


def draw_nodes(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    points = [
        (cx - 220 * scale, cy - 40 * scale),
        (cx - 72 * scale, cy - 160 * scale),
        (cx + 90 * scale, cy - 40 * scale),
        (cx - 150 * scale, cy + 150 * scale),
        (cx + 32 * scale, cy + 170 * scale),
        (cx + 220 * scale, cy + 48 * scale),
    ]
    for start, end in ((0, 1), (1, 2), (0, 3), (3, 4), (2, 5), (4, 5), (1, 4), (2, 4)):
        draw.line((*points[start], *points[end]), fill=(*accent, 165), width=6)
    for point in points:
        draw.ellipse((point[0] - 34 * scale, point[1] - 34 * scale, point[0] + 34 * scale, point[1] + 34 * scale), fill=(*fill, 215), outline=(*accent, 210), width=5)


def draw_skyline(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    base_y = cy + 220 * scale
    widths = [100, 82, 120, 86, 134, 96]
    heights = [220, 300, 420, 250, 350, 280]
    start_x = cx - 360 * scale
    for idx, (width, height) in enumerate(zip(widths, heights)):
        left = start_x + idx * 120 * scale
        draw.rounded_rectangle((left, base_y - height * scale, left + width * scale, base_y), radius=18, fill=(*fill, 185), outline=(*accent, 175), width=4)
        for row in range(4):
            wy = base_y - height * scale + 36 * scale + row * 58 * scale
            draw.line((left + 20 * scale, wy, left + width * scale - 20 * scale, wy), fill=(*accent, 92), width=3)
    draw.arc((cx - 420 * scale, cy - 320 * scale, cx + 420 * scale, cy + 380 * scale), start=198, end=344, fill=(*accent, 110), width=6)


def draw_burst(draw: ImageDraw.ImageDraw, center: tuple[int, int], scale: float, accent: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    cx, cy = center
    for idx in range(18):
        angle = math.radians(idx * 20)
        inner = 80 * scale
        outer = (260 + (idx % 3) * 48) * scale
        draw.line((cx + math.cos(angle) * inner, cy + math.sin(angle) * inner, cx + math.cos(angle) * outer, cy + math.sin(angle) * outer), fill=(*accent, 180), width=7)
    draw.ellipse((cx - 96 * scale, cy - 96 * scale, cx + 96 * scale, cy + 96 * scale), fill=(*fill, 220), outline=(*accent, 230), width=6)
    draw.ellipse((cx - 34 * scale, cy - 34 * scale, cx + 34 * scale, cy + 34 * scale), fill=(*accent, 220))


MOTIFS = {
    "book": draw_book,
    "spark": draw_spark,
    "chat": draw_chat,
    "target": draw_target,
    "duo": draw_duo,
    "window": draw_window,
    "chart": draw_chart,
    "pitch": draw_pitch,
    "nodes": draw_nodes,
    "skyline": draw_skyline,
    "burst": draw_burst,
}


def render_stage_image(stage: StageAsset, target_path: Path) -> None:
    width, height = CANVAS
    base = make_gradient(CANVAS, stage.palette[0], stage.palette[1]).convert("RGBA")
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    add_soft_glow(overlay, (width * 0.2, height * 0.16), 260, stage.palette[2], 130)
    add_soft_glow(overlay, (width * 0.76, height * 0.26), 220, stage.palette[1], 80)
    add_soft_glow(overlay, (width * 0.5, height * 0.78), 340, stage.palette[0], 65)

    draw.rounded_rectangle((90, 120, width - 90, height - 110), radius=48, outline=(*stage.palette[2], 92), width=2)
    draw.rounded_rectangle((120, 148, width - 120, height - 138), radius=40, outline=(*stage.palette[2], 54), width=2)
    add_bands(draw, width, height, stage.palette[2])
    add_noise_dots(draw, width, height, stage.palette[2])
    draw.arc((140, 120, width - 140, height + 80), start=200, end=338, fill=(*stage.palette[2], 84), width=5)

    motif_fill = lerp_color(stage.palette[2], (255, 255, 255), 0.45)
    MOTIFS[stage.motif](draw, (int(width * 0.5), int(height * 0.53)), 1.0, stage.palette[2], motif_fill)

    final = Image.alpha_composite(base, overlay).convert("RGB")
    final.save(target_path, quality=95)


def encode_video(image_path: Path, output_path: Path) -> None:
    width, height = VIDEO_SIZE
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        "zoompan="
        f"z='1.06+0.05*sin(on/42)':"
        f"x='iw/2-(iw/zoom/2)+sin(on/16)*20':"
        f"y='ih/2-(ih/zoom/2)+cos(on/19)*14':"
        f"d={FRAME_COUNT}:s={width}x{height}:fps={FPS},"
        "eq=saturation=1.08:contrast=1.04:brightness=0.02,"
        "noise=alls=6:allf=t,"
        "format=yuv420p"
    )
    command = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-vf",
        vf,
        "-t",
        str(DURATION_SECONDS),
        "-r",
        str(FPS),
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        poster_path = OUTPUT_DIR / f"stage-{stage.index}.png"
        video_path = OUTPUT_DIR / f"stage-{stage.index}.mp4"
        render_stage_image(stage, poster_path)
        encode_video(poster_path, video_path)
        poster_path.unlink(missing_ok=True)
        print(f"generated {video_path.name}")


if __name__ == "__main__":
    main()