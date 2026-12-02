from __future__ import annotations

import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "journey" / "optimized"

WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION_SECONDS = 12


@dataclass(frozen=True)
class StageVideo:
    index: int
    slug: str
    note: str
    source_url: str


STAGES: list[StageVideo] = [
    StageVideo(0, "foundation-office", "Founder alone at a desk, early work energy.", "https://cdn.pixabay.com/video/2021/01/03/61037-497754241_large.mp4"),
    StageVideo(1, "problem-insight-night-phone", "Night, phone, reflective problem insight.", "https://cdn.pixabay.com/video/2023/06/30/169445-841382824_large.mp4"),
    StageVideo(2, "discovery-street-walk", "Walking in the city, discovery and customer signal.", "https://cdn.pixabay.com/video/2016/11/29/6590-193729460_large.mp4"),
    StageVideo(3, "icp-whiteboard", "Narrowing the target on a whiteboard.", "https://cdn.pixabay.com/video/2015/12/11/1658-148614500_medium.mp4"),
    StageVideo(4, "cofounder-handshake", "Two people closing an agreement.", "https://cdn.pixabay.com/video/2021/01/17/62216-502889164_large.mp4"),
    StageVideo(5, "prototype-building", "Hands on keyboard, building the prototype.", "https://cdn.pixabay.com/video/2016/05/12/3174-166338976_large.mp4"),
    StageVideo(6, "first-revenue-contract", "Contract, agreement, first commercial proof.", "https://cdn.pixabay.com/video/2024/02/02/198890-909564521_large.mp4"),
    StageVideo(7, "preseed-pitch", "Conference or pitch room atmosphere.", "https://cdn.pixabay.com/video/2015/10/16/1035-142621331_large.mp4"),
    StageVideo(8, "seed-team-office", "Team building together in an office.", "https://cdn.pixabay.com/video/2020/08/03/46285-446732353_large.mp4"),
    StageVideo(9, "series-growth-skyline", "City skyline and scale.", "https://cdn.pixabay.com/video/2021/10/12/91744-636709154_large.mp4"),
    StageVideo(10, "exit-fireworks", "Exit and celebration.", "https://cdn.pixabay.com/video/2026/01/08/326677_large.mp4"),
]


def download_file(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "ProjectX/1.0"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as handle:
        handle.write(response.read())


def encode_stage_video(source_path: Path, destination: Path) -> None:
    filter_chain = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},"
        f"fps={FPS},"
        "eq=saturation=1.03:contrast=1.02:brightness=0.01,"
        "format=yuv420p"
    )
    command = [
        "ffmpeg",
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(source_path),
        "-t",
        str(DURATION_SECONDS),
        "-vf",
        filter_chain,
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        str(destination),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        for stage in STAGES:
            source_path = temp_root / f"{stage.slug}.mp4"
            output_path = OUTPUT_DIR / f"stage-{stage.index}.mp4"
            download_file(stage.source_url, source_path)
            encode_stage_video(source_path, output_path)
            print(f"synced stage-{stage.index}.mp4 :: {stage.note}")


if __name__ == "__main__":
    main()