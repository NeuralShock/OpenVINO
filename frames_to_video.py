from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class PreviewVideoConfig:
    input_pattern: str
    output_file: str
    fps: int = 8
    codec: str = "libx264"
    pixel_format: str = "yuv420p"
    overwrite: bool = True
    scene_metadata: Optional[str] = None


class FFmpegPreviewVideoBuilder:
    def __init__(self, config: PreviewVideoConfig):
        self.config = config

    def validate(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not installed or not available on PATH")
        if self.config.fps <= 0:
            raise ValueError("fps must be a positive integer")
        output_path = Path(self.config.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    def command(self) -> list[str]:
        cmd = ["ffmpeg"]
        if self.config.overwrite:
            cmd.append("-y")
        cmd.extend(
            [
                "-framerate",
                str(self.config.fps),
                "-i",
                self.config.input_pattern,
                "-c:v",
                self.config.codec,
                "-pix_fmt",
                self.config.pixel_format,
                self.config.output_file,
            ]
        )
        return cmd

    def build(self) -> Path:
        self.validate()
        result = subprocess.run(self.command(), check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                "ffmpeg failed\n"
                f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
            )
        output = Path(self.config.output_file)
        self.write_sidecar(output)
        return output

    def write_sidecar(self, output: Path) -> Path:
        sidecar = output.with_suffix(output.suffix + ".json")
        payload = {"config": asdict(self.config), "ffmpeg_command": self.command()}
        if self.config.scene_metadata and Path(self.config.scene_metadata).exists():
            payload["scene_metadata"] = json.loads(Path(self.config.scene_metadata).read_text(encoding="utf-8"))
        sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return sidecar


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a simple preview MP4 from numbered PNG frames.")
    parser.add_argument("--input-pattern", required=True, help='ffmpeg-style input pattern, e.g. "./scene/keyframe_%%03d.png"')
    parser.add_argument("--output-file", required=True, help="Output mp4 path")
    parser.add_argument("--fps", type=int, default=8, help="Frames per second (default: 8)")
    parser.add_argument("--codec", default="libx264", help="ffmpeg video codec")
    parser.add_argument("--pixel-format", default="yuv420p", help="ffmpeg pixel format")
    parser.add_argument("--scene-metadata", default=None, help="Optional scene metadata.json path to embed in a sidecar file")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not pass -y to ffmpeg")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    builder = FFmpegPreviewVideoBuilder(
        PreviewVideoConfig(
            input_pattern=args.input_pattern,
            output_file=args.output_file,
            fps=args.fps,
            codec=args.codec,
            pixel_format=args.pixel_format,
            overwrite=not args.no_overwrite,
            scene_metadata=args.scene_metadata,
        )
    )
    output = builder.build()
    print(f"Saved preview video to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
