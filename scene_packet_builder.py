from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ov_image_gen import ImageGenConfig, OpenVINOImageGenerator


DEFAULT_NEGATIVE = (
    "blurry, low quality, extra limbs, extra fingers, deformed hands, duplicate skateboard, "
    "cropped body, cut off feet, warped face, traffic, crowd, text, watermark"
)


@dataclass
class SceneDefinition:
    scene_id: str
    prompt: str
    negative_prompt: str = DEFAULT_NEGATIVE
    width: int = 512
    height: int = 512
    steps: int = 20
    images: int = 1
    seed: Optional[int] = None
    dialogue: str = ""
    notes: str = ""
    prefix: str = "keyframe"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int) -> "SceneDefinition":
        payload = dict(data)
        known_keys = {
            "scene_id", "prompt", "negative_prompt", "width", "height", "steps",
            "images", "seed", "dialogue", "notes", "prefix"
        }
        scene_id = str(payload.pop("scene_id", f"scene_{index:03d}"))
        prompt = str(payload.pop("prompt"))
        negative_prompt = str(payload.pop("negative_prompt", DEFAULT_NEGATIVE))
        return cls(
            scene_id=scene_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=int(payload.pop("width", 512)),
            height=int(payload.pop("height", 512)),
            steps=int(payload.pop("steps", 20)),
            images=int(payload.pop("images", 1)),
            seed=payload.pop("seed", None),
            dialogue=str(payload.pop("dialogue", "")),
            notes=str(payload.pop("notes", "")),
            prefix=str(payload.pop("prefix", "keyframe")),
            extra={k: v for k, v in payload.items() if k not in known_keys},
        )


@dataclass
class ScenePacketConfig:
    model_dir: str
    scene_file: str
    base_outdir: str = "./project_out"
    device: str = "AUTO"
    default_width: int = 512
    default_height: int = 512
    default_steps: int = 20
    default_images: int = 1


class ScenePacketBuilder:
    def __init__(self, config: ScenePacketConfig):
        self.config = config
        self.base_outdir = Path(config.base_outdir)

    def load_scenes(self) -> list[SceneDefinition]:
        scene_path = Path(self.config.scene_file)
        if not scene_path.exists():
            raise FileNotFoundError(f"Scene file not found: {scene_path}")
        raw = json.loads(scene_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Scene file must contain a JSON list")
        return [SceneDefinition.from_dict(item, idx) for idx, item in enumerate(raw, start=1)]

    def scene_to_generator(self, scene: SceneDefinition) -> OpenVINOImageGenerator:
        outdir = self.base_outdir / scene.scene_id
        image_config = ImageGenConfig(
            model_dir=self.config.model_dir,
            prompt=scene.prompt,
            negative_prompt=scene.negative_prompt,
            width=scene.width or self.config.default_width,
            height=scene.height or self.config.default_height,
            steps=scene.steps or self.config.default_steps,
            images=scene.images or self.config.default_images,
            seed=scene.seed,
            device=self.config.device,
            outdir=str(outdir),
            prefix=scene.prefix,
            save_metadata=False,
        )
        return OpenVINOImageGenerator(image_config)

    def write_scene_files(self, scene: SceneDefinition, outdir: Path, saved_files: list[Path]) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "prompt.txt").write_text(scene.prompt + "\n", encoding="utf-8")
        (outdir / "negative_prompt.txt").write_text(scene.negative_prompt + "\n", encoding="utf-8")
        packet = {
            "scene": asdict(scene),
            "saved_files": [str(p) for p in saved_files],
            "generator_config": asdict(self.scene_to_generator(scene).config),
            "runtime": asdict(self.scene_to_generator(scene).runtime),
        }
        (outdir / "metadata.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")

    def build_scene(self, scene: SceneDefinition) -> list[Path]:
        generator = self.scene_to_generator(scene)
        saved = generator.generate()
        self.write_scene_files(scene, Path(generator.config.outdir), saved)
        return saved

    def build_all(self) -> dict[str, list[Path]]:
        self.base_outdir.mkdir(parents=True, exist_ok=True)
        output: dict[str, list[Path]] = {}
        for scene in self.load_scenes():
            output[scene.scene_id] = self.build_scene(scene)
        return output


SAMPLE_SCENES = [
    {
        "scene_id": "scene_001_character_anchor",
        "prompt": "Professional realistic video style. Full body view of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, standing with a skateboard on an empty suburban street, natural daylight, realistic proportions, clean background.",
        "notes": "Character anchor frame"
    },
    {
        "scene_id": "scene_002_motion_setup",
        "prompt": "Professional realistic video style. A thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, slowly rolling on a skateboard down an empty suburban street, side view, full body visible, natural daylight, realistic motion, quiet neighborhood.",
        "dialogue": "Oh, that homework assignment was so hard. Don't you think? Gosh, I don't know, maybe?",
        "notes": "Motion setup shot"
    },
    {
        "scene_id": "scene_003_expression_close",
        "prompt": "Professional realistic video style. Close shot of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, looking mildly frustrated while speaking casually on a quiet suburban street, natural daylight, realistic face, subtle expression.",
        "dialogue": "Oh, that homework assignment was so hard. Don't you think? Gosh, I don't know, maybe?",
        "notes": "Expression and dialogue reference"
    }
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build scene packets and keyframes from a JSON scene list.")
    parser.add_argument("--model-dir", required=True, help="Path to an OpenVINO image model directory")
    parser.add_argument("--scene-file", required=False, help="Path to a JSON list of scenes")
    parser.add_argument("--base-outdir", default="./project_out", help="Base output directory")
    parser.add_argument("--device", default="AUTO", help="OpenVINO device: AUTO, CPU, GPU, or NPU")
    parser.add_argument("--write-sample-scenes", action="store_true", help="Write a starter scenes.json and exit")
    parser.add_argument("--sample-scenes-path", default="./scenes.json", help="Where to write the starter scenes.json")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.write_sample_scenes:
        outpath = Path(args.sample_scenes_path)
        outpath.write_text(json.dumps(SAMPLE_SCENES, indent=2), encoding="utf-8")
        print(f"Wrote sample scenes to {outpath}")
        return 0

    if not args.scene_file:
        parser.error("--scene-file is required unless --write-sample-scenes is used")

    builder = ScenePacketBuilder(
        ScenePacketConfig(
            model_dir=args.model_dir,
            scene_file=args.scene_file,
            base_outdir=args.base_outdir,
            device=args.device,
        )
    )
    built = builder.build_all()
    total = sum(len(v) for v in built.values())
    print(f"Built {len(built)} scene packet(s) and saved {total} image(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
