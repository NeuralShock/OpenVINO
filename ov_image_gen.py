from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image

try:
    import torch
except Exception:  # pragma: no cover - optional at import time
    torch = None

try:
    import openvino_genai
except Exception as exc:  # pragma: no cover - fail fast at runtime instead
    openvino_genai = None
    _OPENVINO_IMPORT_ERROR = exc
else:
    _OPENVINO_IMPORT_ERROR = None


@dataclass
class RuntimeInfo:
    preferred_torch_device: str
    torch_version: Optional[str]
    xpu_available: bool
    xpu_device_name: Optional[str]
    selected_openvino_device: str


@dataclass
class ImageGenConfig:
    model_dir: str
    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 20
    images: int = 1
    seed: Optional[int] = None
    device: str = "AUTO"
    outdir: str = "./output"
    prefix: str = "frame"
    save_metadata: bool = True


class IntelRuntime:
    """Runtime helpers that prefer native PyTorch XPU when available.

    Notes:
    - This class does not require XPU to be present. It detects the best runtime and
      returns a sensible fallback path.
    - OpenVINO device selection is independent from PyTorch, but keeping a native
      torch.xpu runtime installed is still useful for future extensions and for
      projects that mix OpenVINO with torch-based tooling.
    """

    @staticmethod
    def preferred_torch_device() -> str:
        if torch is not None and hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def xpu_device_name() -> Optional[str]:
        if torch is None or not hasattr(torch, "xpu") or not torch.xpu.is_available():
            return None
        try:
            return str(torch.xpu.get_device_name(0))
        except Exception:
            return "Intel XPU"

    @classmethod
    def choose_openvino_device(cls, requested: str = "AUTO") -> str:
        requested = (requested or "AUTO").upper()
        if requested != "AUTO":
            return requested
        preferred = cls.preferred_torch_device()
        if preferred == "xpu":
            # OpenVINO typically exposes Intel graphics as GPU.
            return "GPU"
        if preferred == "cuda":
            # CUDA is irrelevant to OpenVINO, but AUTO still permits CPU fallback.
            return "AUTO"
        return "CPU"

    @classmethod
    def runtime_info(cls, requested_ov_device: str = "AUTO") -> RuntimeInfo:
        return RuntimeInfo(
            preferred_torch_device=cls.preferred_torch_device(),
            torch_version=getattr(torch, "__version__", None),
            xpu_available=bool(torch is not None and hasattr(torch, "xpu") and torch.xpu.is_available()),
            xpu_device_name=cls.xpu_device_name(),
            selected_openvino_device=cls.choose_openvino_device(requested_ov_device),
        )

    @staticmethod
    def install_hint() -> str:
        return (
            "Install native PyTorch with Intel XPU support, then install OpenVINO GenAI:\n"
            "  pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/xpu\n"
            "  pip install openvino-genai pillow\n"
            "If you prefer stable wheels, use the stable XPU index from the official PyTorch XPU docs."
        )


class OpenVINOImageGenerator:
    def __init__(self, config: ImageGenConfig):
        self.config = config
        self.runtime = IntelRuntime.runtime_info(config.device)
        self._pipeline = None

    @property
    def output_dir(self) -> Path:
        return Path(self.config.outdir)

    def validate(self) -> None:
        if openvino_genai is None:
            raise RuntimeError(
                f"openvino_genai is not available: {_OPENVINO_IMPORT_ERROR}\n{IntelRuntime.install_hint()}"
            )
        if not Path(self.config.model_dir).exists():
            raise FileNotFoundError(f"Model directory not found: {self.config.model_dir}")
        if self.config.width <= 0 or self.config.height <= 0:
            raise ValueError("width and height must be positive integers")
        if self.config.steps <= 0:
            raise ValueError("steps must be a positive integer")
        if self.config.images <= 0:
            raise ValueError("images must be a positive integer")

    def load(self) -> None:
        self.validate()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline = openvino_genai.Text2ImagePipeline(
            self.config.model_dir,
            self.runtime.selected_openvino_device,
        )

    def build_generate_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "width": self.config.width,
            "height": self.config.height,
            "num_inference_steps": self.config.steps,
            "num_images_per_prompt": self.config.images,
        }
        if self.config.negative_prompt.strip():
            kwargs["negative_prompt"] = self.config.negative_prompt
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed
        return kwargs

    def generate(self) -> list[Path]:
        if self._pipeline is None:
            self.load()
        assert self._pipeline is not None
        result = self._pipeline.generate(self.config.prompt, **self.build_generate_kwargs())
        saved: list[Path] = []
        for i, arr in enumerate(result.data):
            outpath = self.output_dir / f"{self.config.prefix}_{i:03d}.png"
            Image.fromarray(arr).save(outpath)
            saved.append(outpath)
        if self.config.save_metadata:
            self.write_metadata(saved)
        return saved

    def write_metadata(self, saved_files: list[Path]) -> Path:
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(self.config),
            "runtime": asdict(self.runtime),
            "saved_files": [str(p) for p in saved_files],
            "cwd": os.getcwd(),
        }
        outpath = self.output_dir / "metadata.json"
        outpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return outpath


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate storyboard or keyframe images with OpenVINO.")
    parser.add_argument("--model-dir", required=True, help="Path to an OpenVINO image model directory")
    parser.add_argument("--prompt", required=True, help="Positive prompt")
    parser.add_argument("--negative-prompt", default="", help="Negative prompt")
    parser.add_argument("--width", type=int, default=512, help="Output width")
    parser.add_argument("--height", type=int, default=512, help="Output height")
    parser.add_argument("--steps", type=int, default=20, help="Inference steps")
    parser.add_argument("--images", type=int, default=1, help="Images per prompt")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed")
    parser.add_argument("--device", default="AUTO", help="OpenVINO device: AUTO, CPU, GPU, or NPU")
    parser.add_argument("--outdir", default="./output", help="Output directory")
    parser.add_argument("--prefix", default="frame", help="Filename prefix")
    parser.add_argument("--print-runtime", action="store_true", help="Print detected torch/OpenVINO runtime information")
    return parser


def config_from_args(args: argparse.Namespace) -> ImageGenConfig:
    return ImageGenConfig(
        model_dir=args.model_dir,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        images=args.images,
        seed=args.seed,
        device=args.device,
        outdir=args.outdir,
        prefix=args.prefix,
    )


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    generator = OpenVINOImageGenerator(config)

    if args.print_runtime:
        print(json.dumps(asdict(generator.runtime), indent=2))

    saved = generator.generate()
    print(f"Saved {len(saved)} image(s) to {generator.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
