# Intel-First Local Storyboard and Scene Pipeline

A small, scriptable starter project for building a durable local workflow for:

1. generating keyframe images with OpenVINO,
2. batching those images from a JSON scene list,
3. turning numbered frames into simple preview video chunks with ffmpeg.

This project is designed for the workflow you described:

- keep everything local and versionable,
- script image generation and scene packet creation,
- hand-edit and stitch scene chunks later,
- avoid relying on hosted tools that may change or disappear.

The code is structured as reusable classes with CLI wrappers, so each stage can be tested on its own or composed into a larger pipeline.

## Project files

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── ov_image_gen.py
├── scene_packet_builder.py
└── frames_to_video.py
```

## What each file does

### `ov_image_gen.py`
Contains:

- `IntelRuntime`
- `RuntimeInfo`
- `ImageGenConfig`
- `OpenVINOImageGenerator`

Use it to generate one or more storyboard or keyframe images from a single prompt.

### `scene_packet_builder.py`
Contains:

- `SceneDefinition`
- `ScenePacketConfig`
- `ScenePacketBuilder`

Use it to build a whole set of scenes from a JSON file. Each scene gets its own folder with:

- generated image files,
- `prompt.txt`,
- `negative_prompt.txt`,
- `metadata.json`.

### `frames_to_video.py`
Contains:

- `PreviewVideoConfig`
- `FFmpegPreviewVideoBuilder`

Use it to turn numbered PNG frames into a quick MP4 preview with ffmpeg.

## Runtime approach

This project is **Intel-first**:

- it detects native PyTorch XPU when available,
- it prefers Intel-friendly runtime selection,
- it uses **OpenVINO** for image generation,
- it keeps device selection explicit and simple.

Important note:

- PyTorch XPU detection is used to help choose the best default runtime path.
- OpenVINO still uses its own device names such as `CPU`, `GPU`, `NPU`, or `AUTO`.
- In practice, this means torch/XPU is part of the environment strategy, while OpenVINO does the actual image inference here.

## Recommended environment

### 1. Create a virtual environment

#### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install dependencies from this repo

```bash
pip install -r requirements.txt
```

### 3. Install native PyTorch with Intel XPU support

Choose one of these.

#### Stable XPU wheels

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
```

#### Nightly XPU wheels

```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/xpu
```

Use stable first. Move to nightly only if you specifically need a newer Intel/XPU fix.

### 4. Install ffmpeg

`frames_to_video.py` requires ffmpeg to be installed and available on your system `PATH`.

Quick check:

```bash
ffmpeg -version
```

## OpenVINO model setup

You will need an **OpenVINO-compatible text-to-image model directory** for `ov_image_gen.py` and `scene_packet_builder.py`.

Examples of how you might organize this:

```text
models/
└── sd15-openvino/
```

Then point `--model-dir` to that directory.

## Suggested project layout

A simple repository layout:

```text
my-local-video-pipeline/
├── .venv/
├── models/
│   └── sd15-openvino/
├── output/
├── README.md
├── .gitignore
├── requirements.txt
├── ov_image_gen.py
├── scene_packet_builder.py
├── frames_to_video.py
└── scenes.json
```

## Quick start

### Step 1: test single-image generation

```bash
python ov_image_gen.py \
  --model-dir ./models/sd15-openvino \
  --prompt "Professional realistic video style. Full body view of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, standing with a skateboard on an empty suburban street, natural daylight, realistic proportions, clean background." \
  --negative-prompt "blurry, distorted hands, extra limbs, cropped body, duplicate skateboard, traffic, crowd, low quality" \
  --width 512 \
  --height 512 \
  --steps 20 \
  --images 1 \
  --device AUTO \
  --outdir ./output/test_single
```

### Step 2: write starter scenes

```bash
python scene_packet_builder.py \
  --model-dir ./models/sd15-openvino \
  --write-sample-scenes \
  --sample-scenes-path ./scenes.json
```

This writes a starter `scenes.json` based on your reworked skateboard example.

### Step 3: generate scene packets

```bash
python scene_packet_builder.py \
  --model-dir ./models/sd15-openvino \
  --scene-file ./scenes.json \
  --base-outdir ./output/project_out \
  --device AUTO
```

### Step 4: build a quick preview MP4

```bash
python frames_to_video.py \
  --input-pattern "./output/project_out/scene_001_character_anchor/keyframe_%03d.png" \
  --output-file "./output/project_out/scene_001_character_anchor/preview.mp4" \
  --fps 8 \
  --scene-metadata "./output/project_out/scene_001_character_anchor/metadata.json"
```

## Reworked prompt flow from the original Sora-style example

Original idea:

> thin teenage boy, yellow shirt, blue jeans, white shoes, skateboarding down an empty suburban street, complaining about homework

Better local pipeline split:

### Character anchor

```text
Professional realistic video style. Full body view of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, standing with a skateboard on an empty suburban street, natural daylight, realistic proportions, clean background.
```

### Motion setup

```text
Professional realistic video style. A thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, slowly rolling on a skateboard down an empty suburban street, side view, full body visible, natural daylight, realistic motion, quiet neighborhood.
```

### Expression close shot

```text
Professional realistic video style. Close shot of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, looking mildly frustrated while speaking casually on a quiet suburban street, natural daylight, realistic face, subtle expression.
```

### Dialogue kept separate

```text
"Oh, that homework assignment was so hard. Don't you think? Gosh, I don't know, maybe?"
```

That split is intentional:

- lock identity first,
- build motion second,
- handle expression separately,
- add voice or lip-sync later in a different stage.

## JSON scene format

`scene_packet_builder.py` expects a JSON list.

Example:

```json
[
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
  }
]
```

Supported scene fields include:

- `scene_id`
- `prompt`
- `negative_prompt`
- `width`
- `height`
- `steps`
- `images`
- `seed`
- `dialogue`
- `notes`
- `prefix`

## Using the classes directly in Python

### Single image generation

```python
from ov_image_gen import ImageGenConfig, OpenVINOImageGenerator

config = ImageGenConfig(
    model_dir="./models/sd15-openvino",
    prompt="Professional realistic video style. Full body view of a thin teenage boy with a large round face and brown hair, wearing a yellow t-shirt, blue jeans, and white tennis shoes, standing with a skateboard on an empty suburban street, natural daylight.",
    negative_prompt="blurry, extra limbs, cropped body",
    width=512,
    height=512,
    steps=20,
    images=1,
    device="AUTO",
    outdir="./output/python_test",
)

generator = OpenVINOImageGenerator(config)
paths = generator.generate()
print(paths)
```

### Scene packet generation

```python
from scene_packet_builder import ScenePacketBuilder, ScenePacketConfig

builder = ScenePacketBuilder(
    ScenePacketConfig(
        model_dir="./models/sd15-openvino",
        scene_file="./scenes.json",
        base_outdir="./output/project_out",
        device="AUTO",
    )
)

results = builder.build_all()
print(results)
```

### Preview video generation

```python
from frames_to_video import FFmpegPreviewVideoBuilder, PreviewVideoConfig

builder = FFmpegPreviewVideoBuilder(
    PreviewVideoConfig(
        input_pattern="./output/project_out/scene_001_character_anchor/keyframe_%03d.png",
        output_file="./output/project_out/scene_001_character_anchor/preview.mp4",
        fps=8,
        scene_metadata="./output/project_out/scene_001_character_anchor/metadata.json",
    )
)

output = builder.build()
print(output)
```

## VS Code and Codex workflow suggestion

A good development loop for your setup:

1. open the repository folder in VS Code,
2. create and activate the virtual environment,
3. install requirements and PyTorch XPU,
4. point `--model-dir` to your OpenVINO-exported image model,
5. test `ov_image_gen.py` first,
6. generate a starter `scenes.json`,
7. test `scene_packet_builder.py`,
8. test `frames_to_video.py`,
9. iterate on prompts and scene JSON in small chunks.

Because each module is class-based, you can:

- run them from the command line,
- import them into notebooks or test scripts,
- or wire them into a larger orchestrator later.

## Recommended next steps

Once this base is working, good follow-on improvements are:

- move shared runtime logic into a `runtime.py` helper,
- add unit tests,
- add a top-level orchestration script,
- add image-conditioned generation for character consistency,
- feed selected keyframes into ComfyUI or another local video backend,
- keep prompts, seeds, outputs, and workflow JSONs under version control where appropriate.

## Troubleshooting

### `openvino_genai` import error

Make sure you installed the requirements and that your environment is active.

```bash
pip install -r requirements.txt
```

### XPU not detected

Check your torch install:

```bash
python -c "import torch; print(torch.__version__); print(hasattr(torch, 'xpu')); print(torch.xpu.is_available() if hasattr(torch, 'xpu') else 'no xpu')"
```

If needed, reinstall with the PyTorch XPU index.

### ffmpeg not found

Install ffmpeg and confirm:

```bash
ffmpeg -version
```

### Output looks unstable

For this setup, the safest early workflow is still:

- generate character anchor images,
- generate scene-specific keyframes,
- keep clips short,
- hand-edit and stitch later.

## Git setup

To start a repository:

```bash
git init
git add README.md .gitignore requirements.txt ov_image_gen.py scene_packet_builder.py frames_to_video.py
git commit -m "Initial Intel-first local storyboard pipeline"
```

## License

Add your preferred license before publishing the repository.
