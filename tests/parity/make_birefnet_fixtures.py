"""Write BiRefNet parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_birefnet_fixtures.py --images /path/to/TripoSG/assets/example_data --device cpu

Reference environment: torch, torchvision, transformers, timm, kornia, einops. The original model is
loaded with its own code from the Hub (``trust_remote_code``), at a pinned revision.

For each of 5 fixed images it stores the original's preprocessed pixels, the logits of the original
network on them, and the mask the original usage example produces at the image's own size.
"""

import argparse
import json
import os

import torch
from PIL import Image
from safetensors.torch import save_file

REPO, REVISION = "ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
IMAGES = ["hjswed.png", "iuvbww.png", "jkghed.png", "uegvsd.png", "yywdsd.png"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="folder with the TripoSG example images")
    parser.add_argument("--output", default=os.path.expanduser("~/.cache/sculptors/parity/birefnet"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import torchvision
    import transformers
    from torchvision import transforms

    model = transformers.AutoModelForImageSegmentation.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    model = model.to(args.device).eval()
    prepare = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                                  transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    os.makedirs(args.output, exist_ok=True)
    for i, name in enumerate(IMAGES):
        image = Image.open(os.path.join(args.images, name)).convert("RGB")
        image.save(os.path.join(args.output, f"input_{i}.png"))
        pixel_values = prepare(image)[None]
        with torch.no_grad():
            logits = model(pixel_values.to(args.device))[-1].float().cpu()
        transforms.ToPILImage()(logits.sigmoid()[0]).resize(image.size).save(os.path.join(args.output, f"mask_{i}.png"))
        save_file({"pixel_values": pixel_values.contiguous(), "logits": logits.contiguous()},
                  os.path.join(args.output, f"case_{i}.safetensors"))
        print(f"case {i} ({name}): {tuple(image.size)}, foreground {(logits > 0).float().mean().item():.4f}")
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"repo": REPO, "revision": REVISION, "device": args.device, "torch": torch.__version__,
                   "torchvision": torchvision.__version__, "transformers": transformers.__version__, "images": IMAGES}, f, indent=2)


if __name__ == "__main__":
    main()
