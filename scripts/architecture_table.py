"""Print a layer-level table for GhostNet / Ova-GhostNet.

Example
-------
python -m scripts.architecture_table --model ova_ghostnet --dataset ovarian5
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
import torch

from ovaghostnet.models.registry import build_model, count_parameters
from ovaghostnet.utils.config import CONFIG_ROOT, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ova_ghostnet", choices=["ghostnet", "ova_ghostnet"])
    parser.add_argument("--dataset", default="ovarian5", choices=["pcos", "ovarian5"])
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    defaults = load_yaml(CONFIG_ROOT / "defaults.yaml")
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{args.dataset}.yaml")
    model_config = dict(defaults["model"])
    model_config["name"] = args.model

    model = build_model(
        model_config, num_classes=int(dataset_cfg["num_classes"])
    ).eval()

    modules: list[tuple[str, torch.nn.Module]] = [("Stem", model.stem)]
    for index, stage in enumerate(model.stages, start=1):
        modules.append((f"Stage{index}", stage))
    if getattr(model, "cslf", None) is not None:
        modules.append(("CSLF", model.cslf))
    modules.extend(
        [("GlobalAvgPool", model.global_pool), ("Classifier", model.classifier)]
    )

    shapes: dict[str, tuple[int, ...]] = {}
    handles = []
    for name, module in modules:
        def hook(_module, _inputs, output, _name=name):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                shapes[_name] = tuple(tensor.shape[1:])

        handles.append(module.register_forward_hook(hook))

    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    for handle in handles:
        handle.remove()

    rows = []
    for name, module in modules:
        rows.append(
            {
                "Layer": name,
                "Type": module.__class__.__name__,
                "Output shape (C,H,W)": str(shapes.get(name, "-")),
                "Parameters": sum(parameter.numel() for parameter in module.parameters()),
            }
        )
    frame = pd.DataFrame(rows)
    total = count_parameters(model)
    print(
        f"\nModel: {args.model} | classes: {dataset_cfg['num_classes']} | "
        f"parameters: {total:,} ({total / 1e6:.3f} M)\n"
    )
    print(frame.to_markdown(index=False, intfmt=","))
    print(f"\nTotal parameters: {total:,}")
    if getattr(model, "cslf", None) is not None:
        print(f"CSLF dimension  : {model.cslf.dim}")
    if getattr(model, "used_ar_blocks", None):
        print(f"AR-Ghost blocks : {model.used_ar_blocks}")

    if args.output:
        output = resolve_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False, encoding="utf-8")
        print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
