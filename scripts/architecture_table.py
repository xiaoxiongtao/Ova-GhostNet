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
from ovaghostnet.utils.config import CONFIG_ROOT, load_config, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ova_ghostnet", choices=["ghostnet", "ova_ghostnet"])
    parser.add_argument("--dataset", default=None, choices=["pcos", "ovarian5"])
    parser.add_argument("--config", default=None, help="Experiment YAML (overrides --model).")
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    defaults = load_yaml(CONFIG_ROOT / "defaults.yaml")
    dataset_name = args.dataset or "ovarian5"
    dataset_cfg = load_yaml(CONFIG_ROOT / "datasets" / f"{dataset_name}.yaml")
    if args.config:
        config = load_config(args.config, dataset=args.dataset, overrides=args.set)
        model_config = dict(config["model"])
        num_classes = len(config["data"]["class_names"])
        input_size = int(args.input_size or config["data"].get("input_size", 224))
    else:
        model_config = dict(defaults["model"])
        model_config["name"] = args.model
        num_classes = int(dataset_cfg["num_classes"])
        input_size = int(args.input_size or dataset_cfg.get("input_size", 224))

    model = build_model(model_config, num_classes=num_classes).eval()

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
        model(torch.randn(1, 3, input_size, input_size))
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
        f"\nModel: {model_config.get('name')} | classes: {num_classes} | "
        f"input: {input_size} | parameters: {total:,} ({total / 1e6:.3f} M)\n"
    )
    print(frame.to_markdown(index=False, intfmt=","))
    print(f"\nTotal parameters : {total:,}")
    print(f"Width multiplier : {getattr(model, 'width_mult', 1.0)}")
    if getattr(model, "cslf", None) is not None:
        print(f"CSLF dimension   : {model.cslf.dim}")
        print(f"CSLF weighting   : {model.cslf.weighting}")
        print(f"CSLF align       : {model.cslf.align}")
    if getattr(model, "used_ar_blocks", None):
        print(f"AR-Ghost blocks  : {model.used_ar_blocks}")

    if args.output:
        output = resolve_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False, encoding="utf-8")
        print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
