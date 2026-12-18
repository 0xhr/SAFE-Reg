"""Load only the modules owned by each SAFE-Reg stage."""

from pathlib import Path

import torch


def load_stage(model, root, stage, *, routing=True):
    path = Path(root) / stage / "best.pth"
    if not path.is_file():
        hint = (
            " Use --scale_reliability_disabled for a deliberate ablation."
            if stage == "FASC"
            else ""
        )
        raise FileNotFoundError(f"Missing {stage} checkpoint: {path}.{hint}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    modules = [stage]
    if stage == "Desc" and routing:
        modules.extend(["oracle_gate", "desc_adapter"])
    for name in modules:
        prefix = name + "."
        weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        try:
            getattr(model, name).load_state_dict(weights, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(f"Incompatible {name} weights in {path}: {exc}") from exc
    return path
