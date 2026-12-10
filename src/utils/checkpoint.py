import logging
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from torch import Tensor

from src.utils.logger import is_rank_0

logger = logging.getLogger(__name__)


def model_ensembling(checkpoint_paths: list[Path], device: str = "cpu") -> dict[str, Tensor]:
    """Average the state dicts of multiple checkpoints."""
    avg = None
    for ckpt in checkpoint_paths:
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint path {ckpt} does not exist.")
        sd = load_safetensors(ckpt / "model.safetensors", device=device)
        if avg is None:
            avg = {k: v.clone().to(torch.float64) for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].to(torch.float64)
        del sd
        torch.cuda.empty_cache()
    n = len(checkpoint_paths)
    return {k: v / n for k, v in avg.items()}


def initialize_model(
    model: torch.nn.Module,
    tokenizer_ckpt_map: dict[str, str] | None,
    checkpoint_path: Path,
    session_id: str,
    data_streams: list[str],
) -> torch.nn.Module:
    """Optionally load pretrained per-modality encoder weights into ``model``."""
    if not tokenizer_ckpt_map:
        return model
    for mod, ckpt_name in tokenizer_ckpt_map.items():
        if mod not in data_streams:
            if is_rank_0():
                logger.info(f"Skipping {mod} tokenizer ckpt (not in data_streams)")
            continue
        ckpt = checkpoint_path / f"{session_id[:5]}_{ckpt_name}/best_{mod}"
        if not ckpt.exists():
            raise FileNotFoundError(f"Tokenizer checkpoint missing: {ckpt}")
        if is_rank_0():
            logger.info(f"Loading encoder_embeddings.{mod} from {ckpt}")
        sd = load_safetensors(str(ckpt / "model.safetensors"))
        prefix = f"encoder_embeddings.{mod}."
        model.load_state_dict({k: v for k, v in sd.items() if k.startswith(prefix)}, strict=False)
    return model
