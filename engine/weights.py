"""Strict v7 weight loading for evaluation and warm starts."""

import torch


def load_model_weights(net, weights, cfg):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    if ck.get("architecture") != net.architecture:
        raise ValueError(
            "Expected v7 weights. For the original 27 Full run import27.py once."
        )
    for key in ("model", "data"):
        if ck["config"][key] != cfg[key]:
            raise ValueError(f"Checkpoint/config mismatch: {key}")
    net.load_state_dict(ck["model"], strict=True)
    return ck
