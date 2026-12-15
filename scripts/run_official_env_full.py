#!/usr/bin/env python3
"""Run the isolated official-environment experiment under PyTorch 2.1.x."""

import runpy
import sys

import torch


SOURCE_DIR = "/home/zmh/FlexFair-reproduction/official_env_full/src"
sys.path.insert(0, SOURCE_DIR)


if not hasattr(torch.amp, "GradScaler"):
    def grad_scaler(device_type="cuda", enabled=True):
        return torch.cuda.amp.GradScaler(enabled=enabled)

    torch.amp.GradScaler = grad_scaler


runpy.run_path(f"{SOURCE_DIR}/FedPublicTrain.py", run_name="__main__")
