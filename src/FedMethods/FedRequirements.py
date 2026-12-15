"""Shared dependencies for the public FedAvg, FlexFair, and qV2 trainers."""

import csv
import datetime
import os
import sys
import time

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from itertools import cycle
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from FedBasicFunc.FedTestKVA_CVC import RunFedTestKVA_CVC


def bce_dice(pred, mask):
    """Return the BCE and soft-Dice losses used by the segmentation trainers."""
    ce_loss = F.binary_cross_entropy_with_logits(pred, mask)
    probability = torch.sigmoid(pred)
    intersection = (probability * mask).sum(dim=(1, 2))
    union = probability.sum(dim=(1, 2)) + mask.sum(dim=(1, 2))
    dice_loss = 1 - (2 * intersection / (union + 1)).mean()
    return ce_loss, dice_loss
