"""Offline construction of the official three-frame HRNet. No external weights."""
import json
from pathlib import Path
from vendor.blurball.blurball import BlurBall

REVISION = '2f0f5496f7ba4b5b1a36790749935121b2ce972d'


class Config(dict):
    __getattr__ = dict.__getitem__


def build():
    path = Path(__file__).resolve().parents[1]/'vendor/blurball/config.json'
    cfg = json.loads(path.read_text(), object_hook=Config)
    cfg.MODEL.EXTRA.PRETRAINED_LAYERS = []
    model = BlurBall(cfg)
    model.init_weights(pretrained='')
    return model
