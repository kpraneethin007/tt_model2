# Source and notices

Official [BlurBall](https://github.com/cogsys-tuebingen/blurball/tree/2f0f5496f7ba4b5b1a36790749935121b2ce972d) commit `2f0f5496f7ba4b5b1a36790749935121b2ce972d`. These files were retrieved individually. No dataset, pretrained weight, trainer or download utility was retrieved.

| File | Verified upstream Git blob | Treatment |
| --- | --- | --- |
| LICENSE.md | ae2f6a170e59dc3c3ed53fa6cb35ad0b73e86c79 | MIT notice retained |
| src/models/blurball.py | 1eebca377ddacac8d434d7936a30844b6bcd3392 | Verbatim, including Microsoft HRNet attribution |
| src/configs/model/blurball.yaml | 6d9bf3cc34ee5019d0be872818f12736744c937b | Converted to JSON without changing values |
| requirements.txt | 8379f7509be119d5863400173de2a0aefc11ea37 | Inspected only |

The isolated architecture imports torch and the Python standard library. No upstream runner or dependency bundle is installed. The original initializer has an optional pretrained-file branch. The adapter always supplies the empty string, clears the layer list and initializes all convolutions locally. An offline test forbids any torch.load during construction. Resume restores a locally produced model and optimizer with weights_only enabled. Use trusted files only.

## Dependency scope

The CPU experiment used Python 3.12, torch 2.16.0+cpu, NumPy 2.3.5, OpenCV 5.1.0 and ffprobe. PyYAML 6.0.3 (MIT) was used once to convert the configuration. Installed torch metadata declares Apache-2.0, Apache-2.0 with LLVM exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT and Zlib components. NumPy includes BSD licensing and bundled library notices. OpenCV is Apache-2.0, and the wheel lists bundled FFmpeg under LGPL 2.1. Preserve all applicable attribution, license and binary redistribution notices. The system FFmpeg used separately for private playback conversions may have different build options. No third-party binaries are included in this commit.

This review covers the selected source and installed dependency metadata. It does not clear container redistribution, all transitive binary licenses, codecs, patents, event footage, likenesses or commercial rights. Review the exact shipping image and rights records before release.
