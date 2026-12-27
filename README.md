# FRESCO: observation-Guided Feature Decoupling, Alignment and Relaxation for Unregistered Change Detection

Reference implementation of the model and the physics-oriented evaluation metrics.

## Overview

FRESCO detects changes between two co-registered-agnostic acquisitions (RGB + thermal
infrared, 4 channels each) with three coupled modules:

| Module | Role |
| --- | --- |
| **FDM** (Feature Decoupling Module) | Splits backbone features into a geometric subspace (GCS) and a radiometric subspace (RCS) and imposes a radiometric consistency constraint on the geometric representation. |
| **DAM** (Deformable Alignment Module) | Estimates cross-window correspondences with a multi-head cross-window attention (MHCA/CMAP) and re-organizes the geometric feature of the second acquisition into the first acquisition's coordinate frame. |
| **PMR** (Probability-Modulated Relaxation) | Decodes the aligned geometric discrepancy into change logits and applies a probability-weighted relaxation term so that genuinely changed regions are not over-registered. |

The detection head decodes the paired geometric representation together with the multi-scale
encoder features into full-resolution change logits; the relaxation term acts on the
training loss only and is not part of the inference path.

## Contents

```
release/
|-- README.md
`-- models/
    |-- __init__.py
    |-- networks.py      # encoder, FDM, DAM, PMR and the change-detection head
    |-- losses.py        # detection + physics-oriented auxiliary losses
    `-- phy_metrics.py   # ACE / RCQ / RRE / GCQ / PMA diagnostics
```

## Quick use

```python
import torch
from models.networks import FRESCO

model = FRESCO(input_nc=4, embed_dim=200).eval()
a = torch.randn(1, 4, 256, 256)
b = torch.randn(1, 4, 256, 256)

logits, aux = model(a, b, return_aux=True)
prob = torch.softmax(logits, dim=1)[:, 1]      # change probability
```

Training losses:

```python
from models.losses import detection_loss, feature_consistency_loss, \
                          correspondence_smoothness_loss, relaxation_loss
```

## Diagnostics

`models/phy_metrics.py` implements the five physics-oriented diagnostics reported in the
paper:

- **ACE** - alignment correspondence error between the aligned feature and its reference.
- **RCQ** - radiometric consistency of the decoupled representation on unchanged regions.
- **RRE** - relaxation residual error of the probability-weighted radiometric residual.
- **GCQ** - geometric consistency of the aligned geometric representation.
- **PMA** - preliminary mask accuracy.

All diagnostics operate on tensors already produced by the model
(`aligned_geo`, `rad_a`, `rad_b`, `geo_a`, `prob`).

## License

Released for academic and research use.
