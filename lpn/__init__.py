"""LPN-ARC: a Latent Program Network ("world model") for ARC-AGI-1 / ARC-AGI-2.

This is the scalable PyTorch implementation intended for GPU training.  A small,
dependency-free NumPy version of the same idea lives in ``numpy_lpn/`` and is
what the project's CPU demo runs.

Public modules:
    grids     grid <-> fixed-canvas tensor encoding and augmentation
    data      ARC task loading, batching, leave-one-out collation
    synth     procedural ARC-style task generator (for pre-training)
    model     the LPN (encoder -> latent program -> decoder)
    search    test-time latent-space search
    train     training entry point
    evaluate  ARC pass@2 evaluation
"""

__version__ = "0.1.0"
