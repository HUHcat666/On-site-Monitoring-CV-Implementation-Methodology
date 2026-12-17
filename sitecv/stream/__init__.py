"""Multi-camera plumbing: grabber threads, a capacity-1 slot, one inference loop."""
from .grabber import Grabber
from .scheduler import Camera, InferenceLoop, Module, admit, estimate_load
from .slot import Item, LatestFrameSlot

__all__ = ["Grabber", "Camera", "InferenceLoop", "Module", "admit", "estimate_load", "Item", "LatestFrameSlot"]
