"""Memoize immutable patchified conditioning only; the target latent always belongs to the new clip."""
import hashlib
import torch

class StaticPatchifier:
    def __init__(self, original, tensors):
        self.original = original
        self.items = {id(tensor): (tensor, original.patchify(tensor)) for tensor in tensors}

    def patchify(self, tensor):
        original, cached = self.items[id(tensor)]
        assert tensor is original
        return cached

    def __getattr__(self, name):
        return getattr(self.original, name)

class CachedTools:
    def __init__(self, original, tensors):
        self.original = original
        self.patchifier = StaticPatchifier(original.patchifier, tensors)

    def hash(self, tensor):
        value=self.patchifier.patchify(tensor)
        return hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    def __getattr__(self, name):
        return getattr(self.original, name)
