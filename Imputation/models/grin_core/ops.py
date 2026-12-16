"""Equivalent device-safe reversal for the original GRIN core."""

def reverse_tensor(tensor=None, axis=-1):
    return tensor.flip((axis,)) if tensor is not None and tensor.ndim > 1 else tensor
