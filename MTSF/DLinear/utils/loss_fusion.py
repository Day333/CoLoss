"""CoLoss relation term for forecast-loss fusion; bounded random-pair memory."""
import torch


def cv_difference_loss(pred, target, patch_len, num_pairs="4096", chunk_size=64):
    if pred.ndim != 3 or pred.shape != target.shape:
        raise ValueError("CoLoss requires matching [batch, time, channel] tensors")
    if patch_len <= 0 or patch_len > pred.size(1) or pred.size(1) % patch_len:
        raise ValueError("CoLoss patch length must divide the prediction length")
    if chunk_size <= 0:
        raise ValueError("CoLoss chunk size must be positive")
    pairs = str(num_pairs)
    if pairs != "max" and not pairs.isdigit():
        raise ValueError("CoLoss num_pairs must be max or a nonnegative integer")
    batch, length, channels = pred.shape
    patches = length // patch_len
    nodes = patches * channels
    zero = (pred - target).sum() * 0
    if channels < 2 or pairs == "0":
        return zero
    pred_nodes = pred.reshape(batch, patches, patch_len, channels).permute(0, 1, 3, 2).reshape(batch, nodes, patch_len)
    true_nodes = target.reshape(batch, patches, patch_len, channels).permute(0, 1, 3, 2).reshape(batch, nodes, patch_len)
    total = zero
    count = 0

    def accumulate(left, right):
        error = ((pred_nodes[:, left] - pred_nodes[:, right])
                 - (true_nodes[:, left] - true_nodes[:, right]))
        return error.float().abs().sum()

    if pairs == "max":
        # Enumerate lazily: never allocate all O(nodes**2) edges.
        for left_node in range(nodes - 1):
            right = torch.arange(left_node + 1, nodes, device=pred.device)
            right = right[right % channels != left_node % channels]
            for start in range(0, right.numel(), chunk_size):
                selected = right[start:start + chunk_size]
                left = torch.full_like(selected, left_node)
                total = total + accumulate(left, selected)
                count += selected.numel()
    else:
        maximum = patches * patches * channels * (channels - 1) // 2
        remaining = min(int(pairs), maximum)
        left_parts, right_parts = [], []
        while remaining:
            draws = max(remaining * 3, 256)
            left = torch.randint(nodes, (draws,), device=pred.device)
            right = torch.randint(nodes, (draws,), device=pred.device)
            valid = (left < right) & (left % channels != right % channels)
            left, right = left[valid], right[valid]
            take = min(remaining, left.numel())
            if take:
                left_parts.append(left[:take])
                right_parts.append(right[:take])
                remaining -= take
        if left_parts:
            left, right = torch.cat(left_parts), torch.cat(right_parts)
            count = left.numel()
            for start in range(0, count, chunk_size):
                total = total + accumulate(left[start:start + chunk_size], right[start:start + chunk_size])
    return total / (batch * count * patch_len) if count else zero
