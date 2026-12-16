import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from . import dilate_cuda

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised only in minimal environments
    def njit(*args, **kwargs):
        def decorator(function):
            return function
        return decorator


ADVANCED_LOSS_NAMES = {
    'psloss',
    'tdalign',
    'olma',
    'kmbdf',
    'softdtw',
    'dtw',
    'dilate',
}


def _match_history_channels(history, channels):
    if history is None:
        raise ValueError('This loss requires the input history tensor.')
    if history.size(-1) == channels:
        return history
    if history.size(-1) > channels:
        return history[..., -channels:]
    raise ValueError(
        'Input history has fewer channels than the forecast: '
        f'{history.size(-1)} < {channels}'
    )


class PatchStructuralLoss(nn.Module):
    """MSE plus the patch-wise correlation, variation, and mean criteria."""

    def __init__(self, weight=3.0, patch_threshold=24, eps=1e-5):
        super().__init__()
        self.weight = weight
        self.patch_threshold = patch_threshold
        self.eps = eps

    def _patch(self, tensor, patch_len, stride):
        # unfold produces [B, N, C, P] for an input shaped [B, T, C].
        return tensor.unfold(1, patch_len, stride)

    def _component_weights(self, pred, losses, corr_similarity, var_similarity):
        if not pred.requires_grad:
            return pred.new_ones(3)

        norms = []
        for component in losses:
            gradient = torch.autograd.grad(
                component,
                pred,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )[0]
            norm = pred.new_tensor(0.0) if gradient is None else gradient.norm()
            norms.append(norm.detach().clamp_min(self.eps))

        norms = torch.stack(norms)
        average = norms.mean()
        weights = average / norms
        weights[2] = weights[2] * (corr_similarity * var_similarity).mean().detach()
        return weights

    def forward(self, pred, target, history=None):
        del history
        pred = pred.float()
        target = target.float()
        length = target.size(1)
        if length < 2:
            return F.mse_loss(pred, target)

        amplitude = torch.fft.rfft(target, dim=1).abs().mean(dim=(0, 2))
        if amplitude.numel() > 1:
            amplitude = amplitude.clone()
            amplitude[0] = 0
            dominant = max(int(amplitude.argmax().item()), 1)
        else:
            dominant = 1
        period = max(length // dominant, 2)
        patch_len = max(2, min(period // 2, self.patch_threshold, length))
        stride = max(patch_len // 2, 1)

        true_patch = self._patch(target, patch_len, stride)
        pred_patch = self._patch(pred, patch_len, stride)
        true_mean = true_patch.mean(dim=-1, keepdim=True)
        pred_mean = pred_patch.mean(dim=-1, keepdim=True)
        true_var = true_patch.var(dim=-1, keepdim=True, unbiased=False)
        pred_var = pred_patch.var(dim=-1, keepdim=True, unbiased=False)
        true_std = (true_var.clamp_min(0) + self.eps).sqrt()
        pred_std = (pred_var.clamp_min(0) + self.eps).sqrt()
        covariance = ((true_patch - true_mean) * (pred_patch - pred_mean)).mean(
            dim=-1, keepdim=True
        )

        corr = (covariance + self.eps) / (true_std * pred_std + self.eps)
        corr_loss = (1.0 - corr).mean()
        var_loss = F.kl_div(
            F.log_softmax(pred_patch, dim=-1),
            F.softmax(true_patch, dim=-1),
            reduction='none',
        ).sum(dim=-1).mean()
        mean_loss = (true_mean - pred_mean).abs().mean()

        global_true_mean = target.mean(dim=1, keepdim=True)
        global_pred_mean = pred.mean(dim=1, keepdim=True)
        global_true_var = target.var(dim=1, keepdim=True, unbiased=False)
        global_pred_var = pred.var(dim=1, keepdim=True, unbiased=False)
        global_true_std = (global_true_var.clamp_min(0) + self.eps).sqrt()
        global_pred_std = (global_pred_var.clamp_min(0) + self.eps).sqrt()
        global_cov = (
            (target - global_true_mean) * (pred - global_pred_mean)
        ).mean(dim=1, keepdim=True)
        corr_similarity = 0.5 * (
            1.0
            + (global_cov + self.eps)
            / (global_true_std * global_pred_std + self.eps)
        )
        var_similarity = (
            2.0 * global_true_std * global_pred_std + self.eps
        ) / (global_true_var + global_pred_var + self.eps)

        components = (corr_loss, var_loss, mean_loss)
        weights = self._component_weights(
            pred, components, corr_similarity, var_similarity
        )
        structural = sum(weight * component for weight, component in zip(weights, components))
        return F.mse_loss(pred, target) + self.weight * structural


class TDAlignLoss(nn.Module):
    """Adaptive alignment of forecast values and adjacent-step changes."""

    def __init__(self, point_loss='mse'):
        super().__init__()
        point_loss = point_loss.lower()
        if point_loss not in {'mse', 'mae'}:
            raise ValueError("TDAlign point loss must be 'mse' or 'mae'.")
        self.point_loss = point_loss

    def forward(self, pred, target, history=None):
        history = _match_history_channels(history, pred.size(-1))
        last = history[:, -1:, :].to(device=pred.device, dtype=pred.dtype)
        pred_change = torch.diff(torch.cat([last, pred], dim=1), dim=1)
        true_change = torch.diff(torch.cat([last, target], dim=1), dim=1)

        if self.point_loss == 'mse':
            value_loss = (pred - target).square().mean(dim=1)
            change_loss = (pred_change - true_change).square().mean(dim=1)
        else:
            value_loss = (pred - target).abs().mean(dim=1)
            change_loss = (pred_change - true_change).abs().mean(dim=1)

        sign_error = (pred_change * true_change < 0).float().mean(dim=1)
        return (sign_error * value_loss + (1.0 - sign_error) * change_loss).mean()


def _wavelet_filters(name, device, dtype):
    coefficients = {
        'haar': [1 / math.sqrt(2), 1 / math.sqrt(2)],
        'db2': [-0.1294095226, 0.2241438680, 0.8365163037, 0.4829629131],
        'sym2': [-0.1294095226, 0.2241438680, 0.8365163037, 0.4829629131],
        'db4': [
            -0.0105974018, 0.0328830117, 0.0308413818, -0.1870348117,
            -0.0279837694, 0.6308807679, 0.7148465706, 0.2303778133,
        ],
        'coif1': [
            -0.0156557281, -0.0727326195, 0.3848648469,
            0.8525720202, 0.3378976625, -0.0727326195,
        ],
        'bior1.3': [
            -0.0883883476, 0.0883883476, 0.7071067812,
            0.7071067812, 0.0883883476, -0.0883883476,
        ],
    }
    if name not in coefficients:
        raise ValueError(f'Unsupported OLMA wavelet: {name}')
    low = torch.tensor(coefficients[name], device=device, dtype=dtype)
    signs = torch.where(
        torch.arange(low.numel(), device=device) % 2 == 0,
        low.new_tensor(1.0),
        low.new_tensor(-1.0),
    )
    high = low.flip(0) * signs
    return low, high


def _wavelet_transform(tensor, wavelet):
    if tensor.size(1) % 2:
        tensor = F.pad(tensor, (0, 0, 0, 1))
    channels = tensor.size(-1)
    values = tensor.transpose(1, 2)
    low, high = _wavelet_filters(wavelet, tensor.device, tensor.dtype)
    kernel_size = low.numel()
    if values.size(-1) < kernel_size:
        values = F.pad(values, (0, kernel_size - values.size(-1)))
    low = low.view(1, 1, -1).repeat(channels, 1, 1)
    high = high.view(1, 1, -1).repeat(channels, 1, 1)
    approximation = F.conv1d(values, low, stride=2, groups=channels)
    detail = F.conv1d(values, high, stride=2, groups=channels)
    return torch.cat([approximation, detail], dim=-1).transpose(1, 2)


class OLMALoss(nn.Module):
    """Frequency supervision across channels and time plus temporal DWT."""

    def __init__(
        self,
        weight=1.0,
        channel_weight=0.34,
        temporal_weight=0.33,
        wavelet_weight=0.33,
        wavelet='haar',
    ):
        super().__init__()
        total = channel_weight + temporal_weight + wavelet_weight
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError('OLMA component weights must sum to 1.')
        self.weight = weight
        self.channel_weight = channel_weight
        self.temporal_weight = temporal_weight
        self.wavelet_weight = wavelet_weight
        self.wavelet = wavelet

    def forward(self, pred, target, history=None):
        del history
        pred = pred.float()
        target = target.float()
        channel = (
            torch.fft.rfft(pred, dim=-1) - torch.fft.rfft(target, dim=-1)
        ).abs().mean()
        temporal = (
            torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)
        ).abs().mean()
        wavelet = (
            _wavelet_transform(pred, self.wavelet)
            - _wavelet_transform(target, self.wavelet)
        ).abs().mean()
        return self.weight * (
            self.channel_weight * channel
            + self.temporal_weight * temporal
            + self.wavelet_weight * wavelet
        )


class KMBDFLoss(nn.Module):
    """MSE with adaptive kernelized moment balancing and a soft margin."""

    def __init__(
        self,
        alpha=0.1,
        kernel='exp',
        gamma=1.0,
        anchors=3,
        margin=1e-3,
        normalized=True,
        eps=1e-8,
    ):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError('KMB-DF alpha must be in [0, 1].')
        if kernel not in {'exp', 'rbf'}:
            raise ValueError("KMB-DF kernel must be 'exp' or 'rbf'.")
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.anchors = anchors
        self.margin = margin
        self.normalized = normalized
        self.eps = eps

    def _kernel(self, left, right):
        dimension = left.size(1)
        distance_sq = (
            left.square().sum(dim=1, keepdim=True)
            + right.square().sum(dim=1).unsqueeze(0)
            - 2.0 * left @ right.transpose(0, 1)
        ).clamp_min(self.eps)
        if self.kernel == 'rbf':
            scale = self.gamma / dimension if self.normalized else self.gamma
            return torch.exp(-scale * distance_sq)
        scale = self.gamma / math.sqrt(dimension) if self.normalized else self.gamma
        return torch.exp(-scale * distance_sq.sqrt())

    def forward(self, pred, target, history=None):
        del history
        base = F.mse_loss(pred, target)
        batch = pred.size(0)
        if batch < 2 or self.alpha == 0:
            return base

        pred_flat = pred.reshape(batch, -1).float()
        target_flat = target.reshape(batch, -1).float()
        with torch.no_grad():
            target_kernel = self._kernel(target_flat, target_flat)
            cross_kernel = self._kernel(pred_flat.detach(), target_flat)
            discrepancy = cross_kernel.mean(dim=0) - target_kernel.mean(dim=0)
            count = min(max(int(self.anchors), 1), batch)
            indices = discrepancy.abs().topk(count).indices
            anchors = target_flat[indices]

        projected = self._kernel(pred_flat, anchors) - self._kernel(target_flat, anchors)
        imbalance = projected.mean(dim=0)
        auxiliary = (
            F.relu(imbalance - self.margin)
            + F.relu(-imbalance - self.margin)
        ).sum()
        return (1.0 - self.alpha) * base + self.alpha * auxiliary


def _pairwise_squared_distance(left, right):
    left = left.float()
    right = right.float()
    distance = (
        left.square().sum(dim=-1, keepdim=True)
        + right.square().sum(dim=-1).unsqueeze(1)
        - 2.0 * torch.bmm(left, right.transpose(1, 2))
    )
    return distance.clamp_min(0.0)


@njit(cache=True)
def _soft_dtw_forward_numpy(distance, gamma):
    rows, cols = distance.shape
    accumulated = np.full((rows + 2, cols + 2), 1e20, dtype=np.float64)
    accumulated[0, 0] = 0.0
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            values = np.array([
                -accumulated[row - 1, col - 1] / gamma,
                -accumulated[row - 1, col] / gamma,
                -accumulated[row, col - 1] / gamma,
            ])
            maximum = np.max(values)
            soft_min = -gamma * (
                np.log(np.exp(values - maximum).sum()) + maximum
            )
            accumulated[row, col] = distance[row - 1, col - 1] + soft_min
    return accumulated


@njit(cache=True)
def _soft_dtw_backward_numpy(distance, accumulated, gamma):
    rows, cols = distance.shape
    padded_distance = np.zeros((rows + 2, cols + 2), dtype=np.float64)
    padded_distance[1:rows + 1, 1:cols + 1] = distance
    alignment = np.zeros((rows + 2, cols + 2), dtype=np.float64)
    alignment[-1, -1] = 1.0
    accumulated[:, -1] = -1e20
    accumulated[-1, :] = -1e20
    accumulated[-1, -1] = accumulated[-2, -2]
    for row in range(rows, 0, -1):
        for col in range(cols, 0, -1):
            down = np.exp(
                (accumulated[row + 1, col] - accumulated[row, col]
                 - padded_distance[row + 1, col]) / gamma
            )
            right = np.exp(
                (accumulated[row, col + 1] - accumulated[row, col]
                 - padded_distance[row, col + 1]) / gamma
            )
            diagonal = np.exp(
                (accumulated[row + 1, col + 1] - accumulated[row, col]
                 - padded_distance[row + 1, col + 1]) / gamma
            )
            alignment[row, col] = (
                alignment[row + 1, col] * down
                + alignment[row, col + 1] * right
                + alignment[row + 1, col + 1] * diagonal
            )
    return alignment[1:rows + 1, 1:cols + 1]


class _SoftDTWBatch(Function):
    @staticmethod
    def forward(ctx, distance, gamma):
        distance_numpy = distance.detach().double().cpu().numpy()
        batch = distance_numpy.shape[0]
        accumulated_numpy = np.empty(
            (batch, distance_numpy.shape[1] + 2, distance_numpy.shape[2] + 2),
            dtype=np.float64,
        )
        values = np.empty(batch, dtype=np.float64)
        for index in range(batch):
            accumulated_numpy[index] = _soft_dtw_forward_numpy(
                distance_numpy[index], gamma
            )
            values[index] = accumulated_numpy[index, -2, -2]
        distance_cpu = distance.detach().double().cpu()
        accumulated = torch.from_numpy(accumulated_numpy)
        ctx.save_for_backward(distance_cpu, accumulated)
        ctx.device = distance.device
        ctx.dtype = distance.dtype
        ctx.gamma = gamma
        return distance.new_tensor(values.mean())

    @staticmethod
    def backward(ctx, grad_output):
        distance, accumulated = ctx.saved_tensors
        distance_numpy = distance.numpy()
        accumulated_numpy = accumulated.numpy()
        gradient = np.empty_like(distance_numpy)
        for index in range(distance_numpy.shape[0]):
            gradient[index] = _soft_dtw_backward_numpy(
                distance_numpy[index], accumulated_numpy[index].copy(), ctx.gamma
            )
        gradient = torch.from_numpy(gradient).to(
            device=ctx.device, dtype=ctx.dtype
        )
        return grad_output * gradient / distance.size(0), None


@njit(cache=True)
def _hard_dtw_numpy(distance, eps):
    batch, rows, cols = distance.shape
    values = np.empty(batch, dtype=np.float64)
    gradient = np.zeros((batch, rows, cols), dtype=np.float64)
    for index in range(batch):
        accumulated = np.full((rows + 1, cols + 1), np.inf, dtype=np.float64)
        predecessor = np.zeros((rows, cols), dtype=np.uint8)
        accumulated[0, 0] = 0.0
        for row in range(1, rows + 1):
            for col in range(1, cols + 1):
                diagonal = accumulated[row - 1, col - 1]
                up = accumulated[row - 1, col]
                left = accumulated[row, col - 1]
                choice = 0
                best = diagonal
                if up < best:
                    best = up
                    choice = 1
                if left < best:
                    best = left
                    choice = 2
                predecessor[row - 1, col - 1] = choice
                accumulated[row, col] = distance[index, row - 1, col - 1] + best

        score = math.sqrt(max(accumulated[rows, cols], eps))
        values[index] = score
        row = rows - 1
        col = cols - 1
        scale = 0.5 / score
        while row >= 0 and col >= 0:
            gradient[index, row, col] += scale
            choice = predecessor[row, col]
            if choice == 0:
                row -= 1
                col -= 1
            elif choice == 1:
                row -= 1
            else:
                col -= 1
    return values, gradient


class _HardDTWBatch(Function):
    @staticmethod
    def forward(ctx, distance, eps):
        values, gradient = _hard_dtw_numpy(
            distance.detach().double().cpu().numpy(), eps
        )
        gradient = torch.from_numpy(gradient).to(
            device=distance.device, dtype=distance.dtype
        )
        ctx.save_for_backward(gradient)
        return distance.new_tensor(values.mean())

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return grad_output * gradient / gradient.size(0), None


@njit(cache=True)
def _soft_path_numpy(distance, gamma):
    rows, cols = distance.shape
    value = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    value[:, 0] = 1e20
    value[0, :] = 1e20
    value[0, 0] = 0.0
    probabilities = np.zeros((rows + 2, cols + 2, 3), dtype=np.float64)

    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            previous = np.array([
                value[row, col - 1],
                value[row - 1, col - 1],
                value[row - 1, col],
            ])
            minimum = np.min(previous)
            exponent = np.exp(-(previous - minimum) / gamma)
            probabilities[row, col] = exponent / exponent.sum()
            soft_min = minimum - gamma * np.log(exponent.sum())
            value[row, col] = distance[row - 1, col - 1] + soft_min

    alignment_padded = np.zeros((rows + 2, cols + 2), dtype=np.float64)
    alignment_padded[rows + 1, cols + 1] = 1.0
    probabilities[rows + 1, cols + 1] = 1.0
    for row in range(rows, 0, -1):
        for col in range(cols, 0, -1):
            alignment_padded[row, col] = (
                probabilities[row, col + 1, 0] * alignment_padded[row, col + 1]
                + probabilities[row + 1, col + 1, 1]
                * alignment_padded[row + 1, col + 1]
                + probabilities[row + 1, col, 2] * alignment_padded[row + 1, col]
            )
    return (
        alignment_padded[1:rows + 1, 1:cols + 1],
        probabilities,
        alignment_padded,
    )


@njit(cache=True)
def _soft_path_hessian_product_numpy(distance, vector, probabilities, alignment, gamma):
    rows, cols = distance.shape
    value_dot = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    probability_dot = np.zeros((rows + 2, cols + 2, 3), dtype=np.float64)
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            value_dot[row, col] = (
                vector[row - 1, col - 1]
                + probabilities[row, col, 0] * value_dot[row, col - 1]
                + probabilities[row, col, 1] * value_dot[row - 1, col - 1]
                + probabilities[row, col, 2] * value_dot[row - 1, col]
            )
            previous_dot = np.array([
                value_dot[row, col - 1],
                value_dot[row - 1, col - 1],
                value_dot[row - 1, col],
            ])
            probability = probabilities[row, col]
            probability_dot[row, col] = -(
                probability * previous_dot
                - probability * np.sum(probability * previous_dot)
            ) / gamma

    alignment_dot = np.zeros((rows + 2, cols + 2), dtype=np.float64)
    for row in range(rows, 0, -1):
        for col in range(cols, 0, -1):
            alignment_dot[row, col] = (
                probability_dot[row, col + 1, 0] * alignment[row, col + 1]
                + probabilities[row, col + 1, 0] * alignment_dot[row, col + 1]
                + probability_dot[row + 1, col + 1, 1]
                * alignment[row + 1, col + 1]
                + probabilities[row + 1, col + 1, 1]
                * alignment_dot[row + 1, col + 1]
                + probability_dot[row + 1, col, 2] * alignment[row + 1, col]
                + probabilities[row + 1, col, 2] * alignment_dot[row + 1, col]
            )
    return alignment_dot[1:rows + 1, 1:cols + 1]


class _SoftPathBatch(Function):
    @staticmethod
    def forward(ctx, distance, gamma):
        distance_numpy = distance.detach().double().cpu().numpy()
        batch, rows, cols = distance_numpy.shape
        path = np.empty_like(distance_numpy)
        probabilities = np.empty((batch, rows + 2, cols + 2, 3), dtype=np.float64)
        alignment = np.empty((batch, rows + 2, cols + 2), dtype=np.float64)
        for index in range(batch):
            path[index], probabilities[index], alignment[index] = _soft_path_numpy(
                distance_numpy[index], gamma
            )
        distance_cpu = distance.detach().double().cpu()
        probability_tensor = torch.from_numpy(probabilities)
        alignment_tensor = torch.from_numpy(alignment)
        ctx.save_for_backward(distance_cpu, probability_tensor, alignment_tensor)
        ctx.device = distance.device
        ctx.dtype = distance.dtype
        ctx.gamma = gamma
        return torch.from_numpy(path.mean(axis=0)).to(
            device=distance.device, dtype=distance.dtype
        )

    @staticmethod
    def backward(ctx, grad_output):
        distance, probabilities, alignment = ctx.saved_tensors
        distance_numpy = distance.numpy()
        probability_numpy = probabilities.numpy()
        alignment_numpy = alignment.numpy()
        vector = grad_output.detach().double().cpu().numpy()
        hessian = np.empty_like(distance_numpy)
        for index in range(distance_numpy.shape[0]):
            hessian[index] = _soft_path_hessian_product_numpy(
                distance_numpy[index],
                vector,
                probability_numpy[index],
                alignment_numpy[index],
                ctx.gamma,
            )
        hessian = torch.from_numpy(hessian).to(
            device=ctx.device, dtype=ctx.dtype
        )
        return hessian / distance.size(0), None


class SoftDTWLoss(nn.Module):
    def __init__(self, gamma=1.0):
        super().__init__()
        if gamma <= 0:
            raise ValueError('Soft-DTW gamma must be positive.')
        self.gamma = gamma

    def forward(self, pred, target, history=None):
        del history
        distance = _pairwise_squared_distance(pred, target)
        return _SoftDTWBatch.apply(distance, self.gamma)


class DTWLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target, history=None):
        del history
        distance = _pairwise_squared_distance(pred, target)
        return _HardDTWBatch.apply(distance, self.eps)


class DILATELoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=0.01):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError('DILATE alpha must be in [0, 1].')
        if gamma <= 0:
            raise ValueError('DILATE gamma must be positive.')
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target, history=None):
        del history
        distance = _pairwise_squared_distance(pred, target)
        if dilate_cuda.is_available(distance):
            shape_loss, path = dilate_cuda.terms(distance, self.gamma)
        else:
            shape_loss = _SoftDTWBatch.apply(distance, self.gamma)
            path = _SoftPathBatch.apply(distance, self.gamma)
        length = pred.size(1)
        positions = torch.arange(length, device=pred.device, dtype=distance.dtype)
        temporal_penalty = (positions[:, None] - positions[None, :]).square()
        temporal_loss = (path * temporal_penalty).sum() / (length * length)
        return self.alpha * shape_loss + (1.0 - self.alpha) * temporal_loss


def build_advanced_loss(args):
    name = args.loss.lower()
    if name == 'psloss':
        return PatchStructuralLoss(
            weight=args.ps_lambda,
            patch_threshold=args.ps_patch_threshold,
            eps=args.ps_eps,
        )
    if name == 'tdalign':
        return TDAlignLoss(point_loss=args.tdalign_point_loss)
    if name == 'olma':
        return OLMALoss(
            weight=args.olma_weight,
            channel_weight=args.olma_channel_weight,
            temporal_weight=args.olma_temporal_weight,
            wavelet_weight=args.olma_wavelet_weight,
            wavelet=args.olma_wavelet,
        )
    if name == 'kmbdf':
        return KMBDFLoss(
            alpha=args.kmbdf_alpha,
            kernel=args.kmbdf_kernel,
            gamma=args.kmbdf_gamma,
            anchors=args.kmbdf_anchors,
            margin=args.kmbdf_margin,
            normalized=bool(args.kmbdf_normalized),
            eps=args.kmbdf_eps,
        )
    if name == 'softdtw':
        return SoftDTWLoss(gamma=args.softdtw_gamma)
    if name == 'dtw':
        return DTWLoss(eps=args.dtw_eps)
    if name == 'dilate':
        return DILATELoss(alpha=args.dilate_alpha, gamma=args.dilate_gamma)
    return None
