"""GPU implementation of the shape and temporal terms used by DILATE."""

import torch
from torch.autograd import Function


_DIAGONAL_CACHE = {}


def _diagonals(rows, cols, device):
    key = (device.type, device.index, rows, cols)
    diagonals = _DIAGONAL_CACHE.get(key)
    if diagonals is not None:
        return diagonals

    diagonals = []
    for pass_index in range(rows + cols - 1):
        row_start = max(0, pass_index - cols + 1)
        row_end = min(rows - 1, pass_index)
        row = torch.arange(row_start, row_end + 1, device=device)
        col = pass_index - row
        diagonals.append((row, col))
    _DIAGONAL_CACHE[key] = diagonals
    return diagonals


class _DilateTermsCuda(Function):
    @staticmethod
    def forward(ctx, distance, gamma):
        distance = distance.contiguous()
        batch, rows, cols = distance.shape
        diagonals = _diagonals(rows, cols, distance.device)

        accumulated = torch.full(
            (batch, rows + 2, cols + 2),
            float('inf'),
            device=distance.device,
            dtype=distance.dtype,
        )
        accumulated[:, 0, 0] = 0.0
        probabilities = torch.zeros(
            (batch, rows + 2, cols + 2, 3),
            device=distance.device,
            dtype=distance.dtype,
        )

        for row_index, col_index in diagonals:
            row = row_index + 1
            col = col_index + 1
            previous = torch.stack(
                (
                    accumulated[:, row, col - 1],
                    accumulated[:, row - 1, col - 1],
                    accumulated[:, row - 1, col],
                ),
                dim=-1,
            )
            scores = -previous / gamma
            probabilities[:, row, col, :] = torch.softmax(scores, dim=-1)
            accumulated[:, row, col] = (
                distance[:, row_index, col_index]
                - gamma * torch.logsumexp(scores, dim=-1)
            )

        shape_loss = accumulated[:, rows, cols].mean()
        alignment = torch.zeros(
            (batch, rows + 2, cols + 2),
            device=distance.device,
            dtype=distance.dtype,
        )
        alignment[:, rows + 1, cols + 1] = 1.0
        probabilities[:, rows + 1, cols + 1, :] = 1.0

        for row_index, col_index in reversed(diagonals):
            row = row_index + 1
            col = col_index + 1
            alignment[:, row, col] = (
                probabilities[:, row, col + 1, 0]
                * alignment[:, row, col + 1]
                + probabilities[:, row + 1, col + 1, 1]
                * alignment[:, row + 1, col + 1]
                + probabilities[:, row + 1, col, 2]
                * alignment[:, row + 1, col]
            )

        ctx.save_for_backward(probabilities, alignment)
        ctx.gamma = gamma
        ctx.rows = rows
        ctx.cols = cols
        path = alignment[:, 1:rows + 1, 1:cols + 1].mean(dim=0)
        return shape_loss, path

    @staticmethod
    def backward(ctx, grad_shape, grad_path):
        probabilities, alignment = ctx.saved_tensors
        batch = probabilities.size(0)
        rows = ctx.rows
        cols = ctx.cols
        diagonals = _diagonals(rows, cols, probabilities.device)

        gradient = torch.zeros(
            (batch, rows, cols),
            device=probabilities.device,
            dtype=probabilities.dtype,
        )
        if grad_shape is not None:
            gradient.add_(
                grad_shape
                * alignment[:, 1:rows + 1, 1:cols + 1]
                / batch
            )

        if grad_path is not None:
            value_dot = torch.zeros(
                (batch, rows + 1, cols + 1),
                device=probabilities.device,
                dtype=probabilities.dtype,
            )
            probability_dot = torch.zeros_like(probabilities)

            for row_index, col_index in diagonals:
                row = row_index + 1
                col = col_index + 1
                probability = probabilities[:, row, col, :]
                previous_dot = torch.stack(
                    (
                        value_dot[:, row, col - 1],
                        value_dot[:, row - 1, col - 1],
                        value_dot[:, row - 1, col],
                    ),
                    dim=-1,
                )
                weighted_dot = (probability * previous_dot).sum(dim=-1)
                value_dot[:, row, col] = (
                    grad_path[row_index, col_index] + weighted_dot
                )
                probability_dot[:, row, col, :] = -(
                    probability * previous_dot
                    - probability * weighted_dot.unsqueeze(-1)
                ) / ctx.gamma

            alignment_dot = torch.zeros_like(alignment)
            for row_index, col_index in reversed(diagonals):
                row = row_index + 1
                col = col_index + 1
                alignment_dot[:, row, col] = (
                    probability_dot[:, row, col + 1, 0]
                    * alignment[:, row, col + 1]
                    + probabilities[:, row, col + 1, 0]
                    * alignment_dot[:, row, col + 1]
                    + probability_dot[:, row + 1, col + 1, 1]
                    * alignment[:, row + 1, col + 1]
                    + probabilities[:, row + 1, col + 1, 1]
                    * alignment_dot[:, row + 1, col + 1]
                    + probability_dot[:, row + 1, col, 2]
                    * alignment[:, row + 1, col]
                    + probabilities[:, row + 1, col, 2]
                    * alignment_dot[:, row + 1, col]
                )
            gradient.add_(
                alignment_dot[:, 1:rows + 1, 1:cols + 1] / batch
            )

        return gradient, None


def is_available(distance):
    """Return whether the tensor can use the GPU DILATE implementation."""
    return (
        distance.is_cuda
        and distance.dim() == 3
        and max(distance.size(1), distance.size(2)) <= 2048
    )


def terms(distance, gamma):
    if not is_available(distance):
        raise RuntimeError('GPU DILATE is unavailable for this tensor.')
    return _DilateTermsCuda.apply(distance, gamma)
