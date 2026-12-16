from itertools import cycle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


class QDFLoss(nn.Module):
    """Learned quadratic forecasting loss from the official QDF code."""

    def __init__(self, pred_len, base_loss='MSE', meta_type='all', reg_lambda=0.0, eps=1e-6):
        super().__init__()
        if pred_len <= 0:
            raise ValueError('pred_len must be positive')
        if meta_type not in {'all', 'diag', 'off_diag'}:
            raise ValueError("qdf_meta_type must be one of: all, diag, off_diag")
        if base_loss.upper() not in {'MSE', 'MAE'}:
            raise ValueError("qdf_base_loss must be MSE or MAE")
        if reg_lambda < 0.0:
            raise ValueError('qdf_reg_lambda must be non-negative')

        self.pred_len = int(pred_len)
        self.base_loss = base_loss.upper()
        self.meta_type = meta_type
        self.reg_lambda = float(reg_lambda)
        self.eps = float(eps)

        if meta_type == 'diag':
            self.diag_param = nn.Parameter(torch.ones(self.pred_len))
        elif meta_type == 'off_diag':
            self.L_param = nn.Parameter(torch.zeros(self.pred_len, self.pred_len))
        else:
            self.L_param = nn.Parameter(torch.eye(self.pred_len))

    def cholesky_factor(self, params=None):
        params = {} if params is None else params
        if self.meta_type == 'diag':
            diag_param = params.get('diag_param', self.diag_param)
            return torch.diag(torch.sqrt(torch.abs(diag_param) + self.eps))

        L_param = params.get('L_param', self.L_param)
        if self.meta_type == 'off_diag':
            factor = torch.tril(L_param, diagonal=-1)
            factor = factor + torch.eye(self.pred_len, device=factor.device, dtype=factor.dtype)
            return factor / torch.clamp(torch.norm(factor, dim=1, keepdim=True), min=self.eps)

        factor = torch.tril(L_param)
        diagonal = torch.diagonal(factor, dim1=-2, dim2=-1) + self.eps
        return factor - torch.diag_embed(torch.diagonal(factor)) + torch.diag_embed(diagonal)

    def covariance(self, params=None):
        factor = self.cholesky_factor(params)
        return factor @ factor.transpose(-1, -2)

    def forward(self, pred, target, params=None):
        if pred.shape != target.shape or pred.ndim != 3:
            raise ValueError('QDF expects matching [batch, prediction_length, channel] tensors')
        if pred.shape[1] != self.pred_len:
            raise ValueError(f'QDF expected prediction length {self.pred_len}, got {pred.shape[1]}')

        factor = self.cholesky_factor(params)
        work_dtype = factor.dtype
        errors = (pred - target).to(work_dtype).permute(0, 2, 1).reshape(-1, self.pred_len)
        if self.meta_type == 'diag':
            transformed = errors / torch.diag(factor).unsqueeze(0)
        else:
            transformed = torch.linalg.solve_triangular(
                factor, errors.transpose(0, 1), upper=False
            ).transpose(0, 1)

        loss = transformed.square().mean() if self.base_loss == 'MSE' else transformed.abs().mean()
        if self.reg_lambda > 0.0 and self.meta_type in {'all', 'off_diag'}:
            covariance = self.covariance(params)
            off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
            loss = loss + self.reg_lambda * torch.norm(off_diagonal, p='fro').square()
        return loss


def _split_tasks(dataset, num_tasks, overlap_ratio, batch_size):
    length = len(dataset)
    if length < 2:
        raise ValueError('QDF meta-training requires at least two training samples')
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError('qdf_overlap_ratio must be in [0, 1)')

    num_tasks = max(1, min(int(num_tasks), length // 2))
    part_len = max(2, int((length + (num_tasks - 1) * overlap_ratio) / num_tasks))
    overlap_len = int(part_len * overlap_ratio)
    stride = max(1, part_len - overlap_len)
    task_loaders = []
    for task_id in range(num_tasks):
        start = task_id * stride
        end = min(start + part_len, length)
        if end - start < 2:
            start, end = max(0, length - part_len), length
        split = start + max(1, int((end - start) * 0.7))
        split = min(split, end - 1)
        support = Subset(dataset, list(range(start, split)))
        query = Subset(dataset, list(range(split, end)))
        support_loader = DataLoader(support, batch_size=batch_size, shuffle=True, num_workers=0)
        query_loader = DataLoader(query, batch_size=batch_size, shuffle=True, num_workers=0)
        task_loaders.append((cycle(support_loader), cycle(query_loader)))
    return task_loaders


def _clip_grads(grads, max_norm):
    valid = [grad for grad in grads if grad is not None]
    if not valid or max_norm <= 0.0:
        return grads
    total_norm = torch.norm(torch.stack([grad.norm() for grad in valid]))
    if total_norm <= max_norm:
        return grads
    scale = max_norm / (total_norm + 1e-6)
    return tuple(grad * scale if grad is not None else None for grad in grads)


def fit_qdf_loss(
    loss_module,
    model,
    dataset,
    forward_with_params,
    meta_steps=300,
    inner_steps=3,
    num_tasks=3,
    overlap_ratio=0.0,
    batch_size=64,
    meta_lr=0.01,
    inner_lr=0.001,
    max_norm=5.0,
    first_order=True,
    optimizer_name='sgd',
):
    """Run QDF's ML3 meta-training stage and freeze the learned loss."""
    if meta_steps < 0 or inner_steps <= 0:
        raise ValueError('QDF meta_steps must be non-negative and inner_steps positive')
    if batch_size <= 0 or num_tasks <= 0:
        raise ValueError('QDF batch_size and num_tasks must be positive')

    task_loaders = _split_tasks(dataset, num_tasks, overlap_ratio, batch_size)
    if optimizer_name.lower() == 'sgd':
        optimizer = torch.optim.SGD(loss_module.parameters(), lr=meta_lr)
    elif optimizer_name.lower() == 'adam':
        optimizer = torch.optim.Adam(loss_module.parameters(), lr=meta_lr)
    else:
        raise ValueError('qdf_meta_optimizer must be sgd or adam')

    was_training = model.training
    model.train()
    loss_module.train()
    for step in range(meta_steps):
        meta_losses = []
        for support_loader, query_loader in task_loaders:
            fast_params = {
                name: parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
            for _ in range(inner_steps):
                support_pred, support_target = forward_with_params(fast_params, next(support_loader))
                support_loss = loss_module(support_pred, support_target)
                grads = torch.autograd.grad(
                    support_loss,
                    tuple(fast_params.values()),
                    create_graph=not bool(first_order),
                    allow_unused=True,
                )
                grads = _clip_grads(grads, max_norm)
                fast_params = {
                    name: value if grad is None else value - inner_lr * grad
                    for (name, value), grad in zip(fast_params.items(), grads)
                }

            query_pred, query_target = forward_with_params(fast_params, next(query_loader))
            meta_losses.append(loss_module(query_pred, query_target))

        optimizer.zero_grad()
        model.zero_grad(set_to_none=True)
        meta_loss = torch.stack(meta_losses).mean()
        meta_loss.backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0 or step == 0 or step + 1 == meta_steps:
            print(f'QDF meta step {step + 1}/{meta_steps} | loss: {meta_loss.item():.7f}')

    loss_module.eval()
    for parameter in loss_module.parameters():
        parameter.requires_grad_(False)
    model.train(was_training)
    return loss_module
