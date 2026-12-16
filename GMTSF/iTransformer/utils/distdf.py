import torch
import torch.nn as nn


class DistDFLoss(nn.Module):
    """MSE plus the joint-distribution alignment used by DistDF.

    The distribution term is the batched upper bound of the empirical
    Bures-Wasserstein distance used by the official DistDF implementation.
    The covariance trace product is evaluated through batch Gram matrices,
    which is algebraically equivalent but avoids materialising a T x T
    covariance matrix for every channel.
    """

    def __init__(
        self,
        alpha=0.1,
        var_weight=0.002,
        mean_weight=1.0,
        covariance_reg=0.005,
        joint_forecast=True,
        eps=1e-9,
    ):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('distdf_alpha must be in [0, 1]')
        if var_weight < 0.0 or mean_weight < 0.0:
            raise ValueError('DistDF mean and variance weights must be non-negative')
        if covariance_reg < 0.0 or eps <= 0.0:
            raise ValueError('DistDF covariance_reg must be non-negative and eps positive')

        self.alpha = float(alpha)
        self.var_weight = float(var_weight)
        self.mean_weight = float(mean_weight)
        self.covariance_reg = float(covariance_reg)
        self.joint_forecast = bool(joint_forecast)
        self.eps = float(eps)
        self.mse = nn.MSELoss()

    def distribution_loss(self, pred, target):
        if pred.ndim != 3 or target.ndim != 3:
            raise ValueError('DistDF expects [batch, time, channel] tensors')
        if pred.shape != target.shape:
            raise ValueError('DistDF prediction and target shapes must match')

        work_dtype = torch.float32 if pred.dtype in (torch.float16, torch.bfloat16) else pred.dtype
        xs = pred.to(work_dtype).permute(2, 0, 1)
        xt = target.to(work_dtype).permute(2, 0, 1)
        _, batch_size, time_steps = xs.shape

        mean_s = xs.mean(dim=1, keepdim=True)
        mean_t = xt.mean(dim=1, keepdim=True)
        centered_s = xs - mean_s
        centered_t = xt - mean_t

        trace_s_base = centered_s.square().sum(dim=(1, 2)) / batch_size
        trace_t_base = centered_t.square().sum(dim=(1, 2)) / batch_size
        trace_s = trace_s_base + self.covariance_reg * time_steps
        trace_t = trace_t_base + self.covariance_reg * time_steps

        cross_gram = torch.bmm(centered_s, centered_t.transpose(1, 2)) / batch_size
        trace_product = cross_gram.square().sum(dim=(1, 2))
        trace_product = trace_product + self.covariance_reg * (trace_s_base + trace_t_base)
        trace_product = trace_product + self.covariance_reg ** 2 * time_steps

        mean_distance = (mean_s - mean_t).square().sum(dim=(1, 2))
        covariance_distance = trace_s + trace_t - 2.0 * torch.sqrt(
            torch.clamp(trace_product, min=self.eps)
        )
        distance = torch.sqrt(
            torch.clamp(
                self.mean_weight * mean_distance + self.var_weight * covariance_distance,
                min=self.eps,
            )
        )
        return distance.mean()

    def forward(self, pred, target, history=None):
        mse_loss = self.mse(pred, target)
        dist_pred, dist_target = pred, target
        if self.joint_forecast:
            if history is None:
                raise ValueError('DistDF joint_forecast requires the input history')
            history = history[..., -pred.shape[-1]:].to(device=pred.device, dtype=pred.dtype)
            dist_pred = torch.cat((history, pred), dim=1)
            dist_target = torch.cat((history, target), dim=1)

        distribution_loss = self.distribution_loss(dist_pred, dist_target)
        return (1.0 - self.alpha) * mse_loss + self.alpha * distribution_loss
