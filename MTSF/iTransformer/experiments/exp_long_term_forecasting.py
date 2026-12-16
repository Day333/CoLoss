from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric, save_forecast_metrics
from utils.dbloss import DBLoss
from utils.fredf import FreDFLoss
from utils.loss_fusion import cv_difference_loss
from utils.distdf import DistDFLoss
from utils.qdf import QDFLoss, fit_qdf_loss
from utils.advanced_losses import ADVANCED_LOSS_NAMES, build_advanced_loss
from torch.func import functional_call
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        loss_name = self.args.loss.lower()
        if loss_name in {'mse', 'fredf', 'distdf', 'qdf'} | ADVANCED_LOSS_NAMES:
            return nn.MSELoss()
        if loss_name == 'mae':
            return nn.L1Loss()
        if loss_name == 'dbloss':
            return DBLoss(self.args.dbloss_alpha, self.args.dbloss_beta)
        raise ValueError(f'Unsupported loss: {self.args.loss}')

    def _qdf_forward_with_params(self, params, batch):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
        dec_inp = torch.cat((batch_y[:, :self.args.label_len, :], dec_inp), dim=1)
        outputs = functional_call(
            self.model, params, (batch_x, batch_x_mark, dec_inp, batch_y_mark)
        )
        if self.args.output_attention:
            outputs = outputs[0]
        f_dim = -1 if self.args.features == 'MS' else 0
        return (
            outputs[:, -self.args.pred_len:, f_dim:],
            batch_y[:, -self.args.pred_len:, f_dim:],
        )

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        cv_fusion = (self.args.add_loss == 'coloss' and
                     self.args.loss.lower() in {'dbloss', 'fredf', 'psloss', 'tdalign'})
        validation_criterion = nn.MSELoss() if cv_fusion else criterion
        fredf_criterion = (
            FreDFLoss(
                self.args.fredf_temporal_weight,
                self.args.fredf_frequency_weight,
            )
            if self.args.loss.lower() == 'fredf'
            else None
        )
        distdf_criterion = (
            DistDFLoss(
                alpha=self.args.distdf_alpha,
                var_weight=self.args.distdf_var_weight,
                mean_weight=self.args.distdf_mean_weight,
                covariance_reg=self.args.distdf_covariance_reg,
                joint_forecast=bool(self.args.distdf_joint_forecast),
                eps=self.args.distdf_eps,
            ).to(self.device)
            if self.args.loss.lower() == 'distdf'
            else None
        )
        qdf_criterion = (
            QDFLoss(
                self.args.pred_len,
                base_loss=self.args.qdf_base_loss,
                meta_type=self.args.qdf_meta_type,
                reg_lambda=self.args.qdf_reg_lambda,
            ).to(self.device)
            if self.args.loss.lower() == 'qdf'
            else None
        )
        advanced_criterion = build_advanced_loss(self.args)
        if advanced_criterion is not None:
            advanced_criterion = advanced_criterion.to(self.device)
        if qdf_criterion is not None:
            print('>>>>>>>QDF meta-training phase')
            fit_qdf_loss(
                qdf_criterion,
                self.model,
                train_data,
                self._qdf_forward_with_params,
                meta_steps=self.args.qdf_meta_steps,
                inner_steps=self.args.qdf_inner_steps,
                num_tasks=self.args.qdf_num_tasks,
                overlap_ratio=self.args.qdf_overlap_ratio,
                batch_size=self.args.qdf_aux_batch_size,
                meta_lr=self.args.qdf_meta_lr,
                inner_lr=(self.args.learning_rate if self.args.qdf_inner_lr is None else self.args.qdf_inner_lr),
                max_norm=self.args.qdf_max_norm,
                first_order=bool(self.args.qdf_first_order),
                optimizer_name=self.args.qdf_meta_optimizer,
            )
            torch.save(qdf_criterion.state_dict(), os.path.join(path, 'qdf_loss.pth'))

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            ##################### ADD 1 #####################
            fwd_times = []
            bwd_times = []
            ##################### ADD 1 #####################
            
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                ##################### ADD 2 #####################
                if self.args.use_gpu:
                    torch.cuda.synchronize()
                t_fwd_start = time.time()
                ##################### ADD 2 #####################
                
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    # loss = criterion(outputs, batch_y)
                    
                ##################### add #####################
                loss_tmp = criterion(outputs, batch_y)
                B, T, D = outputs.shape
                loss_add = outputs.new_zeros(())
                device = outputs.device

                if not cv_fusion and self.args.add_loss == "coloss" and self.args.beta_add_loss != 0:
                    # patch loss diff

                    # patch_len = self.args.loss_patchlen
                    patch_len = self.args.pred_len // self.args.loss_patchlen
                    stride    = patch_len

                    if (T - patch_len) % stride != 0:
                        raise ValueError("(T - patch_len) % stride != 0")

                    out_p = outputs.unfold(1, patch_len, stride)   # [B, P, D, L]
                    y_p   = batch_y.unfold(1, patch_len, stride)

                    out_p = out_p.permute(0, 1, 3, 2).contiguous()  # [B, P, L, D]
                    y_p   = y_p.permute(0, 1, 3, 2).contiguous()

                    B, P, L, D = out_p.shape

                    out_nodes = out_p.permute(0,1,3,2).reshape(B, P*D, L)
                    y_nodes   = y_p.permute(0,1,3,2).reshape(B, P*D, L)

                    N = P * D

                    max_pairs = N * (N - 1) // 2
                    if self.args.num_pairs == "max":
                        num_pairs = max_pairs
                    elif self.args.num_pairs.isdigit():
                        num_pairs = min(int(self.args.num_pairs), max_pairs)
                    else:
                        raise ValueError("num_pair error")

                    idx_i = torch.randint(0, N, (num_pairs,), device=device)
                    idx_j = torch.randint(0, N, (num_pairs,), device=device)
                    
                    patch_i = idx_i // D
                    patch_j = idx_j // D

                    var_i = idx_i % D
                    var_j = idx_j % D

                    mask = ~((var_i == var_j) & (patch_i != patch_j))

                    mask = mask & (idx_i != idx_j)
                    mask = mask & (idx_i < idx_j)

                    idx_i = idx_i[mask]
                    idx_j = idx_j[mask]
                    
                    # Skip same-variable patch pairs.

                    # pred_diff = out_nodes[:, idx_i] - out_nodes[:, idx_j]   # [B, num_pairs, L]
                    # true_diff = y_nodes[:, idx_i]   - y_nodes[:, idx_j]

                    # loss_add = (pred_diff - true_diff).abs().mean()

                    # === Chunking ===
                    chunk_size = 1024
                    num_valid_pairs = len(idx_i)
                    loss_add = 0.0
                    
                    if num_valid_pairs > 0:
                        for start in range(0, num_valid_pairs, chunk_size):
                            end = min(start + chunk_size, num_valid_pairs)
                            
                            chunk_i = idx_i[start:end]
                            chunk_j = idx_j[start:end]
                            
                            pred_diff_chunk = out_nodes[:, chunk_i] - out_nodes[:, chunk_j]
                            true_diff_chunk = y_nodes[:, chunk_i]   - y_nodes[:, chunk_j]
                            
                            loss_add += (pred_diff_chunk - true_diff_chunk).abs().sum()
                            
                        loss_add = loss_add / (B * num_valid_pairs * L)
                    else:
                        loss_add = torch.tensor(0.0, device=out_nodes.device, requires_grad=True)

                if cv_fusion and self.args.beta_add_loss != 0:
                    loss_add = cv_difference_loss(
                        outputs, batch_y,
                        self.args.pred_len // self.args.loss_patchlen,
                        self.args.num_pairs,
                    )

                if fredf_criterion is not None:
                    loss = fredf_criterion(outputs, batch_y)
                elif distdf_criterion is not None:
                    loss = distdf_criterion(outputs, batch_y, batch_x)
                elif qdf_criterion is not None:
                    loss = qdf_criterion(outputs, batch_y)
                elif advanced_criterion is not None:
                    loss = advanced_criterion(outputs, batch_y, batch_x)
                else:
                    loss = loss_tmp

                if (self.args.add_loss == "coloss" and
                        self.args.loss.lower() in {'mse', 'mae', 'dbloss', 'fredf', 'psloss', 'tdalign'}):
                    loss = self.args.alpha_add_loss * loss + self.args.beta_add_loss * loss_add
                ##################### add #####################
                
                ##################### ADD 3 #####################
                if self.args.use_gpu:
                    torch.cuda.synchronize()
                fwd_times.append((time.time() - t_fwd_start) * 1000)
                
                t_bwd_start = time.time()
                ##################### ADD 3 #####################

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                ##################### ADD 4 #####################
                if self.args.use_gpu:
                    torch.cuda.synchronize()
                bwd_times.append((time.time() - t_bwd_start) * 1000)
                ##################### ADD 4 #####################
                
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            
            ##################### ADD 5 #####################
            print(f"Forward_Phase_Avg_ms: {np.mean(fwd_times):.4f}")
            print(f"Backward_Phase_Avg_ms: {np.mean(bwd_times):.4f}")
            ##################### ADD 5 #####################
            
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, validation_criterion)
            test_loss = self.vali(test_data, test_loader, validation_criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

            # get_cka(self.args, setting, self.model, train_loader, self.device, epoch)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        extra_metrics = save_forecast_metrics(
            os.path.join('./results', setting), preds, trues, mse, mae, setting=setting)
        smape, msmape = extra_metrics['smape'], extra_metrics['msmape']
        print('mse:{}, mae:{}, smape:{}, msmape:{}'.format(mse, mae, smape, msmape))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, smape:{}, msmape:{}'.format(mse, mae, smape, msmape))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        self.profile_model(test_loader)
        
        best_model_path = os.path.join('./checkpoints/' + setting, 'checkpoint.pth')
        if os.path.exists(best_model_path):
            os.remove(best_model_path)
            print(f"Deleted model checkpoint at: {best_model_path}")

        return
    
    def profile_model(self, test_loader):
        self.model.eval()
        with torch.no_grad():
            batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(test_loader))
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y_mark = batch_y_mark.float().to(self.device)

            dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start_time = time.time()

            _ = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            torch.cuda.synchronize()
            end_time = time.time()

            inference_time = end_time - start_time
            gpu_mem = torch.cuda.memory_allocated(self.device) / 1024 / 1024
            peak_mem = torch.cuda.max_memory_allocated(self.device) / 1024 / 1024
            total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

            print("=" * 80)
            print("Model Profiling Summary")
            print(f"{'Total Params':<25}: {total_params:,}")
            print(f"{'Inference Time (s)':<25}: {inference_time:.6f}")
            print(f"{'GPU Mem Footprint (MB)':<25}: {gpu_mem:.2f}")
            print(f"{'Peak Mem (MB)':<25}: {peak_mem:.2f}")
            print("=" * 80)



    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs = outputs.detach().cpu().numpy()
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                preds.append(outputs)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
