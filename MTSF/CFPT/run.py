import argparse
from utils.coloss_config import add_coloss_patch_arguments, resolve_coloss_patch_arguments
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
from utils.tools import extract_time_feature_type
import random
import numpy as np


# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='TimeLinear')

    # basic config
    parser.add_argument('--seed', type=int, default=2021, help='random seed')
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--with_curve', type=int, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='TimeLinear',
                        help='model name, options: [TimeLinear]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multichannel predict multichannel, S:unichannel predict unichannel, MS:multichannel predict unichannel')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h1:hourly, h2:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=0, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # model define
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=256, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=3, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=0,
                        help='1: channel dependence 0: channel independence for FreTS model')
    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=2, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--dbloss_alpha', '--alpha_DBLoss', dest='dbloss_alpha', type=float, default=0.2,
                        help='EMA smoothing factor used by DBLoss')
    parser.add_argument('--dbloss_beta', '--beta_DBLoss', dest='dbloss_beta', type=float, default=0.5,
                        help='seasonal-loss weight used by DBLoss')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--rev', action='store_true', help='whether to apply RevIN')
    parser.add_argument('--individual', action='store_true', default=False, help='DLinear: a linear layer for each variate(channel) individually')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')
    
    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')


    parser.add_argument('--stem_ratio', type=int, default=6, help='stem ratio')
    parser.add_argument('--downsample_ratio', type=int, default=2, help='downsample_ratio')
    parser.add_argument('--ffn_ratio', type=int, default=2, help='ffn_ratio')
    parser.add_argument('--patch_size', type=int, default=16, help='the patch size')
    parser.add_argument('--patch_stride', type=int, default=8, help='the patch stride')

    parser.add_argument('--num_blocks', nargs='+',type=int, default=[1,1,1,1], help='num_blocks in each stage')
    parser.add_argument('--large_size', nargs='+',type=int, default=[31,29,27,13], help='big kernel size')
    parser.add_argument('--small_size', nargs='+',type=int, default=[5,5,5,5], help='small kernel size for structral reparam')
    parser.add_argument('--dims', nargs='+',type=int, default=[256,256,256,256], help='dmodels in each stage')
    parser.add_argument('--dw_dims', nargs='+',type=int, default=[256,256,256,256])

    parser.add_argument('--small_kernel_merged', type=bool, default=False, help='small_kernel has already merged or not')
    parser.add_argument('--call_structural_reparam', type=bool, default=False, help='structural_reparam after training')
    parser.add_argument('--use_multi_scale', type=bool, default=False, help='use_multi_scale fusion')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')


    parser.add_argument('--train_mode', type=int,default=0)
    parser.add_argument('--cut_freq', type=int,default=0)
    parser.add_argument('--base_T', type=int,default=24)
    parser.add_argument('--H_order', type=int,default=2)


    parser.add_argument('--dim', type=int, default=512, help='dimension of hidden state')
    parser.add_argument('--dff', type=int, default=2048, help='dimension of feed forward')
    parser.add_argument('--head_num', type=int, default=8, help='number of heads')
    parser.add_argument('--layer_num', type=int, default=2, help='number of layers')
    parser.add_argument('--glaff_dropout', type=float, default=0.1, help='dropout rate')
    parser.add_argument('--q', type=float, default=0.75, help='quantile')


    parser.add_argument('--rda', type=int, default=4)
    parser.add_argument('--rdb', type=int, default=1)
    parser.add_argument('--ksize', type=int, default=5)
    parser.add_argument('--beta', type=float, default=0.4)
    parser.add_argument('--time_feature_types', type=str, nargs='+',
                        default=['HourOfDay','DayOfWeek'], help='features for time feature embedding')
    
    
    parser.add_argument('--t_layers', type=int, default=1, help='number of time embedding layers')
    parser.add_argument('--period', type=int, default=24, help='period of time embedding')
    
    ################################### add #####################################
    parser.add_argument('--fredf_temporal_weight', type=float, default=0.5,
                        help='temporal MSE weight used by FreDF')
    parser.add_argument('--fredf_frequency_weight', type=float, default=0.5,
                        help='frequency-domain weight used by FreDF; both FreDF weights must sum to 1')
    parser.add_argument('--distdf_alpha', type=float, default=0.1, help='DistDF distribution-loss weight')
    parser.add_argument('--distdf_var_weight', type=float, default=0.002, help='DistDF covariance-distance weight')
    parser.add_argument('--distdf_mean_weight', type=float, default=1.0, help='DistDF mean-distance weight')
    parser.add_argument('--distdf_covariance_reg', type=float, default=0.005, help='DistDF covariance regularizer')
    parser.add_argument('--distdf_eps', type=float, default=1e-9, help='DistDF numerical epsilon')
    parser.add_argument('--distdf_joint_forecast', type=int, choices=[0, 1], default=1,
                        help='align the joint history-and-forecast distribution')
    parser.add_argument('--qdf_meta_lr', type=float, default=0.01, help='QDF meta learning rate')
    parser.add_argument('--qdf_inner_lr', type=float, default=None, help='QDF inner-loop learning rate')
    parser.add_argument('--qdf_meta_steps', type=int, default=300, help='QDF meta-training steps')
    parser.add_argument('--qdf_inner_steps', type=int, default=3, help='QDF inner-loop steps')
    parser.add_argument('--qdf_num_tasks', type=int, default=3, help='QDF meta-training tasks')
    parser.add_argument('--qdf_overlap_ratio', type=float, default=0.0, help='overlap between QDF tasks')
    parser.add_argument('--qdf_aux_batch_size', type=int, default=64, help='QDF support/query batch size')
    parser.add_argument('--qdf_reg_lambda', type=float, default=0.0, help='QDF off-diagonal regularizer')
    parser.add_argument('--qdf_max_norm', type=float, default=5.0, help='QDF inner-gradient clipping norm')
    parser.add_argument('--qdf_first_order', type=int, choices=[0, 1], default=1, help='use first-order QDF meta-gradients')
    parser.add_argument('--qdf_meta_type', choices=['all', 'diag', 'off_diag'], default='all')
    parser.add_argument('--qdf_base_loss', choices=['MSE', 'MAE'], default='MSE')
    parser.add_argument('--qdf_meta_optimizer', choices=['sgd', 'adam'], default='sgd')
    parser.add_argument('--ps_lambda', type=float, default=3.0, help='PS Loss weight added to MSE')
    parser.add_argument('--ps_patch_threshold', type=int, default=24, help='maximum adaptive PS patch length')
    parser.add_argument('--ps_eps', type=float, default=1e-5, help='PS Loss numerical epsilon')
    parser.add_argument('--tdalign_point_loss', choices=['mse', 'mae'], default='mse')
    parser.add_argument('--olma_weight', type=float, default=1.0, help='overall OLMA weight')
    parser.add_argument('--olma_channel_weight', type=float, default=0.34)
    parser.add_argument('--olma_temporal_weight', type=float, default=0.33)
    parser.add_argument('--olma_wavelet_weight', type=float, default=0.33)
    parser.add_argument('--olma_wavelet', choices=['haar', 'db2', 'sym2', 'db4', 'coif1', 'bior1.3'], default='haar')
    parser.add_argument('--kmbdf_alpha', type=float, default=0.1, help='KMB-DF auxiliary-loss weight')
    parser.add_argument('--kmbdf_kernel', choices=['exp', 'rbf'], default='exp')
    parser.add_argument('--kmbdf_gamma', type=float, default=1.0)
    parser.add_argument('--kmbdf_anchors', type=int, default=3)
    parser.add_argument('--kmbdf_margin', type=float, default=0.001)
    parser.add_argument('--kmbdf_normalized', type=int, choices=[0, 1], default=1)
    parser.add_argument('--kmbdf_eps', type=float, default=1e-8)
    parser.add_argument('--softdtw_gamma', type=float, default=1.0)
    parser.add_argument('--dtw_eps', type=float, default=1e-8)
    parser.add_argument('--dilate_alpha', type=float, default=0.5)
    parser.add_argument('--dilate_gamma', type=float, default=0.01)
    parser.add_argument('--add_loss', type=str, default='None', choices=['None', 'coloss'], help='Additional loss function')
    parser.add_argument('--num_pairs', type=str, default='max', help='num_pairs')
    add_coloss_patch_arguments(parser)
    parser.add_argument('--alpha_add_loss', type=float, default=1.0, help='alpha')
    parser.add_argument('--beta_add_loss', type=float, default=0.1, help='beta')
    
    ################################### add #####################################


    args = parser.parse_args()
    resolve_coloss_patch_arguments(args, parser)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.cut_freq == 0:
        args.cut_freq = int(args.seq_len // args.base_T + 1) * args.H_order + 10

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    else:
        raise NotImplementedError

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = 'long_term_forecast_{}_{}_{}_addloss{}_numpairs{}_{}_alpha{}_beta{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.add_loss,
                args.num_pairs,
                args.cv_patch_tag,
                args.alpha_add_loss,
                args.beta_add_loss
                )
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            total_params = sum(p.numel() for p in exp.model.parameters())
            print(f"Parameters: {total_params}")
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting, with_curve=args.with_curve)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = 'long_term_forecast_{}_{}_{}_addloss{}_numpairs{}_{}_alpha{}_beta{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.add_loss,
                args.num_pairs,
                args.cv_patch_tag,
                args.alpha_add_loss,
                args.beta_add_loss
                )

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1, with_curve=args.with_curve)
        torch.cuda.empty_cache()
