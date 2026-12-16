import argparse
from utils.coloss_config import add_coloss_patch_arguments, resolve_coloss_patch_arguments
from utils.graph_coloss import add_graph_coloss_arguments
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='GMTSF TimeFilter')

    # random seed
    parser.add_argument('--seed', '--random_seed', dest='seed', type=int, default=2026, help='random seed')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='PatchTST',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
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
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=4, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default='avg',
                        help='down sampling method, only support avg, max, conv')
    
    # TimeFilter
    parser.add_argument('--patch_len', type=int, default=16, help='length of patch')
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')

    # optimization
    parser.add_argument('--eval_batch_size', type=int, default=32)
    parser.add_argument('--profile_model', type=int, choices=[0, 1], default=0)
    parser.add_argument('--num_workers', type=int, default=1, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--dbloss_alpha', '--alpha_DBLoss', dest='dbloss_alpha', type=float, default=0.2,
                        help='EMA smoothing factor used by DBLoss')
    parser.add_argument('--dbloss_beta', '--beta_DBLoss', dest='dbloss_beta', type=float, default=0.5,
                        help='seasonal-loss weight used by DBLoss')
    parser.add_argument('--lradj', type=str, default='cosine', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

     # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False, 
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')
    
    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true", help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true", help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true", help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true", help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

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
    add_graph_coloss_arguments(parser)
    parser.add_argument('--alpha_add_loss', type=float, default=0.4, help='MSE weight; CoLoss weights sum to one')
    parser.add_argument('--beta_add_loss', type=float, default=0.6, help='graph-difference weight')
    ################################### add #####################################

    args = parser.parse_args()
    resolve_coloss_patch_arguments(args, parser)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
    
    # random seed
    fix_seed = args.seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    else:
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_addloss{}_numpairs{}_{}_alpha{}_beta{}'.format(
                args.task_name,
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
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_addloss{}_numpairs{}_{}_alpha{}_beta{}'.format(
            args.task_name,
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
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
