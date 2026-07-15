import argparse
import json
import yaml


def arg_parse(config_name='config_demo'):
    parser = argparse.ArgumentParser(description='Arguments.')
    # extra parameters
    parser.add_argument('--model_name', dest='model_name', type=str, default='RI-Former',
                        help='name of model name.')
    parser.add_argument('--supervised', dest='supervised', type=str, default='unsup',
                        help='supervised or not.(sup or unsup)')
    parser.add_argument('--task', dest='task', type=str, default='one-hot',
                        help='type of output graphs. (one-hot or continuous)')
    # train & test hype-parameters.
    parser.add_argument('--seed', dest='seed', type=int, default=4396,
                        help='random seed.')
    parser.add_argument('--num_epochs', dest='num_epochs', type=int, default=200,
                        help='number of training epochs.')
    parser.add_argument('--batch_size', dest='batch_size', type=int, default=64,
                        help='batch size.')
    parser.add_argument('--init_lr', dest='init_lr', type=float, default=5e-3,
                        help='initial learning rate.')
    parser.add_argument('--weight_decay', dest='weight_decay', type=float, default=0.0,
                        help='weight decay.')
    parser.add_argument('--lr_reduce_factor', dest='lr_reduce_factor', type=float, default=0.5,
                        help='lr_reduce_factor.')
    parser.add_argument('--lr_schedule_patience', dest='lr_schedule_patience', type=int, default=10,
                        help='lr_schedule_patience.')
    parser.add_argument('--min_lr', dest='min_lr', type=float, default=1e-6,
                        help='min learning rate.')
    parser.add_argument('--variance', dest='variance', type=float, default=5e-5,
                        help='variance for metrics.nll_gaussian().')

    # model hype-parameters.
    parser.add_argument('--num_nodes', dest='num_nodes', type=int,
                        help='number of number of input nodes.')
    parser.add_argument('--num_heads', dest='num_heads', type=int, default=4,
                        help='number of attention heads.')
    parser.add_argument('--dropout', dest='dropout', type=float, default=0.0,
                        help='drop out ratio.')
    parser.add_argument('--residual', dest='residual', type=bool, default=True,
                        help='add residual connections or not.')
    parser.add_argument('--pred_steps', dest='pred_steps', type=int, default=3,
                        help='Number of label classes.')
    # parameters in enc
    parser.add_argument('--enc_num_layers', dest='enc_num_layers', type=int, default=3,
                        help='number of transformer layers in encoder.')
    parser.add_argument('--enc_emb_type', dest='enc_emb_type', type=int, default=1,
                        help='embedding module in encoder.{1:one layer MLP, else:three layers MLP}.')
    parser.add_argument('--graph_structure', dest='graph_structure', type=int, default=1,
                        help='graph structure from average of transformer layers or the last layer.{1: average, '
                             'else: the last layer}')
    # parameters in dec
    parser.add_argument('--dec_num_layers', dest='dec_num_layers', type=int, default=3,
                        help='number of transformer layers in encoder.')

    parser.add_argument('--PE', dest='PE', type=bool, default=True,
                        help='add Laplacian PE or not.')
    parser.add_argument('--prop', dest='prop', type=bool, default=True,
                        help='add long range propagation or not.')
    parser.add_argument('--prop_depth', dest='prop_depth', type=int, default=2,
                        help='if prop is true, the depth of propagation.')
    parser.add_argument('--predictor', dest='predictor', type=str, default='MLP',
                        help='predictor in decoder.')
    # dimensions of input feature
    parser.add_argument('--input-dim', dest='input_dim', type=int,
                        help='input feature dimension.')
    parser.add_argument('--hid-dim', dest='hid_dim', type=int,
                        help='Hidden dimension.')
    parser.add_argument('--output-dim', dest='output_dim', type=int,
                        help='Output dimension.')
    # hype-parameters in other utilities
    parser.add_argument('--tau', dest='tau', type=float, default=0.5,
                        help='temperature parameter in gumbel softmax.')
    parser.add_argument('--hard', dest='hard', type=bool, default=True,
                        help='encode type in gumbel softmax. If true, output is one-hot.')
    parser.add_argument('--eps', dest='eps', type=float, default=1e-10,
                        help='sample parameter eps in gumbel softmax.')
    # data path.
    parser.add_argument('--dataset', dest='dataset', type=str, default='dataset',
                        help='dataset name.')
    parser.add_argument('--field', dest='field', type=str, default='loc',
                        help='data field to predict.')
    parser.add_argument('--dim', dest='dim', type=str, default='x',
                        help='data dims.(x or y)')


    # parser.add_argument('--train_path', dest='train_path', type=str, default='./data/train',
    #                     help='path of training data.')
    # parser.add_argument('--valid_path', dest='valid_path', type=str, default='./data/valid',
    #                     help='path of validation data.')
    # parser.add_argument('--test_path', dest='test_path', type=str, default='./data/test',
    #                     help='path of testing data.')
    parser.add_argument('--result_path', dest='result_path', type=str, default='../results/',
                        help='path of results, include checkpoints and logs.')
    # parser.add_argument('--log_path', dest='log_path', type=str, default='./logs/',
    #                     help='path of logs.')

    #for diffusion
    parser.add_argument('--input_length', type=int, default=50,
                    help='input sequence length')

    parser.add_argument('--data_path', type=str, default=None,
                    help='path to amortized diffusion dataset')

    with open('./configs/' + config_name + '.yaml') as f:
        config_args = yaml.safe_load(f)
        # print(config_args)
    #f.close() #cfg fix 1/2
    parser.set_defaults(**config_args)
    #return parser.parse_args() #cfg fix 2/2
    args = parser.parse_args([])
    return args


if __name__ == '__main__':
    # path error for root path
    args = arg_parse(config_name='config_demo')

    print(args)
