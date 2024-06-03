# RIVA: Efficient Relational Inference with Variate Attention

This repository contains the official PyTorch implementation of the architecture from:

**RIVA: Efficient Relational Inference with Variate Attention**

**Abstract** : Interactive systems are omnipresent across various domains, ranging from dynamic systems in physics to intricate societal dynamics. Relational inference aims to uncover implicit interactions between components based on observed system trajectories. Neural-based methods typically predict the implicit interactions to be those that best facilitate future state prediction; therefore, relational inference is accomplished by successful future state prediction. Recent studies have shown that the Transformer can avoid previous performance degradation and achieve accurate multivariate time series forecasting by switching from temporal attention to variate attention. Intuitively, the implicit interactions should have nontrivial correlations with the attention coefficients, yet how to read out an explicit interaction graph from Transformer still needs to be explored.
We present RIVA, a novel relational inference model that incorporates a variable attention mechanism. RIVA encodes variates' trajectories as an entire rather than encoding multiple variables at the same time point as one token, where the latter is typical in the previous usage of Transformer in relational inference. The introduced variate attention hones in on the relationship between different variates. This shift renders the temporal context mask obsolete, replaced by a novel `spatial domain mask'. This mechanism allows us to redistribute the interaction structure into a mutual gain among multiple components in dynamic prediction, significantly enhancing the model's ability to capture complex interactions. Through extensive experiments, RIVA shows superior performance in complex heterogeneous interaction strengths inference and future state prediction. 



## Requirements
- Python 3.9+
- Pytorch 1.0+ (written for 1.13.0)

## Data generation
See ./data/data_generator/generate_dataset.py 

Generate datasets:
* spring
```
python generate_dataset.py -n 5 -dt 0.001 -sp 0.1 -sf springs5_ -st charge -is 2
```
* kuramoto
```
python generate_dataset_kuramoto.py -n 10 -dt 0.01 -sp 0.1 -sf kuramoto10_ -sm uniform
```

## Run experiments
Here is a typical parameter settings for training RAIN for spring-ball systems with 5 balls.  Note that agent_num, dt, input_length, and output_length should be match to the dataset you have previously created.
Experiments with different hyperparameters are collected into different configs, see ./configs/cfg_xx_.yaml.

```
python train.py --cfg cfg_default
```
The hyperparameters are as follows:

* model_ name : RIVA
* seed : random seed(default:42)
* num_epochs : number of training epochs
* batch_size : size of each mini-batch in trainging and testing
* init_lr : the initial learning rate
* weight_decay ： weight decay rate in trainging
* lr_reduce_factor : the reduce factor of learning rate in training
* lr_schedule_patience: the number of epochs that errors keep not reducing
* min_lr : Minimum learning rate in training, below which the learning rate decays to stop training
* variance : prior for nll_gaussian
* num_nodes : number of size of interaction system
* num_heads : number of heads in attention machanism
* dropout : dropout ratio
* residual : wether to add residual connections
* pred_steps: prediction steps
* enc_num_layers : number of transformer layers in encoder
* dec_num_layers : number of transformer layers in encoder
* prop_depth : the depth of diffusion based propagation
* input_dim : dimension scale of input dynamics
* hid_dim  : dimension scale of hidden layers
* output_dim : dimension scale of output
* dataset : choose the dataset: springs, kuramoto and motion

## CMU motion capture dataset
The CMU motion capture dataset is from http://mocap.cs.cmu.edu/

```
% cmu motion capture
@misc{motion,
  author = {CMU},
  title = {Carnegie-Mellon Motion Capture Database.},
  howpublished ={\url{http: //mocap.cs.cmu.edu}},
  year = 2003,
}
``` 