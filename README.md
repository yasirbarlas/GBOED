# Generalised Bayesian Optimal Experimental Design (GBOED)

Notes: This repository and its contents support the paper titled ['Robust Experimental Design via Generalised Bayesian Inference'](https://arxiv.org/abs/2511.07671). We recommend citing this paper if you plan on using the contents of this repository in any capacity for your own work/research. Where relevant, code was adapted and used from the following repositories [DAD](https://github.com/ae-foster/dad), [iDAD](https://github.com/desi-ivanova/idad), [RL-BOED](https://github.com/csiro-mlai/RL-BOED), [RL-BOED](https://github.com/yasirbarlas/RL-BOED), and [DFB](https://github.com/takuomatsubara/Discrete-Fisher-Bayes).

### Requirements
- Python 3.9+ - we use Python 3.9.13
- [PyTorch (with CUDA for GPU usage)](https://pytorch.org/get-started/locally/) - we use PyTorch 2.7.0 without GPU usage (CPU only version)
- All other requirements listed in [**requirements.txt**](requirements.txt) - specific versions are listed

## Background

Bayesian optimal experimental design (BOED) is a principled framework for conducting experiments that leverages Bayesian inference to quantify how much information one can expect to gain from selecting a certain design. However, accurate Bayesian inference relies on the assumption that one's statistical model of the data-generating process is correctly specified. If this assumption is violated, Bayesian methods can lead to poor inference and estimates of information gain. Generalised Bayesian (or Gibbs) inference is a more robust probabilistic inference framework that replaces the likelihood in the Bayesian update by a suitable loss function. In this work, we present *Generalised Bayesian Optimal Experimental Design (GBOED)*, an extension of Gibbs inference to the experimental design setting which achieves robustness in both design and inference. Using an extended information-theoretic framework, we derive a new acquisition function, the *Gibbs expected information gain (Gibbs EIG)*. Our empirical results demonstrate that GBOED enhances robustness to outliers and incorrect assumptions about the outcome noise distribution.

## Code

We explore four experimental design problems, namely Bayesian Linear Regression ([**regression.py**](regression.py)), Pharmacokinetics ([**pharmacokinetic.py**](pharmacokinetic.py)), Location Finding ([**location.py**](location.py)), and Constant Elasticity of Substitution ([**ces.py**](ces.py)). The code files for each experimental design problem, aside from Pyro and the other requirements listed in [**requirements.txt**](requirements.txt), rely on the files in [**utils**](/utils). [**utils**](/utils) contains the loss functions used, and a Pyro nested Monte Carlo (NMC) estimator of the Gibbs EIG. To run the code for a specific experimental design problem, one can either simply run the code file from their favourite IDE, or use software like SLURM for running the code over multiple random seeds. Examples of SLURM files are available in [**bash-scripts**](/bash-scripts). General files used for analysing the data after running (ideally) multiple seeds can be found in [**analyses**](/analyses).

## Generalised Bayesian Loss Functions

We use (weighted) score matching and power likelihoods. Our implementation for these on all four problems can be found in [**loss_functions.py**](/utils/loss_functions.py). Constant Elasticity of Substitution cannot (normally) be used with score matching, so only power likelihoods are offered. Generalised Bayesian learning rates are controlled through ``--w``, and loss functions through ``--chosen_loss``. The problems that can use score matching are all Gaussian, so their loss is expressed analytically rather than computed through autograd. For Bayesian inference (and BOED), set ``--chosen_loss="neg-log" --w="1.0"``. Other choices become generalised Bayesian inference (and GBOED).

## Acquisition Functions

One can use generalised Bayesian inference for parameter inference, and any acquisition function for design. One can choose between random design selection ``--typs="random"``, the Bayesian expected information gain (Bayesian EIG) ``--typs="nmc"``, and the Gibbs expected information gain (Gibbs EIG) ``--typs="gibbs-nmc"``. The Gibbs EIG uses our Pyro implementation of the Gibbs NMC estimator. Additional options that can be applied to the Gibbs EIG include ``--importance-weight``, where setting this to `False` deviates from the Gibbs EIG by not using the importance weight, and ``--gibbs-kl-model-predictive``, where setting this to `True` takes the expectation in the Gibbs EIG with respect to the assumed model's predictive $p(y | \xi)$, rather than the generalised Bayesian equivalent $\pi(y | \xi)$. Since we use importance sampling, we can use alternative proposals to compute the Gibbs EIG. ``--proposal="model"`` uses the assumed model, and ``--proposal="student-t"`` uses a Student's $t$ with 3 degrees of freedom (heavier tailed proposal).

## Posterior Approximation

Linear Regression, Pharmacokinetics, and Constant Elasticity of Substitution all use generalised variational inference, which delivers fast and efficient inference. Location Finding by default uses Markov Chain Monte Carlo (MCMC), since the posteriors are multimodal and variational inference becomes a poor approximator (this is shown empirically in our paper). We offer custom classes/functions for these. 
