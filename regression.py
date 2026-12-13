import torch
import os
import argparse
import pyro
import pyro.distributions as dist
import matplotlib.pyplot as plt
import time
import numpy as np
import random
from torch.distributions.constraints import positive
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pyro.contrib.oed.eig import nmc_eig
from pyro.infer.predictive import Predictive
from pyro.util import warn_if_nan

from utils.gibbs_eig import gibbs_nmc_eig
from utils.loss_functions import score_matching_regression

# Get device for PyTorch (GPU or CPU for training)
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#torch.set_default_device(device)

# Set precision for PyTorch
torch.set_default_dtype(torch.float32)
torch.set_printoptions(precision=12)

def iqr(tensor, dim=None, keepdim=False):
    q75 = torch.quantile(tensor, 0.75, dim=dim, keepdim=keepdim, interpolation="midpoint")
    q25 = torch.quantile(tensor, 0.25, dim=dim, keepdim=keepdim, interpolation="midpoint")
    return q75 - q25

def get_c_exponential_decay(i, rate=0.3, q1=1.8, q2=0.2):
    return q1 * np.exp(-rate * i) + q2

# Model
def synthetic_data(xi, true_w=torch.tensor([2.0, 3.0]), noise_dist=dist.Normal(0, 0.5)):
    """Generate synthetic linear regression data."""
    y = sum(true_w[i] * xi**i for i in range(len(true_w)))
    y += noise_dist.sample(y.shape)
    return y

# Huber Model
def corrupted_synthetic_data(xi, true_w=torch.tensor([2.0, 3.0]), noise_dist=dist.Normal(0, 0.5), alpha=0.2):
    """Generate corrupted synthetic linear regression data."""
    # With alpha% chance, add a uniform outlier; otherwise, no outlier
    y = (synthetic_data(xi, true_w, noise_dist))
    outlier_mask = dist.Bernoulli(torch.tensor(alpha)).sample(y.shape)
    outlier = dist.Uniform(3 * noise_dist.stddev, 9 * noise_dist.stddev).sample(y.shape)
    y += - (outlier_mask * outlier)
    return y

def make_model_multivariate(mean, sd, noise_std=0.5, df=None):
    def model(xi):
        """Model function for Bayesian inference."""
        with pyro.plate_stack("plate", xi.shape[:-1]):
            beta = pyro.sample("beta", dist.MultivariateNormal(mean, sd))
            f_x = beta[..., 0].unsqueeze(-1) + beta[..., 1].unsqueeze(-1) * xi
            y = pyro.sample("y", (dist.Normal(f_x, noise_std) if df is None else dist.StudentT(df, f_x, noise_std)).to_event(1))
            return y
    return model

def compute_predictive_distribution(model, xi, num_samples=1000, latents_out=None):
    """
    Computes the predictive distribution for a given model and design points.

    Args:
        model: The Pyro model to sample from.
        xi: The design points (tensor).
        num_samples: Number of samples to draw from the predictive distribution.

    Returns:
        Samples from the predictive distribution (tensor).
    """
    predictive = Predictive(model, num_samples=num_samples)
    samples = predictive(xi)
    if latents_out is not None:
        latents_out.update({k: v.detach() for k, v in samples.items() if k != "y"})
    return samples["y"]

def parameter_metrics(samples_by_site, true_by_site, levels=torch.linspace(0.1, 0.9, 9)):
    xs, ts = [], []
    for s, x in samples_by_site.items():
        t = torch.as_tensor(true_by_site[s], dtype=x.dtype).reshape(-1)
        xs.append(x.reshape(-1, t.numel()))
        ts.append(t)
    x, t = torch.cat(xs, dim=1), torch.cat(ts)
    pit = (x < t).float().mean(0)
    inside = ((pit - 0.5).abs().unsqueeze(0) <= levels.unsqueeze(1) / 2).float().mean(1)
    return {
        "param_rmse": ((x.mean(0) - t) ** 2).mean().sqrt().item(),
        "param_cov": ((pit - 0.5).abs() <= 0.475).float().mean().item(),
        "param_cal": (inside - levels).abs().mean().item(),
        "param_sd": x.std(0).mean().item(),
    }

def all_metrics(latents, true_by_site):
    return parameter_metrics({k: latents[k] for k in true_by_site}, true_by_site)

def metric_columns(extra_metrics):
    keys = ["param_rmse", "param_cov", "param_cal", "param_sd"]
    return ";".join(str([m[k] for m in extra_metrics]) for k in keys)

def pseudo_true_beta(true_w, designs):
    x = designs.reshape(-1)
    X = torch.stack([torch.ones_like(x), x], dim=1)
    f = sum(true_w[i] * x ** i for i in range(len(true_w)))
    return torch.linalg.lstsq(X, f.unsqueeze(-1)).solution.squeeze(-1)

def compute_rmse_predictive_vs_true(predictive_samples, true_values):
    """
    Computes the RMSE between the predictive distribution and the true model.

    Args:
        predictive_samples: Samples from the predictive distribution (tensor).
        true_values: True values from the model (tensor).

    Returns:
        RMSE value.
    """
    # Compute squared errors between predictive samples and true values
    squared_errors = torch.mean((predictive_samples - true_values) ** 2, dim=0)

    # Compute RMSE between predictive samples and true values
    rmse = torch.mean(torch.sqrt(squared_errors), dim=0)
    return rmse.item()

def median_heuristic_bandwidth_per_dim(x, y):
    """
    Compute median heuristic bandwidth per dimension (D,) from combined samples x and y.

    Args:
        x, y: Tensors of shape (N, D, 1)

    Returns:
        Tensor of shape (D,) with one bandwidth per dimension
    """
    x = x.squeeze(-1).to(torch.float32)  # (N, D)
    y = y.squeeze(-1).to(torch.float32)

    xy = torch.cat([x, y], dim=0)  # (2N, D)
    n = xy.shape[0]

    # Get all pairwise differences: (2N, 2N, D)
    diffs = xy.unsqueeze(0) - xy.unsqueeze(1)  # (2N, 2N, D)
    dists_sq = (diffs ** 2)  # (2N, 2N, D)

    # Extract upper triangle indices excluding diagonal
    i, j = torch.triu_indices(n, n, offset=1)
    upper_dists_sq = dists_sq[i, j, :]  # (num_pairs, D)

    # Median across pairs for each dimension → shape (D,)
    h_n = upper_dists_sq.median(dim=0).values
    sigma = torch.sqrt(h_n / 2)
    return sigma

def compute_mmd_vectorized_per_dim(x, y, bandwidths):
    """
    Compute MMD per dimension across 100 dimensions and average.

    Args:
        x, y: Tensors of shape (N, D, 1)
        bandwidths: Tensor of shape (D,) or float

    Returns:
        Scalar: average MMD over D dimensions
    """
    assert x.shape == y.shape and x.dim() == 3
    x = x.squeeze(-1).to(torch.float32)  # (N, D)
    y = y.squeeze(-1).to(torch.float32)

    N, D = x.shape

    x1 = x.unsqueeze(1)  # (N, 1, D)
    x2 = x.unsqueeze(0)  # (1, N, D)
    y1 = y.unsqueeze(1)
    y2 = y.unsqueeze(0)

    # Per-dimension bandwidths: shape (1, 1, D) for broadcasting
    bw = bandwidths.view(1, 1, D)

    k_xx = torch.exp(-((x1 - x2) ** 2) / (2 * bw ** 2))  # (N, N, D)
    k_yy = torch.exp(-((y1 - y2) ** 2) / (2 * bw ** 2))  # (N, N, D)
    k_xy = torch.exp(-((x1 - y2) ** 2) / (2 * bw ** 2))  # (N, N, D)

    # Unbiased MMD estimator (leave out diagonal terms for k_xx and k_yy)
    Nx = x.shape[0]
    Ny = y.shape[0]
    # k_xx: (Nx, Nx, D), k_yy: (Ny, Ny, D), k_xy: (Nx, Ny, D)

    # Remove diagonal for k_xx and k_yy
    if Nx > 1:
        mask_xx = ~torch.eye(Nx, dtype=torch.bool, device=x.device)
        k_xx_sum = k_xx[mask_xx].view(Nx, Nx - 1, D).sum(dim=(0, 1))
        mmd_xx = k_xx_sum / (Nx * (Nx - 1))
    else:
        mmd_xx = torch.zeros(D, device=x.device)

    if Ny > 1:
        mask_yy = ~torch.eye(Ny, dtype=torch.bool, device=y.device)
        k_yy_sum = k_yy[mask_yy].view(Ny, Ny - 1, D).sum(dim=(0, 1))
        mmd_yy = k_yy_sum / (Ny * (Ny - 1))
    else:
        mmd_yy = torch.zeros(D, device=y.device)

    k_xy_sum = k_xy.sum(dim=(0, 1))
    mmd_xy = 2 * k_xy_sum / (Nx * Ny) if Nx > 0 and Ny > 0 else torch.zeros(D, device=x.device)

    mmds = mmd_xx + mmd_yy - mmd_xy  # (D,)
    return torch.mean(mmds, dim=0).item()  # scalar

def compute_mean_log_likelihood(predictive_samples, true_values, model, xi, num_theta_samples=100, noise_std=2.0):
    """
    Vectorized computation of mean log-likelihood for the predictive distribution.

    Args:
        predictive_samples: Samples from the predictive distribution (tensor of shape [N, D, 1]).
        true_values: True values from the model (tensor of shape [N, D, 1]).
        model: The Pyro model to sample from.
        xi: The design points (tensor of shape [D, 1]).
        num_theta_samples: Number of samples to draw from the posterior distribution.
        noise_std: Standard deviation of the likelihood noise.

    Returns:
        Mean log-likelihood value (scalar).
    """
    D = xi.shape[0]  # Number of designs
    N = predictive_samples.shape[0]  # Number of y samples
    M = num_theta_samples  # Number of theta samples

    # Sample theta from the posterior for all designs at once
    posterior = Predictive(model, num_samples=M)
    theta_samples = posterior(xi)["beta"]  # shape: (M, D, 2)

    # Compute mean log-likelihood for each design, vectorized over samples
    # true_values: (N, D, 1) -> (N, D)
    y = true_values.squeeze(-1)  # (N, D)
    xi_flat = xi.squeeze(-1)     # (D,)

    # theta_samples: (M, D, 2)
    beta0 = theta_samples[..., 0]  # (M, D)
    beta1 = theta_samples[..., 1]  # (M, D)

    # Compute mean for each theta sample and design: (M, D)
    means = beta0 + beta1 * xi_flat  # (M, D)

    # For each design d, compute log-likelihood of all y[:, d] under all theta_samples[:, d]
    # Expand means to (M, D, N), y to (1, D, N)
    means_exp = means.unsqueeze(-1)  # (M, D, 1)
    y_exp = y.T.unsqueeze(0)         # (1, D, N)

    # Compute log_prob: (M, D, N)
    log_probs = dist.Normal(means_exp, noise_std).log_prob(y_exp)  # (M, D, N)

    # Average over theta samples (M) for each design and y: (D, N)
    log_likelihoods = torch.logsumexp(log_probs, dim=0) - np.log(M)  # (D, N)

    print(f"Log likelihoods shape: {log_likelihoods.shape}")

    # Average over N samples and D designs
    mean_log_likelihood = torch.mean(torch.mean(log_likelihoods, dim=1), dim=0)  # (scalar)
    return mean_log_likelihood.item()

# Function to run the experiment for a given random seed
def run_experiment(random_s, noise_std=0.5, noise_dist=dist.Normal(0, 0.5), T=10, N=100, M=10, w=1.0, chosen_loss="score-matching-default", misspecification="none", inference="bayesian", typ="nmc", c_imq=0.0, b_use_expdecay=False, b_expdecay_imq=0.0, proposal="model", use_importance_weight=True, gibbs_kl_model_predictive=False):
    w = noise_std / np.sqrt(2) if str(w) == "default" else float(w)
    prop_tag = "" if proposal == "model" else f"_prop{proposal}"
    if not use_importance_weight:
        prop_tag += "_noIW"
        if proposal != "model":
            print("WARNING: use_importance_weight=False assumes q = p(y | theta, xi); use --proposal model.")
    if gibbs_kl_model_predictive:
        prop_tag += "_modelpred"
        if proposal != "model":
            print("WARNING: gibbs_kl_model_predictive draws y ~ p(y | xi) from the proposal model; use --proposal model.")
        if not use_importance_weight:
            print("NOTE: gibbs_kl_model_predictive ignores use_importance_weight.")
    
    prior_mean = torch.zeros(2)
    prior_var = torch.eye(2)
        
    def model(xi):
        """Model function for Bayesian inference."""
        with pyro.plate_stack("plate", xi.shape[:-1]):
            beta = pyro.sample("beta", dist.MultivariateNormal(prior_mean, prior_var))
            f_x = beta[..., 0].unsqueeze(-1) + beta[..., 1].unsqueeze(-1) * xi
            y = pyro.sample("y", dist.Normal(f_x, noise_std).to_event(1))
            return y

    def guide(xi):
        # The guide is initialised at the prior
        posterior_mean = pyro.param("posterior_mean", prior_mean.clone())
        posterior_var = pyro.param("posterior_var", prior_var.clone(), constraint=positive)
        pyro.sample("beta", dist.MultivariateNormal(posterior_mean, posterior_var))

    # This represents a batch of candidate designs (from -4 to 4, 100 points evenly spaced)
    candidate_designs = torch.linspace(*(-4, 4), steps=100, dtype=torch.float).unsqueeze(-1)

    random.seed(random_s)
    np.random.seed(random_s)
    torch.manual_seed(random_s)
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False

    true_beta = dist.MultivariateNormal(prior_mean, prior_var).sample()
    print("true_beta", true_beta)
    if misspecification == "quadratic":
        true_w = torch.cat([true_beta, dist.Normal(0.0, 1.0).sample((1,))])
        print("true_w (quadratic)", true_w)
    else:
        true_w = true_beta

    metric_target_beta = pseudo_true_beta(true_w, candidate_designs) if misspecification == "quadratic" else true_beta
    print("metric target beta", metric_target_beta)

    ys = torch.tensor([])
    ls = torch.tensor([])
    history = [(prior_mean.detach().clone().cpu().numpy(), prior_var.detach().clone().cpu().numpy())]
    pyro.clear_param_store()
    current_model = make_model_multivariate(prior_mean, prior_var, noise_std=noise_std)

    #eigs = []
    #losses = []
    rmses = []
    mmds = []
    log_likelihoods = []
    extra_metrics = []
    max_eigs = []

    print("Initial model statistics:")
    latents = {}
    predictive_samples = compute_predictive_distribution(current_model, candidate_designs, num_samples=1000, latents_out=latents)
    print(f"Predictive samples shape: {predictive_samples.shape}")
    true_values = synthetic_data(candidate_designs.expand(predictive_samples.shape[0], -1, -1), true_w=true_w, noise_dist=noise_dist)
    print(f"True values shape: {true_values.shape}")

    rmse_predictive = compute_rmse_predictive_vs_true(predictive_samples, true_values)
    rmses.append(rmse_predictive)
    print(f"RMSE between predictive distribution and true model: {rmse_predictive}")

    mmd_predictive = compute_mmd_vectorized_per_dim(predictive_samples, true_values, bandwidths=median_heuristic_bandwidth_per_dim(predictive_samples, true_values))
    mmds.append(mmd_predictive)
    print(f"MMD between predictive distribution and true model: {mmd_predictive}")

    log_likelihood_predictive = compute_mean_log_likelihood(predictive_samples, true_values, current_model, candidate_designs, num_theta_samples=100, noise_std=noise_std)
    log_likelihoods.append(log_likelihood_predictive)
    extra_metrics.append(all_metrics(latents, {"beta": metric_target_beta}))
    print(f"Parameter RMSE between posterior and true parameters: {extra_metrics[-1]['param_rmse']}")
    print(f"Parameter coverage (95% credible interval): {extra_metrics[-1]['param_cov']}")
    print(f"Parameter calibration error: {extra_metrics[-1]['param_cal']}")
    print(f"Mean posterior sd: {extra_metrics[-1]['param_sd']}")
    print(f"Mean log-likelihood between predictive distribution and true model: {log_likelihood_predictive}")

    # Loss function
    dsm = score_matching_regression(w=w, mean_vec=prior_mean.unsqueeze(-1), covariance_mat=prior_var, std_y=noise_std)

    # Use the desired loss function
    if chosen_loss == "score-matching-weighted":
        gen_loss_fn = dsm.dm_weighted
    elif chosen_loss == "score-matching-default":
        gen_loss_fn = dsm.dm_normal
    elif chosen_loss == "neg-log":
        gen_loss_fn = dsm.negative_log_likelihood
    else:
        raise ValueError(f"Unknown loss function: {chosen_loss}. Choose from 'score-matching-weighted', 'score-matching-default', or 'neg-log'.")
    
    outer_w = 1.0 if chosen_loss == "score-matching-weighted" else w

    # Generalised ELBO function for SVI
    def generalised_elbo(model, guide, *args, num_particles=5, **kwargs):
        losses = []

        for _ in range(num_particles):
            guide_trace = pyro.poutine.trace(guide).get_trace(*args, **kwargs)
            guide_trace.compute_log_prob()

            theta = guide_trace.nodes["beta"]["value"]

            model_trace = pyro.poutine.trace(pyro.poutine.replay(model, trace=guide_trace)).get_trace(*args, **kwargs)
            model_trace.compute_log_prob()

            x_data = args[0].reshape(-1, 1)  # (t, 1)
            y_data = model_trace.nodes["y"]["value"].reshape(-1, 1)  # (t, 1)

            loss_terms = gen_loss_fn(x_data, y_data, theta, predictive=pred_elbo_samples, tau=tau, c_squared=c_squared)
            loss_sum = -outer_w * loss_terms.sum()

            # Compute the log probabilities of the model and guide, using loss_sum to replace the log likelihood
            log_p_t = loss_sum + model_trace.log_prob_sum(site_filter=lambda name, site: site["type"] == "sample" and site["is_observed"] is False)  # remove obs
            log_q_t = guide_trace.log_prob_sum()

            # Compute the ELBO
            losses.append(-(log_p_t - log_q_t))

        loss = torch.stack(losses).mean()
        warn_if_nan(loss, "Generalised ELBO loss")
        return loss

    posterior_mean = prior_mean
    posterior_var = prior_var

    time_before_experiment = time.time()

    for experiment in range(T):
        print(f"Experiment {experiment + 1}")

        tau = 1.0

        if c_imq == 0:
            c_squared = None
        else:
            c_squared = c_imq ** 2

        if b_use_expdecay == True:
            if b_expdecay_imq <= 0:
                c_squared = None
            else:
                c_squared = get_c_exponential_decay(experiment, rate=b_expdecay_imq, q1=1.8, q2=0.2) ** 2

        if typ == "nmc":
            # Standard Bayesian EIG
            eig = nmc_eig(
                current_model,
                candidate_designs,
                ["y"],
                ["beta"],
                N=N, M=M
            )

            max_eigs.append(torch.max(eig).item())
            best_l = torch.argmax(eig).float().detach()
            best_l = (int(best_l.item()))
            best_design = candidate_designs[best_l]
        
        elif typ == "gibbs-nmc":
            if proposal == "model":
                proposal_model = current_model
            elif proposal == "student-t":
                proposal_model = make_model_multivariate(posterior_mean.detach().clone(), posterior_var.detach().clone(), noise_std=noise_std, df=3)
            else:
                raise ValueError(f"Unknown proposal: {proposal}. Choose from 'model' or 'student-t'.")
            # Gibbs EIG
            eig = gibbs_nmc_eig(
                    proposal_model,
                    candidate_designs,       # design, or in this case, tensor of possible designs
                    lambda *args, **kwargs: gen_loss_fn(*args, predictive=predictive_samples, tau=tau, c_squared=c_squared, **kwargs), # loss function
                    ["y"],                     # site label of observations, could be a list
                    ["beta"],                 # site label of "targets" (latent variables), could also be list
                    N=N, M=M, w=outer_w,
                    use_importance_weight=use_importance_weight,
                    gibbs_kl_model_predictive=gibbs_kl_model_predictive,
            )

            max_eigs.append(torch.max(eig).item())
            best_l = torch.argmax(eig).float().detach()
            best_l = (int(best_l.item()))
            best_design = candidate_designs[best_l]

        elif typ == "random":
            # Random design selection
            best_design = candidate_designs[random.randint(0, candidate_designs.shape[0] - 1)]

        else:
            raise ValueError(f"Unknown utility function: {typ}. Choose from 'nmc', 'gibbs-nmc', or 'random'.")

        #print(eig, eig.shape)

        print("Best design at xi =", round(best_design.detach().item(), 4))

        if misspecification == "none":
            y = synthetic_data(best_design, true_w=true_w, noise_dist=noise_dist)
        elif misspecification == "outlier":
            y = corrupted_synthetic_data(best_design, true_w=true_w, noise_dist=noise_dist, alpha=0.3)
        elif misspecification == "quadratic":
            y = synthetic_data(best_design, true_w=true_w, noise_dist=noise_dist)
        elif misspecification == "laplace":
            y = synthetic_data(best_design, true_w=true_w, noise_dist=dist.Laplace(0, noise_std))
        else:
            raise ValueError(f"Unknown misspecification type: {misspecification}. Choose from 'none', 'outlier', 'laplace', or 'quadratic'.")

        ls = torch.cat([ls, best_design.expand(1)], dim=0)
        ys = torch.cat([ys, y.expand(1)])
        
        print("Current history:")
        print(f"Designs: {ls} \nObservations: {ys}")

        pred_elbo_samples = compute_predictive_distribution(current_model, ls.unsqueeze(-1), num_samples=1000)

        if inference == "bayesian":
            elbo_loss = generalised_elbo
        elif inference == "gibbs":
            elbo_loss = generalised_elbo
        else:
            raise ValueError(f"Unknown inference type: {inference}. Choose from 'bayesian' or 'gibbs'.")

        conditioned_model = pyro.condition(model, {"y": ys})
        svi = SVI(conditioned_model,
                guide,
                Adam({"lr": 0.005}),
                loss=elbo_loss)
        num_iters = 10000
        for i in range(num_iters + 1):
            elbo = svi.step(ls)
            if i % 250 == 0:
                print(f'({i})', elbo)

        posterior_mean = pyro.param("posterior_mean")
        posterior_var = pyro.param("posterior_var")

        print(f"Posterior mean: {posterior_mean.detach().clone().cpu().numpy()}")
        print(f"Posterior variance: {posterior_var.detach().clone().cpu().numpy()}")

        history.append((posterior_mean.detach().clone().cpu().numpy(), posterior_var.detach().clone().cpu().numpy()))
        current_model = make_model_multivariate(posterior_mean.detach().clone(), posterior_var.detach().clone(), noise_std=noise_std)

        latents = {}
        predictive_samples = compute_predictive_distribution(current_model, candidate_designs, num_samples=1000, latents_out=latents)
        true_values = synthetic_data(candidate_designs.unsqueeze(0).expand(predictive_samples.shape[0], -1, -1), true_w=true_w, noise_dist=noise_dist)
        
        rmse_predictive = compute_rmse_predictive_vs_true(predictive_samples, true_values)
        rmses.append(rmse_predictive)
        print(f"RMSE between predictive distribution and true model: {rmse_predictive}")

        mmd_predictive = compute_mmd_vectorized_per_dim(predictive_samples, true_values, bandwidths=median_heuristic_bandwidth_per_dim(predictive_samples, true_values))
        mmds.append(mmd_predictive)
        print(f"MMD between predictive distribution and true model: {mmd_predictive}")

        log_likelihood_predictive = compute_mean_log_likelihood(predictive_samples, true_values, current_model, candidate_designs, num_theta_samples=100, noise_std=noise_std)
        log_likelihoods.append(log_likelihood_predictive)
        extra_metrics.append(all_metrics(latents, {"beta": metric_target_beta}))
        print(f"Parameter RMSE between posterior and true parameters: {extra_metrics[-1]['param_rmse']}")
        print(f"Parameter coverage (95% credible interval): {extra_metrics[-1]['param_cov']}")
        print(f"Parameter calibration error: {extra_metrics[-1]['param_cal']}")
        print(f"Mean posterior sd: {extra_metrics[-1]['param_sd']}")
        print(f"Mean log-likelihood between predictive distribution and true model: {log_likelihood_predictive}")

        final_elapsed = time.time() - time_before_experiment

        # Print time taken
        print("Time taken in seconds:", final_elapsed)

    print(f"Final history: {[(x, y) for x, y in history]}")

    with open(f"_regress_results_{chosen_loss}_misspec_{misspecification}_N{N}_M{M}_std{noise_std}_w{round(w, 4)}{prop_tag}_1.txt", "a") as file:
        file.write(f"{random_s};{rmses};{mmds};{log_likelihoods};{max_eigs};{final_elapsed};{metric_columns(extra_metrics)}\n")

    with open(f"_regress_results_{chosen_loss}_misspec_{misspecification}_N{N}_M{M}_std{noise_std}_w{round(w, 4)}{prop_tag}_2.txt", "a") as file:
        # Convert eigs, losses, and history to lists of lists for easier downstream processing
        eigs_list = [] #[e.tolist() if hasattr(e, "tolist") else list(e) for e in eigs] # append eigs to a list to use this (from EIG)
        losses_list = [] #[l.tolist() if hasattr(l, "tolist") else list(l) for l in losses] # append losses to a list to use this (from EIG)
        history_list = [(h[0].tolist() if hasattr(h[0], "tolist") else list(h[0]),
                 h[1].tolist() if hasattr(h[1], "tolist") else list(h[1])) for h in history]
        file.write(f"{random_s};{eigs_list};{losses_list};{ls.tolist()};{ys.tolist()};{history_list}\n")

# Use ThreadPoolExecutor or ProcessPoolExecutor for parallelism
# For CPU-intensive tasks like Pyro, ProcessPoolExecutor is usually better.
if __name__ == "__main__":
    # https://stackoverflow.com/questions/715417/converting-from-a-string-to-boolean-in-python
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser = argparse.ArgumentParser(description="Linear Regression"
                                                 " iterated experiment design")
    parser.add_argument("--seed", type=int, default=50, help="Random seed for reproducibility")
    parser.add_argument("--N", type=int, default=10000, help="Number of samples for EIG estimation (N)")
    parser.add_argument("--M", type=int, default=100, help="Number of samples for EIG estimation (M)")
    parser.add_argument("--noise_std", type=float, default=1.2, help="Standard deviation of the noise")
    parser.add_argument("--w", type=str, default="1.0", help="Gibbs weighting parameter, or 'default' for sigma/sqrt(2)")
    parser.add_argument("--chosen_loss", type=str, default="score-matching-weighted", help="Chosen loss function, 'neg-log', 'score-matching-default', or 'score-matching-weighted'")
    parser.add_argument("--misspecification", type=str, default="none", help="Type of model misspecification: 'none', 'outlier', 'laplace', or 'quadratic'")
    parser.add_argument("--inference", type=str, default="gibbs", help="Type of inference: 'bayesian' or 'gibbs'")
    parser.add_argument("--typ", type=str, default="gibbs-nmc", help="Type of design selection: 'nmc', 'gibbs-nmc', or 'random'")
    parser.add_argument("--T", type=int, default=5, help="Number of experiments to run")
    parser.add_argument("--proposal", type=str, default="model", choices=["model", "student-t"], help="Proposal for y in the Gibbs EIG: 'model' (assumed Gaussian model) or 'student-t' (Student-t, df=3)")
    parser.add_argument("--c-imq", default=0.0, type=float,
                        help="Input '0.0' for adaptive predictive variance (Laplante)." \
                        "Smaller values of c downweight observations faster.")
    parser.add_argument("--b-use-expdecay", type=str2bool, default=True, help="Whether to use exponential decay for c or not")
    parser.add_argument("--b-expdecay-imq", default=0.04, type=float,
                        help="Smaller values of b lead to slow decreases in c per experiment/timestep.")
    parser.add_argument("--importance-weight", type=str2bool, default=True,
                        help="Use the importance weight in the Gibbs EIG.")
    parser.add_argument("--gibbs-kl-model-predictive", type=str2bool, default=False,
                        help="Use model-predictive p(y|xi) (inner Gibbs posterior via self-normalised weights over M prior draws).")
    #parser.add_argument("--directory", type=str, help="Directory to save results")
    args = parser.parse_args()
    run_experiment(
        random_s=args.seed,
        noise_std=args.noise_std,
        noise_dist=dist.Normal(0, args.noise_std),
        T=args.T,
        N=args.N,
        M=args.M,
        w=args.w,
        chosen_loss=args.chosen_loss,
        misspecification=args.misspecification,
        inference=args.inference,
        typ=args.typ,
        c_imq=args.c_imq,
        b_use_expdecay=args.b_use_expdecay,
        b_expdecay_imq=args.b_expdecay_imq,
        proposal=args.proposal,
        use_importance_weight=args.importance_weight,
        gibbs_kl_model_predictive=args.gibbs_kl_model_predictive
    )
