"""Gaussian process candidate selection for the standalone numeric study."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from scipy.stats import qmc

Record = dict[str, Any]


def decode(p: Record, unit: float) -> int | float:
    lo, hi = p["bounds"]
    if p["type"] in ("integer", "stepped_integer"):
        step = p.get("step") or p.get("multiple_of") or 1
        last = (hi - lo) // step
        return int(lo + min(last, int(unit * (last + 1))) * step)
    if p["type"] != "continuous":
        raise ValueError("GP pool requires numeric parameters")
    if p.get("scale") == "log":
        return float(
            min(hi, max(lo, math.exp(math.log(lo) + unit * (math.log(hi) - math.log(lo)))))
        )
    return float(lo + unit * (hi - lo))


def encode(p: Record, value: float) -> float:
    lo, hi = p["bounds"]
    if lo == hi:
        return 0.0
    if p.get("scale") == "log":
        lo, hi, value = math.log(lo), math.log(hi), math.log(value)
    return float((value - lo) / (hi - lo))


def propose(
    cfg: Record, rows: list[Record], feasible: Callable[[Record], bool]
) -> tuple[Record | None, str]:
    """Rank distinct lattice points after snapping and checking analytical constraints."""
    profile, design = cfg["profile"], cfg["strategy"]
    params = profile["parameters"]
    seed = cfg["seed"] + len(rows)
    draws = qmc.Sobol(len(params), scramble=True, seed=seed).random_base2(9)
    seen = {tuple(r["params"][p["name"]] for p in params) for r in rows}
    good = [r for r in rows if r["status"] == "OK" and not r.get("imputed")]
    pool = []
    for draw in draws.tolist():
        point = {p["name"]: decode(p, u) for p, u in zip(params, draw, strict=True)}
        key = tuple(point.values())
        if key not in seen and feasible(point):
            if len(good) < cfg["n_startup_trials"]:
                return point, "sobol"
            seen.add(key)
            pool.append(point)
            if len(pool) == 128:
                break
    if not pool:
        return None, "exhausted"

    if cfg["sampler"] == "SklearnGP":
        return sklearn_point(params, profile["objectives"][0], good, pool, design, seed), "UCB"
    return botorch_point(params, profile["objectives"], good, pool, design, seed)


def sklearn_point(
    params: list[Record],
    objective: Record,
    good: list[Record],
    pool: list[Record],
    design: Record,
    seed: int,
) -> Record:
    import numpy as np
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel

    if design["acquisition"] != "UCB":
        raise ValueError("scikit-learn requires UCB")
    scales = np.ones(len(params))
    kernel = design["kernel"]
    base = (
        RBF(scales)
        if kernel == "rbf"
        else Matern(scales, nu={"matern32": 1.5, "matern52": 2.5}[kernel])
    )
    model = GaussianProcessRegressor(
        kernel=base + WhiteKernel(noise_level=0.01), normalize_y=True, random_state=seed
    )
    sign = 1 if objective["direction"] == "maximize" else -1
    model.fit(
        [[encode(p, r["params"][p["name"]]) for p in params] for r in good],
        [r["objective"] * sign for r in good],
    )
    mean, std = model.predict(
        [[encode(p, x[p["name"]]) for p in params] for x in pool], return_std=True
    )
    scores = mean + 2.0 * std
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite GP scores")
    return pool[int(np.argmax(scores))]


def botorch_point(
    params: list[Record],
    objectives: list[Record],
    good: list[Record],
    pool: list[Record],
    design: Record,
    seed: int,
) -> tuple[Record, str]:
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.gp_regression import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    torch.manual_seed(seed)

    def inputs(points: list[Record]) -> torch.Tensor:
        return torch.tensor(
            [[encode(p, x[p["name"]]) for p in params] for x in points], dtype=torch.double
        )

    train_x = inputs([row["params"] for row in good])
    models = []
    utilities = []
    for obj in objectives:
        sign = 1 if obj["direction"] == "maximize" else -1
        values = [
            r["objective"] if len(objectives) == 1 else r["objectives"][obj["name"]] for r in good
        ]
        y = torch.tensor(values, dtype=torch.double).unsqueeze(-1) * sign
        utilities.append(y)
        kernel = design["kernel"]
        base = (
            RBFKernel(ard_num_dims=len(params))
            if kernel == "rbf"
            else MaternKernel(
                nu={"matern32": 1.5, "matern52": 2.5}[kernel], ard_num_dims=len(params)
            )
        )
        model = SingleTaskGP(train_x, y, covar_module=ScaleKernel(base))
        fit_gpytorch_mll(
            ExactMarginalLogLikelihood(model.likelihood, model),
            optimizer_kwargs={"options": {"maxiter": 50}},
        )
        models.append(model)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]), seed=seed)
    name = design["acquisition"]
    acquisition: Any
    if len(models) == 2:
        # Recompute a conservative reference in maximization units, never using holdout data.
        reference = [float(y.min() - 0.1 * (y.max() - y.min()).clamp_min(1e-6)) for y in utilities]
        cls = {
            "qNEHVI": qNoisyExpectedHypervolumeImprovement,
            "qLogNEHVI": qLogNoisyExpectedHypervolumeImprovement,
        }[name]
        acquisition = cls(
            model=ModelListGP(*models),
            ref_point=reference,
            X_baseline=train_x,
            sampler=sampler,
            prune_baseline=False,
        )
    elif name == "qLogNEI":
        acquisition = qLogNoisyExpectedImprovement(
            model=models[0], X_baseline=train_x, sampler=sampler
        )
    elif name == "qLogEI":
        acquisition = qLogExpectedImprovement(
            model=models[0], best_f=utilities[0].max(), sampler=sampler
        )
    else:
        raise ValueError("Unsupported acquisition for a scalar objective")
    with torch.no_grad():
        points = inputs(pool)
        scores = torch.cat(
            [
                acquisition(points[i : i + 32].unsqueeze(1)).flatten()
                for i in range(0, len(pool), 32)
            ]
        )
    if not torch.isfinite(scores).any():
        raise ValueError("No finite acquisition scores")
    scores[~torch.isfinite(scores)] = -torch.inf
    return pool[int(scores.argmax().item())], str(name)
