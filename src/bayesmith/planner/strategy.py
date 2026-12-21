"""Turn reviewed preferences into a compatible, executable optimization design."""

from __future__ import annotations

from bayesmith.schemas.profile import ProblemProfile, Strategy


def resolve_strategy(profile: ProblemProfile, requested: str = "auto") -> Strategy:
    multi = len(profile.objectives) == 2
    numeric = bool(profile.parameters) and all(
        p.type in ("integer", "continuous", "stepped_integer") for p in profile.parameters
    )
    proposed = profile.strategy
    if requested == "auto":
        requested = (
            proposed.backend
            if proposed
            else ("botorch" if multi and numeric and len(profile.parameters) <= 15 else "optuna")
        )
    if requested not in ("optuna", "botorch", "sklearn"):
        raise ValueError(f"{requested} is inspection-only. Choose optuna, botorch or sklearn.")
    if proposed and proposed.backend != requested:
        raise ValueError(
            "Backend conflicts with the proposed strategy. Review the proposal or use --backend auto."
        )
    if proposed is None:
        proposed = Strategy.model_validate({"backend": requested})
    if proposed.startup_trials and proposed.startup_trials > profile.budget_trials:
        raise ValueError("startup_trials exceeds the trial budget")
    if requested in ("botorch", "sklearn"):
        if not numeric or len(profile.parameters) > 15:
            raise ValueError(
                "The GP pool requires 1-15 numeric parameters. Use Optuna TPE for mixed spaces."
            )
        if proposed.surrogate == "tpe":
            raise ValueError("TPE requires Optuna")
        if requested == "sklearn":
            if multi or proposed.acquisition not in (None, "UCB"):
                raise ValueError("scikit-learn requires one objective and UCB")
            return proposed.model_copy(
                update={
                    "surrogate": "gp",
                    "kernel": proposed.kernel or "matern52",
                    "acquisition": "UCB",
                }
            )
        noisy = profile.landscape == "high_noise" or (profile.noise_level_pct or 0) > 0
        acquisition = proposed.acquisition or (
            "qLogNEHVI" if multi else "qLogNEI" if noisy else "qLogEI"
        )
        allowed = ("qNEHVI", "qLogNEHVI") if multi else ("qLogEI", "qLogNEI")
        if acquisition not in allowed:
            raise ValueError(
                f"BoTorch with {len(profile.objectives)} objective(s) requires one of {allowed}"
            )
        return proposed.model_copy(
            update={
                "surrogate": "gp",
                "kernel": proposed.kernel or "matern52",
                "acquisition": acquisition,
            }
        )
    gp = (
        proposed.surrogate == "gp" or proposed.kernel is not None or proposed.acquisition == "logEI"
    )
    if proposed.surrogate is None and proposed.acquisition is None and not gp:
        gp = (
            numeric
            and not multi
            and profile.landscape == "smooth"
            and len(profile.parameters) <= 10
        )
    if gp:
        if (
            multi
            or not numeric
            or proposed.kernel not in (None, "matern52")
            or proposed.surrogate == "tpe"
            or proposed.acquisition not in (None, "logEI")
        ):
            raise ValueError(
                "Optuna GP requires one numeric search space, one objective, matern52 and logEI"
            )
        return proposed.model_copy(
            update={"surrogate": "gp", "kernel": "matern52", "acquisition": "logEI"}
        )
    if proposed.acquisition not in (None, "tpe"):
        raise ValueError("Optuna TPE cannot use a custom GP acquisition. Choose BoTorch.")
    return proposed.model_copy(update={"surrogate": "tpe", "acquisition": "tpe"})
