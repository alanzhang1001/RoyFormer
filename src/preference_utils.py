import argparse
import random
from typing import Dict, Tuple

import numpy as np


UTILITY_TYPES = ("ces", "linear", "cobb_douglas", "leontief")


def add_preference_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--utility-type",
        choices=UTILITY_TYPES,
        default="ces",
        help="Preference family used to generate and evaluate the data.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.8,
        help="Elasticity of substitution for CES. Ignored by non-CES families.",
    )
    return parser


def validate_preference_args(utility_type: str, sigma: float) -> None:
    if utility_type == "ces":
        if sigma <= 0:
            raise ValueError("CES requires `sigma > 0`.")
        if np.isclose(sigma, 1.0):
            raise ValueError("`sigma=1` is singular for CES. Use `--utility-type cobb_douglas` instead.")


def reconstruct_alpha(upc_num: int, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    alpha_raw = np.asarray([rng.uniform(0, 1) for _ in range(upc_num)], dtype=np.float64)
    return alpha_raw / alpha_raw.sum()


def preference_label(utility_type: str, sigma: float) -> str:
    if utility_type == "ces":
        return f"ces_sigma_{sigma:g}"
    return utility_type


def _as_price_matrix(price_matrix) -> np.ndarray:
    price_matrix = np.asarray(price_matrix, dtype=np.float64)
    if price_matrix.ndim == 1:
        price_matrix = price_matrix.reshape(1, -1)
    return price_matrix


def _as_expenditure_vector(expenditure) -> np.ndarray:
    expenditure = np.asarray(expenditure, dtype=np.float64)
    if expenditure.ndim == 0:
        expenditure = expenditure.reshape(1)
    return expenditure


def ces_price_aggregator(price_matrix, alpha: np.ndarray, sigma: float) -> np.ndarray:
    price_matrix = _as_price_matrix(price_matrix)
    return np.power(
        np.sum(alpha.reshape(1, -1) * np.power(price_matrix, 1.0 - sigma), axis=1),
        1.0 / (1.0 - sigma),
    )


def linear_price_aggregator(price_matrix, alpha: np.ndarray) -> np.ndarray:
    price_matrix = _as_price_matrix(price_matrix)
    return np.min(price_matrix / alpha.reshape(1, -1), axis=1)


def cobb_douglas_price_aggregator(price_matrix, alpha: np.ndarray) -> np.ndarray:
    price_matrix = _as_price_matrix(price_matrix)
    return np.exp(np.sum(alpha.reshape(1, -1) * (np.log(price_matrix) - np.log(alpha.reshape(1, -1))), axis=1))


def leontief_price_aggregator(price_matrix, alpha: np.ndarray) -> np.ndarray:
    price_matrix = _as_price_matrix(price_matrix)
    return np.sum(price_matrix * alpha.reshape(1, -1), axis=1)


def price_aggregator(price_matrix, alpha: np.ndarray, utility_type: str, sigma: float) -> np.ndarray:
    if utility_type == "ces":
        return ces_price_aggregator(price_matrix, alpha, sigma)
    if utility_type == "linear":
        return linear_price_aggregator(price_matrix, alpha)
    if utility_type == "cobb_douglas":
        return cobb_douglas_price_aggregator(price_matrix, alpha)
    if utility_type == "leontief":
        return leontief_price_aggregator(price_matrix, alpha)
    raise ValueError(f"Unsupported utility type: {utility_type}")


def expenditure_for_utility(price_matrix, utility_level, alpha: np.ndarray, utility_type: str, sigma: float) -> np.ndarray:
    utility_level = np.asarray(utility_level, dtype=np.float64)
    return utility_level * price_aggregator(price_matrix, alpha, utility_type, sigma)


def utility_from_price_and_expenditure(price_matrix, expenditure, alpha: np.ndarray, utility_type: str, sigma: float) -> np.ndarray:
    expenditure = _as_expenditure_vector(expenditure)
    return expenditure / price_aggregator(price_matrix, alpha, utility_type, sigma)


def marshallian_demand(price_matrix, expenditure, alpha: np.ndarray, utility_type: str, sigma: float) -> Dict[str, np.ndarray]:
    price_matrix = _as_price_matrix(price_matrix)
    expenditure = _as_expenditure_vector(expenditure)
    total_budget = expenditure.reshape(-1, 1)
    n_obs, n_goods = price_matrix.shape

    if utility_type == "ces":
        numerator = alpha.reshape(1, -1) * np.power(price_matrix, 1.0 - sigma)
        share = numerator / numerator.sum(axis=1, keepdims=True)
        qty = share * total_budget / price_matrix
        utility = utility_from_price_and_expenditure(price_matrix, expenditure, alpha, utility_type, sigma)
    elif utility_type == "linear":
        value_ratio = alpha.reshape(1, -1) / price_matrix
        winner = np.argmax(value_ratio, axis=1)
        share = np.zeros((n_obs, n_goods), dtype=np.float64)
        share[np.arange(n_obs), winner] = 1.0
        qty = np.zeros((n_obs, n_goods), dtype=np.float64)
        qty[np.arange(n_obs), winner] = expenditure / price_matrix[np.arange(n_obs), winner]
        utility = expenditure * value_ratio[np.arange(n_obs), winner]
    elif utility_type == "cobb_douglas":
        share = np.broadcast_to(alpha.reshape(1, -1), (n_obs, n_goods)).copy()
        qty = share * total_budget / price_matrix
        utility = np.exp(np.sum(alpha.reshape(1, -1) * np.log(np.clip(qty, 1e-12, None)), axis=1))
    elif utility_type == "leontief":
        utility = utility_from_price_and_expenditure(price_matrix, expenditure, alpha, utility_type, sigma)
        qty = utility.reshape(-1, 1) * alpha.reshape(1, -1)
        share = qty * price_matrix / total_budget
    else:
        raise ValueError(f"Unsupported utility type: {utility_type}")

    return {
        "share": share,
        "qty": qty,
        "utility": utility,
    }


def generate_price_expenditure_panel(
    upc_num: int,
    store_num: int,
    week_num: int,
    seed: int,
    base_expenditure: float,
    inflation_rate: float,
    expenditure_rate: float,
    price_noise_std: float,
    item_price_shock_std: float = 0.0,
) -> Dict[str, np.ndarray]:
    alpha = reconstruct_alpha(upc_num, seed)

    upc_labels = np.asarray([f"upc{x:0{len(str(upc_num))}d}" for x in range(1, upc_num + 1)], dtype=object)
    store_labels = np.asarray([f"store{x:0{len(str(store_num))}d}" for x in range(1, store_num + 1)], dtype=object)
    week_values = np.arange(1, week_num + 1, dtype=np.int32)

    base_price_rng = random.Random(seed)
    base_price = np.asarray([base_price_rng.uniform(1, 100) for _ in range(upc_num)], dtype=np.float64)
    store_adj_rng = random.Random(seed)
    store_adj = np.asarray([store_adj_rng.uniform(0.5, 1.5) for _ in range(store_num)], dtype=np.float64)
    store_exp_rng = random.Random(seed)
    store_expenditure_scale = np.asarray([store_exp_rng.uniform(0.8, 1.2) for _ in range(store_num)], dtype=np.float64)

    up_weeks = max(2, int(round(week_num * 3 / 5)))
    down_weeks = max(2, week_num - up_weeks + 1)
    trend = np.empty(week_num, dtype=np.float64)
    for idx, week in enumerate(week_values):
        if week <= up_weeks:
            trend[idx] = 1 + ((1 + inflation_rate) ** 3 - 1) * (week - 1) / max(1, up_weeks - 1)
        else:
            trend[idx] = (
                1
                + ((1 + inflation_rate) ** 3 - 1)
                + ((1 - inflation_rate) ** 2 - 1) * (week - up_weeks) / max(1, down_weeks - 1)
            )

    week_of_year = ((week_values - 1) % 52) + 1
    seasonal = np.where(((week_of_year >= 1) & (week_of_year <= 4)) | ((week_of_year >= 49) & (week_of_year <= 52)), 1.1, 1.0)
    week_noise = np.asarray(
        [max(-0.1, random.Random(12345 + int(week)).normalvariate(0, price_noise_std)) for week in week_values],
        dtype=np.float64,
    )
    week_price_scale = trend * seasonal * (1.0 + week_noise)

    total_expenditure_growth = (1 + expenditure_rate) ** (week_num / 52.0) - 1.0
    expenditure_trend = 1 + total_expenditure_growth * (week_values - 1) / max(1, week_num - 1)

    price_matrix = (
        base_price.reshape(1, 1, -1)
        * store_adj.reshape(-1, 1, 1)
        * week_price_scale.reshape(1, -1, 1)
    )
    if item_price_shock_std > 0:
        # Idiosyncratic per-(week, item) multiplicative shock so that relative
        # prices move across goods, creating genuine substitution to recover.
        shock_rng = np.random.default_rng(seed + 777)
        item_week_shock = np.exp(
            shock_rng.normal(0.0, item_price_shock_std, size=(week_num, upc_num))
        )
        price_matrix = price_matrix * item_week_shock.reshape(1, week_num, upc_num)
    price_matrix = price_matrix.reshape(store_num * week_num, upc_num)

    expenditure_matrix = (
        base_expenditure
        * store_expenditure_scale.reshape(-1, 1)
        * expenditure_trend.reshape(1, -1)
    )
    expenditure_vec = expenditure_matrix.reshape(store_num * week_num)

    store_repeat = np.repeat(store_labels, week_num)
    week_tile = np.tile(week_values, store_num)

    return {
        "alpha": alpha,
        "upc_labels": upc_labels,
        "store_labels": store_labels,
        "week_values": week_values,
        "store_week_store": store_repeat,
        "store_week_week": week_tile,
        "price_matrix": price_matrix,
        "expenditure_vec": expenditure_vec,
    }


def build_simulation_records(
    upc_num: int,
    store_num: int,
    week_num: int,
    seed: int,
    utility_type: str,
    sigma: float,
    base_expenditure: float,
    inflation_rate: float,
    expenditure_rate: float,
    price_noise_std: float,
    item_price_shock_std: float = 0.0,
) -> Dict[str, np.ndarray]:
    validate_preference_args(utility_type, sigma)
    panel = generate_price_expenditure_panel(
        upc_num=upc_num,
        store_num=store_num,
        week_num=week_num,
        seed=seed,
        base_expenditure=base_expenditure,
        inflation_rate=inflation_rate,
        expenditure_rate=expenditure_rate,
        price_noise_std=price_noise_std,
        item_price_shock_std=item_price_shock_std,
    )
    demand = marshallian_demand(
        price_matrix=panel["price_matrix"],
        expenditure=panel["expenditure_vec"],
        alpha=panel["alpha"],
        utility_type=utility_type,
        sigma=sigma,
    )
    panel.update(demand)
    panel["utility_type"] = utility_type
    panel["sigma"] = sigma
    return panel
