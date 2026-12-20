import numpy as np


def stationary_distribution(P: np.ndarray, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    P_arr = np.asarray(P, dtype=np.float64)
    n = P_arr.shape[0]
    pi = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        next_pi = pi @ P_arr
        s = np.sum(next_pi)
        if s <= 0:
            break
        next_pi = next_pi / s
        if np.linalg.norm(next_pi - pi, ord=1) < tol:
            pi = next_pi
            break
        pi = next_pi
    return pi


def matrix_metrics(P: np.ndarray, P_hat: np.ndarray, eps: float = 1e-12) -> dict:
    P_arr = np.asarray(P, dtype=np.float64)
    P_hat_arr = np.asarray(P_hat, dtype=np.float64)

    P_safe = np.clip(P_arr, eps, 1.0)
    P_hat_safe = np.clip(P_hat_arr, eps, 1.0)

    kl = float(np.sum(P_safe * np.log(P_safe / P_hat_safe)))
    frobenius = float(np.linalg.norm(P_hat_arr - P_arr, ord="fro"))
    l1 = float(np.sum(np.abs(P_hat_arr - P_arr)))
    row_sum_err = float(np.max(np.abs(np.sum(P_hat_arr, axis=1) - 1.0)))
    min_entry = float(np.min(P_hat_arr))

    pi = stationary_distribution(P_arr)
    pi_hat = stationary_distribution(P_hat_arr)
    tv_pi = float(0.5 * np.sum(np.abs(pi - pi_hat)))

    return {
        "kl_divergence": kl,
        "frobenius_error": frobenius,
        "l1_error": l1,
        "max_row_sum_err": row_sum_err,
        "min_entry": min_entry,
        "tv_stationary": tv_pi,
        "pi_true": pi,
        "pi_hat": pi_hat,
    }

def kl_divergence(P, P_hat, eps: float = 1e-12) -> float:
    import numpy as np
    P_arr = np.asarray(P, dtype=np.float64)
    P_hat_arr = np.asarray(P_hat, dtype=np.float64)
    P_safe = np.clip(P_arr, eps, 1.0)
    P_hat_safe = np.clip(P_hat_arr, eps, 1.0)
    return float(np.sum(P_safe * np.log(P_safe / P_hat_safe)))

def generate_preset_matrix(preset: str, n_states: int, seed: int = 42):
    import numpy as np
    rng = np.random.default_rng(seed)
    n = max(2, int(n_states))
    preset_key = (preset or "Random").strip().lower()

    if preset_key == "sparse":
        P = np.zeros((n, n), dtype=float)
        for i in range(n):
            k = min(2, n)
            idx = rng.choice(n, size=k, replace=False)
            weights = rng.dirichlet(np.ones(k))
            P[i, idx] = weights
        return P

    if preset_key == "metastable":
        P = np.full((n, n), 0.03 / max(1, n - 1), dtype=float)
        mid = n // 2
        for i in range(n):
            cluster = range(0, mid) if i < mid else range(mid, n)
            cluster_list = list(cluster)
            if not cluster_list:
                cluster_list = [i]
            stay = 0.85 if i in cluster_list else 0.10
            P[i, i] = stay
            rem = max(0.0, 1.0 - stay)
            others = [j for j in cluster_list if j != i]
            if others:
                for j in others:
                    P[i, j] += rem * 0.8 / len(others)
                outside = [j for j in range(n) if j not in cluster_list]
                if outside:
                    for j in outside:
                        P[i, j] += rem * 0.2 / len(outside)
                else:
                    P[i, i] += rem * 0.2
            else:
                P[i, i] += rem
        P = np.clip(P, 0.0, None)
        P /= P.sum(axis=1, keepdims=True)
        return P

    if preset_key == "cyclic":
        P = np.full((n, n), 0.05 / max(1, n - 1), dtype=float)
        for i in range(n):
            nxt = (i + 1) % n
            P[i, nxt] += 0.75
            P[i, i] += 0.20
        P = np.clip(P, 0.0, None)
        P /= P.sum(axis=1, keepdims=True)
        return P

    # Default / Random
    raw = rng.dirichlet(np.ones(n), size=n)
    return raw
