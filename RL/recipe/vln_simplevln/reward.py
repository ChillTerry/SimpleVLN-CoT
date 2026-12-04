"""Terminal success and the fraction of intermediate subgoals verified at a reported switch."""


def compute_trajectory_reward(metrics: dict, progress_coef: float = 0.0) -> float:
    reward = float(metrics.get("success", 0.0))
    count = metrics.get("subgoal_count", 0)
    if count:
        reward += 0.5 * metrics["subgoal_hits"] / count
    if progress_coef:
        reward += progress_coef * float(metrics.get("oracle_success", 0.0))
    return reward
