from __future__ import annotations


def choose_best_path(valid_paths: list[list[str]], required_actions: list[str]) -> list[str]:
    if not valid_paths:
        return []

    def score(path: list[str]) -> tuple[int, int]:
        coverage = sum(1 for action in required_actions if action in path)
        return (-coverage, len(path))

    return sorted(valid_paths, key=score)[0]
