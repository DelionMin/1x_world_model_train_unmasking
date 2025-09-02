import math
import torch

class CosineMaskScheduler:
    def __init__(self, total_steps: int, min_ratio: float = 0.0, max_ratio: float = 1.0, descending: bool = True):
        """
        Cosine scheduler for mask ratio.

        Args:
            total_steps (int): number of steps in one full cycle
            min_ratio (float): minimum value
            max_ratio (float): maximum value
            descending (bool): if True, starts high -> low (1 -> 0), else low -> high (0 -> 1)
        """
        self.total_steps = total_steps
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.descending = descending

    def __call__(self, step: int) -> float:
        # Normalize step into [0, 1]
        t = step / (self.total_steps - 1)
        # Cosine curve in [0, 1] -> [1, 0]
        ratio = 0.5 * (1 + math.cos(math.pi * t))
        if not self.descending:
            ratio = 1.0 - ratio
        # Scale into [min_ratio, max_ratio]
        return self.min_ratio + (self.max_ratio - self.min_ratio) * ratio
