"""Classification scores shared by frozen-encoder probes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbeScore:
    """Unweighted classification accuracy and its underlying counts."""

    correct: int
    count: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.count
