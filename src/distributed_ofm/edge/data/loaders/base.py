from abc import ABC, abstractmethod
from collections.abc import Iterable

from distributed_ofm.edge.data.schemas import ObservabilitySample


class DatasetLoader(ABC):
    """
    Dataset-agnostic loader interface.
    """

    @abstractmethod
    def load(self) -> Iterable[ObservabilitySample]:
        pass
