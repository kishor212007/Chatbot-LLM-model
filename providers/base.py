import abc
from typing import Any, Dict, List


class BaseProvider(abc.ABC):
    """Common interface for all LLM providers.

    All adapters must implement the methods below. The return types are
    deliberately simple so they can be used directly by AutoGen agents.
    """

    @abc.abstractmethod
    async def list_models(self) -> List[Dict[str, Any]]:
        """Return a list of model dicts with at least ``id``, ``label``, ``provider`` and ``model`` keys.
        ``available`` (bool) is optional – the caller may add it based on env checks.
        """
        raise NotImplementedError

    @abc.abstractmethod
    async def test_connection(self) -> bool:
        """Return ``True`` if the provider's credentials / endpoint are reachable.
        Should **not** raise; any error is caught and interpreted as ``False``.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_client(self, model: str, vision: bool = True) -> Any:
        """Return a client object compatible with AutoGen's ``model_client`` argument.
        For most providers this will be an ``OpenAIChatCompletionClient``-style instance.
        """
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def supports_vision(self) -> bool:
        """Whether the provider can accept images as part of the request payload."""
        raise NotImplementedError
