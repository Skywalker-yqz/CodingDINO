"""Errors crossing the model / infrastructure boundary."""


class ProtocolError(ValueError):
    """A model action does not conform to the tool contract."""


class InfrastructureError(RuntimeError):
    """A service or storage failure; must never become a model score."""


class InterruptedAction(InfrastructureError):
    """An action was dispatched but its durable receipt is missing."""


class ContextBudgetExceeded(RuntimeError):
    """A provider stopped before requesting tokens beyond its context budget."""
