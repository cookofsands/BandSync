"""Domain errors exposed to the API without leaking implementation details."""


class AnalysisError(RuntimeError):
    """Raised when uploaded audio cannot produce a trustworthy analysis."""
