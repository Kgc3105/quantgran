"""Domain errors. Existing handlers for the standard Python bases still work."""


class QuantGranError(Exception):
    """Base for errors identified by QuantGran itself."""


class InvalidInputError(QuantGranError, ValueError):
    """An invalid option, tensor or workload."""


class CheckpointError(InvalidInputError):
    """Malformed or unsupported checkpoint metadata or data."""


class BudgetError(InvalidInputError):
    """The specified budget cannot accommodate the requested workload."""


class QualityError(InvalidInputError):
    """Measured validation loss exceeded the requested threshold."""


class SessionError(QuantGranError, RuntimeError):
    """An inference handle is closed or already in use."""


class DeviceMemoryError(QuantGranError, MemoryError):
    """The selected device has insufficient free memory for the estimate."""
