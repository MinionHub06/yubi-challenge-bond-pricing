"""Domain error hierarchy.

Every failure the engine *expects* (bad term sheet, impossible quote, matured bond)
raises a subclass of :class:`BondEngineError`. The batch engine converts these into
per-row ``ERROR`` results so that one bad instrument never aborts a portfolio run.
Anything else that escapes is a genuine bug and is allowed to surface.
"""


class BondEngineError(Exception):
    """Base class for all expected, row-level failures."""


class TermSheetError(BondEngineError):
    """The bond definition is internally inconsistent or unsupported."""


class ScheduleError(BondEngineError):
    """A coupon schedule cannot be generated from the term sheet."""


class SettlementError(BondEngineError):
    """The settlement date is outside the bond's life (pre-issue or matured)."""


class QuoteError(BondEngineError):
    """A market quote is malformed or implies a value outside the supported domain."""


class ConvergenceError(BondEngineError):
    """A root-finder failed to meet tolerance (should be unreachable: solvers are bracketed)."""


class MarketDataError(BondEngineError):
    """Curves, calendars or other market data are missing or malformed."""


class AllotmentError(BondEngineError):
    """Book-building inputs are invalid."""
