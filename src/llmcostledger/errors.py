"""Exception hierarchy for llmcostledger."""


class CostLedgerError(Exception):
    """Base class for all llmcostledger errors."""


class CanonicalizationError(CostLedgerError):
    """Raised when a value cannot be encoded to canonical JSON (NaN/Inf, depth, type)."""


class SchemaValidationError(CostLedgerError):
    """Raised when a source record fails schema validation."""


class EntrySkipped(SchemaValidationError):
    """Raised when a source entry is a known non-model record to skip.

    Routing sentinels and schema documentation entries are not corrupt data:
    parsers catch this, record the skip with its reason, and continue.
    """


class BoundedIOError(CostLedgerError):
    """Raised when a read or HTTP response exceeds the declared byte cap."""


class SubprocessTimeoutError(CostLedgerError):
    """Raised when a bounded subprocess exceeds its timeout."""


class QuarantineTrippedError(CostLedgerError):
    """Raised when a sync run trips anomaly quarantine thresholds."""


class AnchorSanityError(CostLedgerError):
    """Raised when a historical anchor commit fails sanity checks."""


class PricingError(CostLedgerError):
    """Raised when a cost calculation receives an invalid or missing price."""


class VramError(CostLedgerError):
    """Raised when a VRAM estimate receives an invalid model or architecture."""


class BreakEvenError(CostLedgerError):
    """Raised when a break-even calculation has no defined solution."""


class BackfillError(CostLedgerError):
    """Raised when the historical backfill miner cannot honour its bounds."""


class QuarantineConfigError(CostLedgerError):
    """Raised when quarantine thresholds or observed values are invalid."""


class SyncError(CostLedgerError):
    """Raised when a dual-source sync run cannot build or read a snapshot."""


class DiffError(CostLedgerError):
    """Raised when two snapshots cannot be compared."""


class DriftBridgeError(CostLedgerError):
    """Raised when the public Hugging Face drift feed cannot be fetched or parsed."""


class BadgeError(CostLedgerError):
    """Raised when an SVG badge cannot be rendered from its inputs."""


class SimulatorQueryError(CostLedgerError):
    """Raised when simulator query parameters are invalid for the published site."""


class SiteBuildError(CostLedgerError):
    """Raised when the static site cannot be rendered or written safely."""


class SdkError(CostLedgerError):
    """Raised when the SDK cannot load a snapshot, resolve a model or sync live data."""


class ExportError(CostLedgerError):
    """Raised when a dataset export cannot encode, bound or write its files."""
