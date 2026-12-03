"""Market data infrastructure (Spec §8)."""
from system1.market_data.candles import CandleInspection, CandleService
from system1.market_data.downloader import (
    DownloadMetadata,
    HistoricalDownloader,
    download_and_store,
    parse_timestamp,
)
from system1.market_data.resampling import resample_monthly, resample_ohlcv
from system1.market_data.storage import (
    CandleStore,
    ParquetCandleStore,
    SqliteCandleStore,
    build_store,
)
from system1.market_data.timeframes import (
    TIMEFRAMES,
    TimeframeSpec,
    align_timestamp,
    bucket_end,
    get_timeframe,
    is_aligned,
    parse_timeframe,
    timeframe_to_ms,
)
from system1.market_data.validation import ValidationReport, detect_gaps, validate_ohlcv

__all__ = [
    "CandleInspection",
    "CandleService",
    "CandleStore",
    "DownloadMetadata",
    "HistoricalDownloader",
    "ParquetCandleStore",
    "SqliteCandleStore",
    "TIMEFRAMES",
    "TimeframeSpec",
    "ValidationReport",
    "align_timestamp",
    "bucket_end",
    "build_store",
    "detect_gaps",
    "download_and_store",
    "get_timeframe",
    "is_aligned",
    "parse_timeframe",
    "parse_timestamp",
    "resample_monthly",
    "resample_ohlcv",
    "timeframe_to_ms",
    "validate_ohlcv",
]
