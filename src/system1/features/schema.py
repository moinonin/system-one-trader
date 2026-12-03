"""Platform feature schema registry (Spec §4.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

FEATURE_VERSION = "1.0.0"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str  # market | context | historical | execution
    dtype: str = "float"
    implemented: bool = True
    description: str = ""
    bounds: tuple[float, float] | None = None


MARKET_FEATURES = [
    FeatureSpec("ret_1", "market", description="1-bar return"),
    FeatureSpec("ret_3", "market", description="3-bar return"),
    FeatureSpec("ret_6", "market", description="6-bar return"),
    FeatureSpec("ret_12", "market", description="12-bar return"),
    FeatureSpec("ret_24", "market", description="24-bar return"),
    FeatureSpec("ema_fast_gap", "market", description="Price vs fast EMA"),
    FeatureSpec("ema_slow_gap", "market", description="Price vs slow EMA"),
    FeatureSpec("ema_trend_spread", "market", description="Fast vs slow EMA spread"),
    FeatureSpec("rsi_14", "market", description="RSI(14)"),
    FeatureSpec("bb_position", "market", description="Position within Bollinger bands"),
    FeatureSpec("bb_width", "market", description="Bollinger band width"),
    FeatureSpec("atr_pct_14", "market", description="ATR(14) as fraction of price"),
    FeatureSpec("realized_vol_12", "market", description="Realised volatility"),
    FeatureSpec("high_low_range", "market", description="High-low range"),
    FeatureSpec("body_to_range", "market", description="Candle body / range"),
    FeatureSpec("upper_wick_ratio", "market", description="Upper wick ratio"),
    FeatureSpec("lower_wick_ratio", "market", description="Lower wick ratio"),
    FeatureSpec("vol_zscore_20", "market", description="Volume z-score(20)"),
    FeatureSpec("vol_ratio_5_20", "market", description="Volume ratio 5/20"),
    FeatureSpec("signed_vol_imbalance", "market", description="Signed volume imbalance"),
    FeatureSpec("regime_trend_efficiency", "market", description="Trend efficiency regime"),
]

CONTEXT_FEATURES = [
    FeatureSpec("timeframe_mins", "context"),
    FeatureSpec("prior_global_win_rate", "historical"),
    FeatureSpec("prior_pair_win_rate", "historical"),
    FeatureSpec("prior_long_win_rate", "historical"),
    FeatureSpec("prior_short_win_rate", "historical"),
    FeatureSpec("prior_avg_profit", "historical"),
    FeatureSpec("prior_profit_factor", "historical"),
    FeatureSpec("prior_recent_drawdown", "historical"),
    FeatureSpec("prior_consecutive_losses", "historical"),
    FeatureSpec("prior_trade_freq_24h", "historical"),
    FeatureSpec("prior_avg_slippage_bps", "execution"),
    FeatureSpec("active_pairlocks", "context"),
]

POSITION_ONLY_FEATURES = [
    FeatureSpec("is_short", "context"),
    FeatureSpec("unrealized_pnl_pct", "context"),
    FeatureSpec("mfe_pct", "context"),
    FeatureSpec("mae_pct", "context"),
    FeatureSpec("mfe_giveback_pct", "context"),
    FeatureSpec("elapsed_minutes", "context"),
    FeatureSpec("elapsed_bars", "context"),
    FeatureSpec("dist_to_stop_pct", "context"),
    FeatureSpec("leverage", "context"),
    FeatureSpec("entry_slippage_bps", "execution"),
    FeatureSpec("partial_fill_ratio", "execution"),
]

# Features named in Spec §4.2 but not yet produced by the calibrated artifact.
PLANNED_FEATURES = [
    FeatureSpec("exchange", "market", dtype="str", implemented=False),
    FeatureSpec("pair", "market", dtype="str", implemented=False),
    FeatureSpec("strategy", "context", dtype="str", implemented=False),
    FeatureSpec("trading_mode", "context", dtype="str", implemented=False),
    FeatureSpec("order_book_imbalance", "market", implemented=False),
    FeatureSpec("funding_rate", "market", implemented=False),
    FeatureSpec("execution_delay_ms", "execution", implemented=False),
    FeatureSpec("estimated_transaction_cost", "execution", implemented=False),
]

ALL_FEATURES: list[FeatureSpec] = (
    MARKET_FEATURES + CONTEXT_FEATURES + POSITION_ONLY_FEATURES + PLANNED_FEATURES
)


@dataclass
class FeatureSchema:
    version: str = FEATURE_VERSION
    entry_features: list[str] = field(
        default_factory=lambda: [f.name for f in MARKET_FEATURES + CONTEXT_FEATURES]
    )
    position_features: list[str] = field(
        default_factory=lambda: [
            f.name for f in MARKET_FEATURES + CONTEXT_FEATURES + POSITION_ONLY_FEATURES
        ]
    )

    def names_for(self, kind: str) -> list[str]:
        return self.entry_features if kind == "entry" else self.position_features

    def implemented(self) -> list[str]:
        return [f.name for f in ALL_FEATURES if f.implemented]

    def planned(self) -> list[str]:
        return [f.name for f in ALL_FEATURES if not f.implemented]

    def assert_version(self, version: str) -> None:
        if version != self.version:
            raise FeatureSchemaMismatch(
                f"feature schema mismatch: model expects {version!r}, "
                f"platform schema is {self.version!r}"
            )


class FeatureSchemaMismatch(ValueError):
    pass


SCHEMA = FeatureSchema()


def feature_report() -> dict[str, object]:
    return {
        "version": SCHEMA.version,
        "entry_features": SCHEMA.entry_features,
        "position_features": SCHEMA.position_features,
        "planned": SCHEMA.planned(),
    }
