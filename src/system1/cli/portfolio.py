"""Portfolio CLI commands (Sprint 11)."""
from __future__ import annotations

import json
from decimal import Decimal

import typer

from system1.core.settings import load_settings
from system1.persistence.database import build_database
from system1.persistence.repositories.trade_repository import TradeRepository
from system1.services import RiskService

app = typer.Typer(help="Portfolio operations.")


def _closed_trades() -> list:
    database = build_database()
    database.create_all()
    with database.session() as session:
        return [
            t for t in TradeRepository(session).list_trades() if not t.is_open
        ]


@app.command("status")
def portfolio_status() -> None:
    """Show portfolio status."""
    service = RiskService()
    typer.echo(json.dumps(service.status(), indent=2))


@app.command("equity")
def portfolio_equity() -> None:
    """Show the realised equity curve (one point per closed trade)."""
    settings = load_settings()
    balance = Decimal(str(settings.paper.starting_balance))
    curve = [
        {
            "timestamp": None,
            "balance": str(balance),
            "realized_profit": "0",
        }
    ]
    for trade in sorted(
        _closed_trades(), key=lambda t: t.close_date or t.open_date
    ):
        pnl = trade.realized_profit or Decimal("0")
        balance += pnl
        curve.append(
            {
                "timestamp": (trade.close_date or trade.open_date).isoformat(),
                "trade_id": trade.id,
                "symbol": trade.symbol,
                "realized_profit": str(pnl),
                "balance": str(balance),
            }
        )
    typer.echo(json.dumps({"starting_balance": str(settings.paper.starting_balance), "equity": curve}, indent=2))


@app.command("exposure")
def portfolio_exposure() -> None:
    """Show current exposure by symbol."""
    risk = RiskService()
    snapshot = risk.snapshot()
    database = build_database()
    with database.session() as session:
        open_trades = TradeRepository(session).get_open()
    marks = snapshot["marks"]
    positions = []
    total = Decimal("0")
    for trade in open_trades:
        mark = marks.get(trade.symbol, trade.entry_price)
        notional = mark * trade.quantity
        total += notional
        positions.append(
            {
                "trade_id": trade.id,
                "symbol": trade.symbol,
                "side": trade.side,
                "quantity": str(trade.quantity),
                "entry_price": str(trade.entry_price),
                "mark_price": str(mark),
                "notional": str(notional),
                "leverage": str(trade.leverage),
            }
        )
    typer.echo(
        json.dumps(
            {
                "exposure": str(total),
                "positions": positions,
                "count": len(positions),
            },
            indent=2,
        )
    )


@app.command("performance")
def portfolio_performance() -> None:
    """Show realised performance metrics."""
    settings = load_settings()
    trades = _closed_trades()
    pnls = [float(t.realized_profit or 0.0) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    starting = float(settings.paper.starting_balance)
    net = sum(pnls)

    peak = starting
    running = starting
    max_dd = 0.0
    for pnl in pnls:
        running += pnl
        peak = max(peak, running)
        if peak > 0:
            max_dd = max(max_dd, (peak - running) / peak)

    sharpe = 0.0
    if len(pnls) > 1:
        import statistics

        sharpe = statistics.mean(pnls) / (statistics.stdev(pnls) + 1e-9)

    typer.echo(
        json.dumps(
            {
                "total_trades": len(trades),
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": len(wins) / len(trades) if trades else 0.0,
                "gross_profit": gross_win,
                "gross_loss": gross_loss,
                "profit_factor": gross_win / gross_loss if gross_loss > 0 else 0.0,
                "net_profit": net,
                "return_pct": (net / starting * 100.0) if starting else 0.0,
                "avg_trade": net / len(trades) if trades else 0.0,
                "avg_win": gross_win / len(wins) if wins else 0.0,
                "avg_loss": -gross_loss / len(losses) if losses else 0.0,
                "max_drawdown_pct": max_dd * 100.0,
                "sharpe": sharpe,
            },
            indent=2,
        )
    )
