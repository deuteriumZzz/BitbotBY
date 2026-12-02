"""
Слой определения размера позиции и исполнения ордеров.

Вынесен из TradingBot._execute_top_rec чтобы отделить задачу «сколько
купить/продать и разместить ордер» от оркестрации.

Стек сайзинга (применяется по порядку):
  1. CVaR-оптимальная alloc_fraction от PortfolioOptimizer (задаётся upstream).
  2. Half-Kelly cap при ≥10 живых сделках.
  3. Консервативный RISK_PER_TRADE cap при <10 живых сделках.
  4. Поправка на рыночный импакт Almgren-Chriss.
  5. Масштабирование при просадке от пика (УЛУЧШЕНИЕ 6).
  6. Округление до лота биржи через api.round_quantity.

УЛУЧШЕНИЕ 4: фильтр по времени суток (TRADING_HOURS UTC).
УЛУЧШЕНИЕ 5: фильтр по ликвидности (спред и 24h объём).
УЛУЧШЕНИЕ 6: уменьшение размера позиции при просадке от пика баланса.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import pandas as pd

from bitbot.config.constants import KELLY_MIN_TRADES, TRADE_HISTORY_LOOKBACK
from bitbot.config.runtime import (
    active_market_type,
    active_profile,
    confirm_policy,
)
from bitbot.config.settings import Config
from bitbot.domain.order_states import Placed
from bitbot.domain.types import PositionRecord, is_trusted
from bitbot.market.market_impact import estimate_from_df as _ac_impact
from bitbot.risk.stress import margin, portfolio_stress

if TYPE_CHECKING:
    from bitbot.adapters.exchange.bybit import BybitAPI
    from bitbot.adapters.telegram.notifier import TelegramNotifier
    from bitbot.market.correlation_filter import CorrelationFilter
    from bitbot.risk.manager import RiskManager
    from bitbot.risk.portfolio_optimizer import PortfolioOptimizer
    from bitbot.storage.trade_history import TradeHistory

logger = logging.getLogger(__name__)


_REGIME_MULT = {"uptrend": 1.0, "sideways": 0.7, "downtrend": 0.5}


def _calc_dynamic_leverage(
    top: Dict[str, Any],
    entry: float,
    balance: float = 0.0,
    peak_balance: float = 0.0,
    runtime_config: "Any | None" = None,
) -> int:
    """
    Вычисляет плечо в зависимости от выбранного режима (LEVERAGE_MODE):

    fixed      — фиксированное Config.LEVERAGE на все монеты
    volatility — target_risk / (ATR / price)  [Вариант 2]
    full       — volatility × regime_mult × drawdown_mult  [Вариант 3]
    """
    try:
        lev_min = int(getattr(Config, "LEVERAGE_MIN", 1))
        lev_max = int(getattr(Config, "LEVERAGE_MAX", 5))
        fallback = max(lev_min, min(lev_max, int(getattr(Config, "LEVERAGE", 3))))

        # Режим: из RuntimeConfig (Telegram) или из настроек
        mode = "volatility"
        target_risk = float(getattr(Config, "LEVERAGE_TARGET_RISK", 0.01))
        if runtime_config is not None:
            try:
                mode = runtime_config.get_leverage_mode()
                target_risk = runtime_config.get_leverage_target_risk()
            except Exception:
                pass
        else:
            mode = getattr(Config, "LEVERAGE_MODE", "volatility")

        if mode == "fixed":
            return fallback

        atr = float(top.get("atr", 0.0))
        price = entry if entry > 0 else float(top.get("price", 0.0))
        if atr <= 0 or price <= 0:
            return fallback

        atr_pct = atr / price
        base_lev = target_risk / atr_pct

        if mode == "full":
            # Режим рынка из индикаторов снэпшота
            trend = top.get("indicators", {}).get("trend", "sideways")
            regime_mult = _REGIME_MULT.get(trend, 0.7)

            # Просадка относительно пика баланса
            if peak_balance > 0 and balance > 0 and peak_balance > balance:
                dd_pct = (peak_balance - balance) / peak_balance
                try:
                    lev_dd = (
                        runtime_config.get_leverage_dd_threshold()
                        if runtime_config is not None
                        else float(getattr(Config, "LEVERAGE_DD_THRESHOLD", 0.15))
                    )
                except Exception:
                    lev_dd = float(getattr(Config, "LEVERAGE_DD_THRESHOLD", 0.15))
                drawdown_mult = max(0.3, 1.0 - dd_pct / max(lev_dd, 0.01))
            else:
                drawdown_mult = 1.0

            base_lev = base_lev * regime_mult * drawdown_mult

        lev = int(max(lev_min, min(lev_max, round(base_lev))))
        logger.debug(
            "Leverage [%s] %s: ATR=%.2f%% → %dx",
            mode,
            top.get("symbol", "?"),
            atr_pct * 100,
            lev,
        )
        return lev
    except Exception:
        return max(1, int(getattr(Config, "LEVERAGE", 3)))


class OrderExecutor:
    """Определяет размер позиции и размещает рыночный ордер для топ-рекомендации."""

    def __init__(
        self,
        api: "BybitAPI",
        trade_history: "TradeHistory",
        telegram: "TelegramNotifier",
        risk_manager: "RiskManager",
        portfolio_optimizer: "PortfolioOptimizer",
        corr_filter: "CorrelationFilter",
        get_monitored: Callable[[], Dict[str, PositionRecord]],
        get_lock: Callable[[], asyncio.Lock],
        get_paper_balance: Callable[[], float],
        set_paper_balance: Callable[[float], None],
        set_last_trade_at: Callable[[float], None],
        get_current_regime: Callable[[], str],
        runtime_config: "Any | None" = None,
        on_position_opened: "Callable[[str, PositionRecord], None] | None" = None,
        emit: "Callable[[str, Dict[str, Any]], None] | None" = None,
    ) -> None:
        self._api = api
        self._trade_history = trade_history
        self._telegram = telegram
        self._risk_manager = risk_manager
        self._portfolio_optimizer = portfolio_optimizer
        self._corr_filter = corr_filter
        self._runtime_config = runtime_config
        self._on_position_opened = on_position_opened
        self._emit = emit
        # Getters instead of direct references so that tests or runtime code that
        # replace bot._monitored (e.g. bot._monitored = {}) don't leave the executor
        # holding a stale reference to the old dict object.
        self._get_monitored = get_monitored
        self._get_lock = get_lock
        self._get_paper_balance = get_paper_balance
        self._set_paper_balance = set_paper_balance
        self._set_last_trade_at = set_last_trade_at
        self._get_current_regime = get_current_regime
        # УЛУЧШЕНИЕ 6: отслеживание пика баланса для масштабирования при просадке
        self._peak_balance: float = 0.0
        # Почему не открыли — для сделок по доверенным каналам (trusted_trader).
        self.last_reject: Dict[str, str] = {}
        # Не закроет ли сделку сразу же правило выхода (ставит бот).
        self.entry_conflict: "Callable[[str, str], str] | None" = None
        # Мета-модель, прошедшая проверку (ставит бот); None — ещё не готова.
        self.meta_gate: Any = None
        self.last_meta: Dict[str, Dict[str, Any]] = {}

    def _live(self, getter: str, default: Any) -> Any:
        """Значение, выбранное в приложении, а не то, с которым бот запустился.

        Раньше объём считался по Config.RISK_PER_TRADE: ползунок, кнопки и пресеты
        риска сохранялись, но на размер сделки не влияли.
        """
        rc = getattr(self, "_runtime_config", None)
        try:
            value = getattr(rc, getter)()
        except Exception:
            return default
        return value if isinstance(value, (bool, int, float, str)) else default

    def _is_excluded(self, sym: str) -> bool:
        """«Исключить» значит «никогда»: и для сделок по постам каналов, мимо скана."""
        try:
            listed = self._runtime_config.get_excluded_symbols()  # type: ignore[union-attr]
        except Exception:
            return False
        return isinstance(listed, (set, frozenset)) and sym in listed

    def _hot(self, key: str, default: float) -> float:
        """Переключатель из приложения, который меняется без перезапуска."""
        try:
            value = self._runtime_config.hot(key)  # type: ignore[union-attr]
        except Exception:
            return default
        return float(value) if isinstance(value, (bool, int, float)) else default

    def _capital_share(self) -> float:
        """Какой долей счёта бот распоряжается: в Live можно начать с малой."""
        if Config.PAPER_TRADING:
            return 1.0
        return min(max(self._hot("LIVE_CAPITAL_SHARE", 1.0), 0.0), 1.0)

    @staticmethod
    def _sac_size(top: Dict[str, Any]) -> float:
        """Нейросеть решает и размер: «держать 60%» — сделка в 0.6 обычной."""
        size = float(top.get("sac_size") or 1.0)
        return min(max(size, 0.0), 1.0)

    def _meta_verdict(self, sym: str, top: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Шанс сделки по истории похожих решений; None — мета-модель не готова."""
        self.last_meta.pop(sym, None)
        gate = self.meta_gate
        if gate is None or not gate.usable:
            return None
        try:
            self.last_meta[sym] = gate.check(top)
        except Exception as exc:  # наблюдение не должно ломать вход
            logger.warning("Meta gate failed for %s: %s", sym, exc)
        return self.last_meta.get(sym)

    def _stress_after(
        self, sym: str, side: str, quantity: float, entry: float, balance: float
    ) -> Tuple[float, float]:
        """Худший убыток портфеля при BTC ±20%: (сейчас, вместе с новой сделкой), доли."""
        held = {
            s: dict(p)
            for s, p in self._get_monitored().items()
            if s != sym and p is not None
        }
        equity = balance + margin(held)
        new = {**held, sym: {"side": side, "qty": quantity, "entry": entry}}
        ret = self._corr_filter.returns
        return (
            portfolio_stress(held, equity, ret)["loss_pct"],
            portfolio_stress(new, equity, ret)["loss_pct"],
        )

    def _stage(self, sym: str, stage: str, reason: str = "") -> None:
        """Событие радара для приложения: этап «Проверки» и причина отказа."""
        if stage == "rejected":
            self.last_reject[sym] = reason
        if self._emit is None:
            return
        data: Dict[str, Any] = {"symbol": sym, "stage": stage}
        if reason:
            data["reason"] = reason
        try:
            self._emit("radar.stage", data)
        except Exception as e:
            logger.debug("radar.stage not published: %s", e)

    async def execute(
        self,
        top: Dict[str, Any],
        market_data: Dict[str, pd.DataFrame],
        balance: float,
    ) -> None:
        """
        Определяет размер позиции и размещает рыночный ордер для рекомендации.

        :param top: Рекомендация с ключами symbol, action, entry, stop_loss,
            take_profit.
        :param market_data: Словарь {symbol: DataFrame} для расчёта импакта.
        :param balance: Текущий баланс USDT.
        """
        # Resolve current dict/lock at call time so reassignments (e.g. in tests:
        # bot._monitored = {...}) are always visible.
        monitored = self._get_monitored()
        lock = self._get_lock()

        sym = top.get("symbol", Config.SYMBOL)
        action = top.get("action")
        if action not in ("buy", "sell"):
            return
        # Пост доверенного Telegram-канала (backend/bitbot/execution/trusted_trader.py): мимо
        # часов торговли, корреляции, kill-switch, лимита нагрузки, подтверждения
        # и Kelly — свои слоты и объём. Ликвидность, спред и проверка SL/TP —
        # как у всех.
        trusted = bool(top.get("trusted"))

        _rc = getattr(self, "_runtime_config", None)
        _market_type = _rc.get_market_type() if _rc is not None else Config.MARKET_TYPE
        if _market_type == "spot" and action == "sell":
            # execute() открывает только НОВЫЕ позиции (закрытие — отдельно через
            # position_monitor.py), поэтому sell здесь всегда означает попытку
            # входа, а не закрытия уже купленного лонга. На споте без маржи
            # шорта не существует — игнорируем сигнал вместо ошибочного входа.
            logger.debug("Spot mode: sell-as-entry ignored for %s (no shorting)", sym)
            return
        self._stage(sym, "guards")
        if self._is_excluded(sym):
            logger.info("%s is in the owner's exclude list, skipping", sym)
            self._stage(sym, "rejected", "монета в вашем списке исключённых")
            return
        self._api.sync_market_type()

        # УЛУЧШЕНИЕ 4: фильтр по времени суток (UTC)
        _rc = getattr(self, "_runtime_config", None)
        _trading_hours = (
            _rc.get_trading_hours() if _rc is not None else Config.TRADING_HOURS
        )
        if _trading_hours and not trusted:
            if _rc is not None:
                if not _rc.is_trading_time():
                    logger.info(
                        "Outside trading hours (%s UTC), skipping %s",
                        _trading_hours,
                        sym,
                    )
                    self._stage(sym, "rejected", "вне торговых часов")
                    return
            else:
                hour = datetime.datetime.utcnow().hour
                try:
                    start_h, end_h = map(int, _trading_hours.split("-"))
                    in_hours = (
                        (start_h <= hour < end_h)
                        if start_h < end_h
                        else (hour >= start_h or hour < end_h)
                    )
                    if not in_hours:
                        logger.info(
                            "Outside trading hours (%s UTC), skipping %s",
                            _trading_hours,
                            sym,
                        )
                        self._stage(sym, "rejected", "вне торговых часов")
                        return
                except ValueError:
                    pass

        # Guard: max positions and duplicate — reserve the slot immediately under
        # lock so a second concurrent cycle can't open the same symbol while
        # Telegram confirmation is being awaited (up to TELEGRAM_CONFIRM_TIMEOUT s).
        async with lock:
            if trusted:
                _max = int(top.get("max_slots") or 1)
            else:
                _max = (
                    self._runtime_config.get_max_positions()
                    if self._runtime_config is not None
                    else Config.MAX_POSITIONS
                )
            # У сделок по каналам свои слоты: обычные их не занимают и наоборот.
            taken = sum(1 for p in monitored.values() if is_trusted(p) == trusted)
            if taken >= _max:
                logger.warning(
                    "Max positions (%d) reached, skipping %s",
                    _max,
                    sym,
                )
                self._stage(
                    sym,
                    "rejected",
                    "слоты для каналов заняты" if trusted else "все слоты заняты",
                )
                return
            if sym in monitored:
                logger.info("%s already monitored, skipping duplicate", sym)
                self._stage(sym, "rejected", "по монете уже есть позиция")
                return
            # Placeholder: claim the slot before releasing lock.
            # Cleared in the finally-block if anything goes wrong before
            # the real PositionRecord is written.
            monitored[sym] = None  # type: ignore[assignment]
            open_syms = [s for s in monitored if s != sym]

        _grc = getattr(self, "_runtime_config", None)
        guards_off = trusted or (_grc is not None and _grc.paper_guards_off() is True)
        position_opened = False
        try:
            # Correlation guard: block positions too correlated with existing ones.
            if (
                not guards_off
                and Config.MAX_CORRELATION > 0
                and not self._corr_filter.is_allowed(sym, open_syms)
            ):
                max_corr = self._corr_filter.max_correlation(sym, open_syms)
                logger.warning(
                    "Skipping %s: correlation %.2f >= MAX_CORRELATION %.2f",
                    sym,
                    max_corr,
                    Config.MAX_CORRELATION,
                )
                self._stage(sym, "rejected", "сильная корреляция с открытой позицией")
                return

            strategy = top.get("strategy", Config.DEFAULT_STRATEGY)
            from bitbot.storage.trade_history import get_backtest_stats  # noqa: PLC0415

            bt = get_backtest_stats(strategy)
            live_wr = await self._trade_history.get_win_rate(
                strategy, lookback=TRADE_HISTORY_LOOKBACK, market_type=_market_type
            )
            live_n = await self._trade_history.get_trade_count(
                strategy, lookback=TRADE_HISTORY_LOOKBACK, market_type=_market_type
            )
            live_ev = await self._trade_history.get_expected_value(
                strategy, lookback=TRADE_HISTORY_LOOKBACK, market_type=_market_type
            )

            if (
                not guards_off
                and Config.LIVE_ALPHA_KILL_ENABLED
                and live_n >= Config.LIVE_ALPHA_KILL_MIN_TRADES
                and live_ev <= Config.LIVE_ALPHA_KILL_EV_THRESHOLD
            ):
                logger.warning(
                    "Kill-switch: %s live EV %.3f%% over last %d trades <= "
                    "threshold %.3f%% (market_type=%s) — blocking new entries "
                    "until manual review",
                    strategy,
                    live_ev,
                    live_n,
                    Config.LIVE_ALPHA_KILL_EV_THRESHOLD,
                    _market_type,
                )
                self._stage(
                    sym, "rejected", "стратегия отключена: последние сделки в минусе"
                )
                return

            # Сделки по каналам правила выхода не закрывают — их не касается и вход.
            if self.entry_conflict is not None and not trusted:
                conflict = self.entry_conflict(sym, action)
                if conflict:
                    self._stage(sym, "rejected", conflict)
                    return

            meta = None if trusted else self._meta_verdict(sym, top)
            if (
                meta is not None
                and not meta["allow"]
                and not guards_off
                and self._hot("META_GATE", 0.0)
            ):
                self._stage(
                    sym,
                    "rejected",
                    f"похожие сделки окупаются редко: шанс {meta['p']:.0%}, "
                    f"нужно {meta['need']:.0%}",
                )
                return

            _rc = getattr(self, "_runtime_config", None)
            _auto_exec = (
                _rc.get_auto_execute() if _rc is not None else Config.AUTO_EXECUTE
            )
            if _auto_exec or Config.PAPER_TRADING or trusted:
                # Paper режим и AUTO_EXECUTE=true → без диалога, исполняем сразу
                confirmed = True
            else:
                # Время на решение (10–120 с) и что делать без ответа.
                _timeout, _on_timeout = (
                    (_rc.get_confirm_timeout(), _rc.get_confirm_on_timeout())
                    if _rc is not None
                    else confirm_policy(
                        Config.TELEGRAM_CONFIRM_TIMEOUT,
                        getattr(Config, "CONFIRM_ON_TIMEOUT", "execute"),
                    )
                )
                confirmed = await self._telegram.ask_confirm(
                    top,
                    live_win_rate=live_wr,
                    live_trades=live_n,
                    live_ev=live_ev,
                    bt_win_rate=bt["win_rate"],
                    bt_trades=bt["total_trades"],
                    bt_ev=bt["ev"],
                    timeout=_timeout,
                    auto_execute=_on_timeout == "execute",
                )
            if not confirmed:
                logger.info("Trade rejected via Telegram: %s", sym)
                self._stage(sym, "rejected", "сделку отклонили")
                return

            entry = top.get("entry", 0.0)
            if not entry:
                return
            # Цена в момент решения — до поправки на импакт; для метрик исполнения.
            signal_price = float(entry)

            # УЛУЧШЕНИЕ 5: фильтр по ликвидности (спред + объём)
            if not await self._check_liquidity(sym, entry):
                self._stage(sym, "rejected", "мало ликвидности или широкий спред")
                return

            sl_price = top.get("stop_loss", 0.0)
            tp_price = top.get("take_profit", 0.0)

            # Валидируем каждый уровень независимо — инвертированный SL опасен
            # даже при отсутствии TP, и наоборот.
            if action == "buy":
                if sl_price and sl_price >= entry:
                    logger.error(
                        "Invalid SL for buy %s: entry=%.4f sl=%.4f — skipping",
                        sym,
                        entry,
                        sl_price,
                    )
                    self._stage(sym, "rejected", "неверный стоп-лосс")
                    return
                if tp_price and tp_price <= entry:
                    logger.error(
                        "Invalid TP for buy %s: entry=%.4f tp=%.4f — skipping",
                        sym,
                        entry,
                        tp_price,
                    )
                    self._stage(sym, "rejected", "неверный тейк-профит")
                    return
            elif action == "sell":
                if sl_price and sl_price <= entry:
                    logger.error(
                        "Invalid SL for sell %s: entry=%.4f sl=%.4f — skipping",
                        sym,
                        entry,
                        sl_price,
                    )
                    self._stage(sym, "rejected", "неверный стоп-лосс")
                    return
                if tp_price and tp_price >= entry:
                    logger.error(
                        "Invalid TP for sell %s: entry=%.4f tp=%.4f — skipping",
                        sym,
                        entry,
                        tp_price,
                    )
                    self._stage(sym, "rejected", "неверный тейк-профит")
                    return

            share = self._capital_share()
            if trusted:
                quantity = float(top["quantity"]) * share  # свой риск на сделку
            else:
                quantity = self._size_position(
                    top, balance * share, live_wr, live_n, entry
                )
                quantity *= self._sac_size(top)
                # УЛУЧШЕНИЕ 6: масштабирование при просадке от пика баланса
                scale = self._drawdown_scale(balance)
                if scale < 1.0:
                    quantity *= scale

            # Portfolio-wide exposure cap: совокупная notional-экспозиция всех
            # открытых позиций (включая эту) не должна превышать
            # MAX_PORTFOLIO_EXPOSURE x balance. Half-Kelly cap (20%) и
            # MAX_CORRELATION действуют на сделку/пару, а не на портфель
            # целиком — при MAX_POSITIONS одновременных позициях и leverage
            # это может дать многократный excess-exposure без этого чека.
            if not guards_off and Config.MAX_PORTFOLIO_EXPOSURE > 0:
                current_notional = sum(
                    float(p.get("qty") or 0) * float(p.get("entry") or 0)
                    for s, p in monitored.items()
                    if s != sym and p is not None
                )
                proposed_notional = quantity * entry
                headroom = (
                    Config.MAX_PORTFOLIO_EXPOSURE * balance * share - current_notional
                )
                if headroom <= 0:
                    logger.warning(
                        "Portfolio exposure cap reached (%.2fx balance, current="
                        "%.2f) — skipping %s",
                        Config.MAX_PORTFOLIO_EXPOSURE,
                        current_notional,
                        sym,
                    )
                    self._stage(sym, "rejected", "достигнут лимит нагрузки портфеля")
                    return
                if proposed_notional > headroom:
                    scaled_qty = headroom / entry
                    logger.info(
                        "Scaling %s down %.6f -> %.6f to respect "
                        "MAX_PORTFOLIO_EXPOSURE=%.2fx (current=%.2f headroom=%.2f)",
                        sym,
                        quantity,
                        scaled_qty,
                        Config.MAX_PORTFOLIO_EXPOSURE,
                        current_notional,
                        headroom,
                    )
                    quantity = scaled_qty

            stress_limit = self._hot("STRESS_LIMIT", 0.0)
            if stress_limit > 0 and not guards_off:
                now_pct, after_pct = self._stress_after(
                    sym, action, quantity, entry, balance
                )
                # Сделка, которая уменьшает убыток при обвале, проходит всегда.
                if after_pct > stress_limit and after_pct > now_pct:
                    self._stage(
                        sym,
                        "rejected",
                        f"при обвале рынка счёт потерял бы {after_pct:.0%}, "
                        f"предел {stress_limit:.0%}",
                    )
                    return

            # Almgren-Chriss market impact: shift effective entry price for large
            # orders relative to ADV.
            df = market_data.get(sym)
            if df is None:
                logger.debug(
                    "No market data for %s — skipping Almgren-Chriss adjustment",
                    sym,
                )
            elif not df.empty:
                impact = _ac_impact(
                    df,
                    quantity * entry,
                    self._live("get_timeframe", Config.TIMEFRAME),
                )
                entry = (
                    entry * (1.0 + impact)
                    if action == "buy"
                    else entry * (1.0 - impact)
                )

            # После Almgren-Chriss entry мог сдвинуться достаточно, чтобы
            # инвалидировать SL/TP которые прошли валидацию до поправки.
            if action == "buy":
                if sl_price and sl_price >= entry:
                    logger.error(
                        "Post-impact SL invalid for buy %s: adj_entry=%.4f sl=%.4f"
                        " — skipping",
                        sym,
                        entry,
                        sl_price,
                    )
                    self._stage(
                        sym,
                        "rejected",
                        "неверный стоп-лосс после поправки на проскальзывание",
                    )
                    return
                if tp_price and tp_price <= entry:
                    logger.error(
                        "Post-impact TP invalid for buy %s: adj_entry=%.4f tp=%.4f"
                        " — skipping",
                        sym,
                        entry,
                        tp_price,
                    )
                    self._stage(
                        sym,
                        "rejected",
                        "неверный тейк-профит после поправки на проскальзывание",
                    )
                    return
            elif action == "sell":
                if sl_price and sl_price <= entry:
                    logger.error(
                        "Post-impact SL invalid for sell %s: adj_entry=%.4f sl=%.4f"
                        " — skipping",
                        sym,
                        entry,
                        sl_price,
                    )
                    self._stage(
                        sym,
                        "rejected",
                        "неверный стоп-лосс после поправки на проскальзывание",
                    )
                    return
                if tp_price and tp_price >= entry:
                    logger.error(
                        "Post-impact TP invalid for sell %s: adj_entry=%.4f tp=%.4f"
                        " — skipping",
                        sym,
                        entry,
                        tp_price,
                    )
                    self._stage(
                        sym,
                        "rejected",
                        "неверный тейк-профит после поправки на проскальзывание",
                    )
                    return

            quantity = self._api.round_quantity(sym, quantity)
            if quantity <= 0:
                self._stage(sym, "rejected", "объём после округления равен нулю")
                return

            # Default commission — used in paper trading and as fallback when the
            # exchange response doesn't include fee info.
            commission = quantity * entry * Config.COMMISSION_RATE
            exchange_sl_id: Optional[str] = None
            exchange_tp_id: Optional[str] = None

            # Volatility-targeted leverage: target_risk / (ATR / price)
            # Falls back to Config.LEVERAGE when ATR is unavailable
            dynamic_lev = _calc_dynamic_leverage(
                top,
                entry,
                balance=balance,
                peak_balance=self._peak_balance,
                runtime_config=self._runtime_config,
            )

            order_sent_at = time.time()
            fill_price = float(entry)  # до ответа биржи — цена сигнала
            order_filled_at = order_sent_at
            # Плечо позиции: на споте его нет. Записывается в позицию — по нему
            # PortfolioManager при закрытии возвращает залог.
            pos_lev = 1 if _market_type == "spot" else max(1, dynamic_lev)

            if _market_type != "spot":
                try:
                    lev_ok = await self._api.set_leverage(sym, dynamic_lev)
                except Exception as _lev_err:
                    logger.warning("set_leverage failed for %s: %s", sym, _lev_err)
                    lev_ok = False
                if lev_ok is False:
                    # Плечо на бирже не то, что посчитал риск — не входим вслепую.
                    self._stage(sym, "rejected", "не удалось выставить плечо")
                    return
            outcome = await self._api.create_order(sym, "market", action, quantity)
            if not isinstance(outcome, Placed):
                # Unknown: сверка по clientOrderId найдёт ордер, если он прошёл.
                logger.error("Order creation failed for %s: %s", sym, outcome)
                return
            order = outcome.order
            order_filled_at = time.time()
            # Реальная цена исполнения, если биржа её вернула.
            fill_price = float(order.get("average") or order.get("price") or fill_price)
            # Use actual exchange fee when available — varies by user tier
            # (VIP discounts) and order type (maker < taker).
            fee_cost = float((order.get("fee") or {}).get("cost") or 0)
            if fee_cost > 0:
                commission = fee_cost
            close_side = "sell" if action == "buy" else "buy"
            exchange_sl_id, exchange_tp_id = await self._api.place_exchange_sl_tp(
                sym, close_side, quantity, sl_price, tp_price
            )
            if Config.PAPER_TRADING:
                # Баланс paper ведёт PortfolioManager (биржа-симулятор его не знает):
                # залог блокируем после того, как ордер принят.
                bal = self._get_paper_balance()
                if action == "buy" or _market_type != "spot":
                    # LONG и LINEAR SHORT — как на бирже: блокируем залог
                    # (сумма / плечо); на споте плеча нет — вся сумма.
                    margin = quantity * entry / pos_lev
                    self._set_paper_balance(bal - margin - commission)
                else:
                    # SPOT продажа: получаем деньги (закрытие лонга)
                    self._set_paper_balance(bal + quantity * entry - commission)

            try:
                trade_id = await self._trade_history.record_open(
                    symbol=sym,
                    strategy=strategy,
                    action=action,
                    entry_price=entry,
                    quantity=quantity,
                    confidence=top.get("confidence", 0.0),
                    commission=commission,
                    context_flags=top.get("context_flags", ""),
                    reasoning=str(top.get("reasoning") or ""),
                    signal_price=signal_price,
                    fill_price=fill_price,
                    order_sent_at=order_sent_at,
                    order_filled_at=order_filled_at,
                )
            except Exception as exc:
                # Ордер уже на бирже (live) или залог списан (paper). Если
                # пробросить ошибку, `finally` освободит слот, и позиция
                # останется без мониторинга SL/TP до рестарта. Ведём её без
                # trade_id — закрытие это поддерживает (`if trade_id:`).
                logger.critical(
                    "record_open failed for %s: %s — позиция ведётся без trade_id, "
                    "нужна ручная сверка trade_history",
                    sym,
                    exc,
                )
                trade_id = None

            pos: PositionRecord = {
                "trade_id": trade_id,
                "qty": quantity,
                "entry": entry,
                "stop_loss": sl_price,
                "take_profit": tp_price,
                "side": action,
                "atr": top.get("atr", 0.0),
                "snap": top.get("_snap"),
                # Профиль и рынок входа: к закрытию их могли переключить, а опыт
                # сделки должен попасть в обучение своей модели.
                "profile": active_profile(),
                "market_type": active_market_type(),
                "balance_at_entry": balance,
                "lev": pos_lev,
                "peak_price": entry,
                "exchange_sl_id": exchange_sl_id,
                "exchange_tp_id": exchange_tp_id,
                "partial_tp_triggered": False,
                # Почему открыта — для карточки позиции в приложении.
                "strategy": strategy,
                "confidence": float(top.get("confidence", 0.0) or 0.0),
                "reasoning": str(top.get("reasoning") or "")[:500],
                "opened_at": time.time(),
            }
            if top.get("sac_size"):
                pos["sac_full_qty"] = quantity / self._sac_size(top)
                if strategy == "sac":
                    pos["trailing"] = False  # выходит сама; трейлинга она не знала
            if top.get("decision_id"):
                pos["decision_id"] = top["decision_id"]  # связь с Ledger → исход сделки
            if top.get("trace"):
                pos["trace"] = top["trace"]  # пост → ордер (доверенный канал)
            async with lock:
                monitored[sym] = pos
            position_opened = True
            self._stage(sym, "open")
            if self._on_position_opened:
                try:
                    self._on_position_opened(sym, pos)
                except Exception as _e:
                    logger.debug("on_position_opened callback failed: %s", _e)

            self._set_last_trade_at(time.time())
            await self._telegram.notify(
                f"Opened *{sym}*\n"
                f"{action.upper()} {quantity:.6f} @ ${entry:.4f}\n"
                f"SL: ${sl_price:.4f}  TP: "
                + (f"${tp_price:.4f}" if tp_price else "нет, выход решает нейросеть")
                + (
                    "\n⚠️ Биржевой SL не выставлен — позицию защищает только "
                    "мониторинг бота"
                    if sl_price and not exchange_sl_id
                    else ""
                ),
                kind="position_open",
            )
            logger.info(
                "Position opened: %s %s %.6f @ %.4f", sym, action, quantity, entry
            )

        finally:
            # If we didn't successfully open a position, release the placeholder
            # so the slot isn't permanently blocked.
            if not position_opened:
                async with lock:
                    if monitored.get(sym) is None:
                        monitored.pop(sym, None)

    # ── Liquidity filter (УЛУЧШЕНИЕ 5) ───────────────────────────────────────

    async def _check_liquidity(self, sym: str, price: float) -> bool:
        """Возвращает True если ликвидность достаточная для входа.

        Проверяет спред (ask-bid)/mid и 24h volume в USDT.
        При ошибке получения данных возвращает True (не блокируем торговлю).
        """
        exchange = self._api.exchange
        if exchange is None:  # клиента биржи нет — не блокируем (как при ошибке)
            return True
        try:
            ticker = await exchange.fetch_ticker(sym)
            bid = ticker.get("bid") or price
            ask = ticker.get("ask") or price
            volume_usdt = ticker.get("quoteVolume") or 0.0

            mid = (bid + ask) / 2
            spread_pct = (ask - bid) / mid * 100 if mid > 0 else 999.0

            # Цена входа должна быть близка к живой: иначе это устаревшие свечи,
            # выброс или цена, придуманная LLM, — размер позиции считается от неё.
            try:
                max_dev = float(getattr(Config, "MAX_ENTRY_DEVIATION_PCT", 5.0))
            except (TypeError, ValueError):
                max_dev = 5.0
            if mid > 0 and price > 0 and max_dev > 0:
                dev_pct = abs(price / mid - 1) * 100
                if dev_pct > max_dev:
                    logger.warning(
                        "Price guard: %s entry=%.6g vs live=%.6g (%.1f%% > %.1f%%) — skip",
                        sym,
                        price,
                        mid,
                        dev_pct,
                        max_dev,
                    )
                    return False

            if spread_pct > Config.MAX_SPREAD_PCT:
                logger.info(
                    "Liquidity filter: %s spread=%.3f%% > %.3f%% — skip",
                    sym,
                    spread_pct,
                    Config.MAX_SPREAD_PCT,
                )
                return False
            # Порог задаёт профиль монет: у мемкоинов он ниже. Ноль — у профиля своего
            # порога нет (блючипы и так самые крупные): действует общий.
            min_volume = (
                float(self._live("get_min_volume_usdt", 0.0)) or Config.MIN_VOLUME_USDT
            )
            if volume_usdt < min_volume:
                logger.info(
                    "Liquidity filter: %s volume=$%.0f < $%.0f — skip",
                    sym,
                    volume_usdt,
                    min_volume,
                )
                return False
            return True
        except Exception as e:
            logger.debug("Liquidity check failed for %s: %s — allowing", sym, e)
            return True  # при ошибке — не блокируем

    # ── Drawdown scaling (УЛУЧШЕНИЕ 6) ───────────────────────────────────────

    def _drawdown_scale(self, balance: float) -> float:
        """Возвращает множитель размера позиции [DRAWDOWN_SCALE_FACTOR, 1.0].

        При просадке >= DRAWDOWN_SCALE_THRESHOLD от пика возвращает
        DRAWDOWN_SCALE_FACTOR (по умолчанию 0.5). Иначе — 1.0.
        Пик обновляется каждый раз когда баланс растёт.
        """
        try:
            enabled = bool(
                self._live("get_drawdown_scale_enabled", Config.DRAWDOWN_SCALE_ENABLED)
            )
            threshold = float(Config.DRAWDOWN_SCALE_THRESHOLD)
            factor = float(Config.DRAWDOWN_SCALE_FACTOR)
        except (TypeError, ValueError):
            return 1.0
        if not enabled:
            return 1.0
        if balance > self._peak_balance:
            self._peak_balance = balance
        if self._peak_balance <= 0:
            return 1.0
        drawdown = (self._peak_balance - balance) / self._peak_balance
        if drawdown >= threshold:
            logger.warning(
                "Drawdown %.1f%% from peak $%.2f — scaling position size to %.0f%%",
                drawdown * 100,
                self._peak_balance,
                factor * 100,
            )
            return factor
        return 1.0

    # ── Sizing helpers ────────────────────────────────────────────────────────

    def _size_position(
        self,
        top: Dict[str, Any],
        balance: float,
        live_wr: float,
        live_n: int,
        entry: float,
    ) -> float:
        """
        Возвращает размер позиции в единицах базового актива.

        При ≥KELLY_MIN_TRADES использует Half-Kelly с ограничением portfolio_qty.
        При <KELLY_MIN_TRADES использует консервативный фиксированный фракционный кэп.

        :param top: Рекомендация с alloc_fraction, stop_loss, take_profit.
        :param balance: Текущий баланс USDT.
        :param live_wr: Win rate по живым сделкам.
        :param live_n: Количество живых сделок.
        :param entry: Цена входа.
        :return: Размер позиции в единицах базового актива.
        """
        share = float(self._live("get_risk_per_trade", Config.RISK_PER_TRADE))
        alloc_fraction = top.get("alloc_fraction", share)
        portfolio_qty = balance * alloc_fraction / entry

        stop_loss = top.get("stop_loss", 0.0)
        take_profit = top.get("take_profit", 0.0)

        if stop_loss and take_profit and live_n >= KELLY_MIN_TRADES:
            # Half-Kelly: full Kelly maximises geometric growth but is very
            # sensitive to win-rate estimation error; half-Kelly halves
            # drawdown variance at only ~25% expected-growth cost.
            kelly_qty = self._risk_manager.calculate_kelly_size(
                entry_price=entry,
                stop_loss=stop_loss,
                take_profit=take_profit,
                win_rate=live_wr,
                current_balance=balance,
            )
            quantity = min(portfolio_qty, kelly_qty) if kelly_qty > 0 else portfolio_qty
            logger.info(
                "Sizing: portfolio=%.6f kelly=%.6f final=%.6f "
                "(win_rate=%.0f%% alloc=%.1f%% regime=%s)",
                portfolio_qty,
                kelly_qty,
                quantity,
                live_wr * 100,
                alloc_fraction * 100,
                self._get_current_regime(),
            )
        else:
            # Fewer than 10 trades: Kelly estimate unreliable, fall back to
            # a conservative fixed fraction to limit exposure during warm-up.
            conservative_qty = balance * share / entry
            quantity = min(portfolio_qty, conservative_qty)
            logger.info(
                "Sizing (early trades %d/10): conservative cap=%.6f final=%.6f",
                live_n,
                conservative_qty,
                quantity,
            )

        # Потолок из «Риска»: ни один расчёт не открывает позицию крупнее этой доли.
        return float(min(quantity, balance * Config.MAX_POSITION_SIZE / entry))
