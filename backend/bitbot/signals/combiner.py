"""
Комбинатор сигналов SAC и AI для разных режимов работы бота.

Поддерживает режимы: local (пустой список), dqn (только SAC),
ai (только Claude API), hybrid (согласие обоих источников).
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from typing import Any, Callable, Dict, List, Tuple

from bitbot.ai.analyzer import AIAnalyzer
from bitbot.ai.forecast import chronos as chronos_analyzer
from bitbot.ai.orchestrator import Orchestrator
from bitbot.config.settings import Config
from bitbot.domain.decision.engine import Proposal, Views, evaluate_all
from bitbot.domain.trading_modes import requires_sac
from bitbot.ml.sac_signal import SACSignal

logger = logging.getLogger(__name__)


_REGIME_WEIGHTS: dict[str, tuple[float, float]] = {
    # (sac_weight, ai_weight) per detected market regime
    "trending_up": (0.5, 0.5),  # momentum favours SAC
    "trending_down": (0.3, 0.7),  # uncertainty → trust AI more
    "ranging": (0.4, 0.6),  # default balance
    "unknown": (0.4, 0.6),
}

# Chronos — soft confidence modifier (не hard veto), тот же порядок величины
# штрафа/бонуса, что и у остальных контекстных фильтров (funding и т.д.).
_CHRONOS_AGREE_BONUS = 0.05
_CHRONOS_DISAGREE_PENALTY = 0.15
# Порог направления — доля от ATR/price, а не фиксированный %, чтобы не
# путать шум волатильного альта с сигналом на спокойном BTC.
_CHRONOS_ATR_MULT = 0.3
_CHRONOS_MIN_THRESHOLD = 0.001

# Потолок суммарного штрафа в _apply_market_context_filter — коррелированные
# сигналы (funding/OI/liquidation/etc.) не должны обнулять confidence целиком
# только потому что несколько из них загорелись одновременно. Не применяется
# к Fear&Greed hard-override (это осознанные бизнес-правила, не накопление).
_MAX_CONTEXT_PENALTY = 0.25


def _trail(rec: Dict[str, Any], stage: str, conf: float) -> None:
    """Дописывает стадию в rec['conf_trail'] — только измерение, решений не меняет.

    Нужен, чтобы по журналу было видно, на какой стадии и насколько менялась
    уверенность (один фактор учитывается в нескольких местах).
    Список пересоздаётся: копии рекомендаций не делят его между собой.
    """
    rec["conf_trail"] = [*rec.get("conf_trail", []), [stage, round(float(conf), 3)]]


class SignalCombiner:
    """
    Объединяет сигналы SAC и AI согласно MODE.

    MODE=local   → [] (trading_bot использует local fallback)
    MODE=dqn     → только SAC, без Claude API
    MODE=ai      → только Claude API, без SAC
    MODE=hybrid  → оба должны согласиться; расхождение → hold

    hybrid-логика:
    - Оба buy/sell → combined conf = w_sac*SAC + w_ai*AI (режим-зависимо)
    - Расходятся → пропуск
    - AI молчит, SAC conf >= 0.80 → доверяем SAC
    """

    _W_SAC = 0.4
    _W_AI = 0.6
    _SAC_SOLO_MIN = 0.80

    def __init__(
        self,
        ai: AIAnalyzer,
        rc: Any = None,
        sac: Any = None,
        forecaster: Any = None,
    ):
        """
        :param sac: подмена SAC-политики (для replay/тестов); по умолчанию — SACSignal.
        :param forecaster: подмена прогнозатора с `predict_direction` (для replay);
            по умолчанию — модуль chronos_analyzer.
        """
        self.ai = ai
        self.sac = sac if sac is not None else SACSignal()
        self._market_data: Dict[str, Any] = {}
        self._market_context: Dict[str, Any] = {}
        # Свечи, которых нет в скане: BTC и открытые монеты (см. steps/sac_manage.py).
        self.extra_candles: Dict[str, Any] = {}
        self.sac.candles_provider = self._candles
        self._forecaster = forecaster
        self._timesfm: Any = None  # воркер TimesFM — создаётся при первом выборе
        # Входы последнего combine() — для воспроизведения решения:
        # ответ AI, сигналы SAC, направления Chronos и настройки. Только запись.
        self.last_inputs: Dict[str, Any] = {}
        self._rc = rc
        self._sac_missing_logged = False
        # Может ли SAC спорить с AI в Hybrid: решает бот по счёту прогнозов (SAC против AI).
        self.sac_votes: Callable[[], bool] = lambda: True
        self._orchestrator = Orchestrator()
        self.logger = logging.getLogger(__name__)
        self.logger.info(
            "SignalCombiner mode=%s",
            self._rc.get_mode() if self._rc else Config.MODE,
        )

    def _candles(self, symbol: str) -> Any:
        found = (self._market_data or {}).get(symbol)
        return found if found is not None else self.extra_candles.get(symbol)

    def _sac_view(self, snap: Dict[str, Any], balance: float) -> Dict[str, Any]:
        """Мнение нейросети по монете: контекст рынка в снимке не лежит — добавляем."""
        ctx = self._market_context.get(snap.get("symbol", "")) or {}
        sig = self.sac.get_signal({**snap, "market_context": ctx}, balance)
        self._cap_sac(snap, sig)
        return sig

    def forecaster_name(self) -> str:
        if self._forecaster is not None:
            return str(getattr(self._forecaster, "name", "custom"))
        return self._rc.get_forecaster() if self._rc is not None else "chronos"

    def _pick_forecaster(self) -> Any:
        """Подмена (replay/тесты) → она; иначе выбранный в настройках chronos | timesfm."""
        if self._forecaster is not None:
            return self._forecaster
        if self.forecaster_name() == "timesfm":
            if self._timesfm is None:
                from bitbot.ai.forecast.timesfm_client import (  # noqa: PLC0415
                    TimesFMForecaster,
                )

                self._timesfm = TimesFMForecaster()
            return self._timesfm
        return chronos_analyzer

    def close(self) -> None:
        """Останавливает воркер TimesFM (отдельный процесс), если он запускался."""
        if self._timesfm is not None:
            self._timesfm.close()
            self._timesfm = None

    async def combine(
        self,
        snapshots: List[Dict[str, Any]],
        balance: float,
        regime: str = "unknown",
        regimes: Dict[str, str] | None = None,
        market_context: Dict[str, Any] | None = None,
        sentiment: Dict[str, float] | None = None,
        market_data: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Возвращает рекомендации согласно MODE.

        :param snapshots: Снэпшоты из MarketScanner.
        :param balance: Баланс USDT.
        :param regime: Fallback-режим (используется если regimes=None).
        :param regimes: Per-symbol режимы {"BTC/USDT": "trending_up", ...}.
        :param market_context: Контекст из MarketContext — flat dict или
            per-symbol map {"BTC/USDT": {...}, "ETH/USDT": {...}}.
            Если None — фильтр не применяется.
        :param sentiment: Словарь {symbol: score -1..1} из NewsAnalyzer.
            Если None — фильтр не применяется.
        :return: Список рекомендаций.
        """
        mode = self._rc.get_mode() if self._rc else Config.MODE
        # Флаг прошлого цикла не должен дожить до этого:
        # AI в этом цикле может и не вызываться.
        self.ai.unavailable = False
        self._market_data = market_data or {}
        self._market_context = market_context or {}
        self._capture_settings(mode, regime, regimes)

        if mode == "local":
            return []

        # Режимы с SAC без загруженной модели не торгуют: необученная политика
        # не должна ни решать, ни молча подменяться контекстными сигналами.
        # Локальный запасной путь (если включён) подхватит цикл через
        # decider_unavailable().
        if requires_sac(mode) and not (
            getattr(self.sac, "loaded", False) and getattr(self.sac, "tradable", True)
        ):
            if not self._sac_missing_logged:
                self._sac_missing_logged = True
                self.logger.warning(
                    "MODE=%s, но SAC-модель не загружена — сигналов нет, пока "
                    "не будет обучена и допущена модель",
                    mode,
                )
            return []
        self._sac_missing_logged = False

        if mode == "ai":
            recs = await self._ask_ai(snapshots, balance)
        elif mode == "dqn":
            recs = self._sac_only(snapshots, balance)
        elif mode == "hybrid":
            recs = await self._hybrid(
                snapshots, balance, regime, regimes, market_data or {}
            )
        else:
            self.logger.warning("Unknown MODE='%s', fallback to 'ai'", mode)
            recs = await self._ask_ai(snapshots, balance)

        if mode not in ("dqn", "hybrid"):  # ai и неизвестный режим → ответ AI
            self._cap("ai_recs", recs)
        recs = self._drop_invalid_for_market(recs)
        for _r in recs:
            if "conf_trail" not in _r:
                _trail(_r, f"source:{mode}", _r.get("confidence", 0.0))

        if market_context and recs:
            recs = self._apply_market_context_filter(recs, market_context)
        if sentiment and recs:
            recs = self._apply_sentiment_filter(recs, sentiment)

        if market_context and snapshots:
            context_recs = self._generate_context_signals(snapshots, market_context)
            if context_recs:
                self.logger.info(
                    "Context signals generated: %d",
                    len(context_recs),
                )
                return self._merge_with_context(recs, context_recs)

        return recs

    async def _ask_ai(
        self, snapshots: List[Dict[str, Any]], balance: float
    ) -> List[Dict[str, Any]]:
        """Запрос к AI; при включённом оркестраторе — только о монетах, где есть о чём спросить."""
        rc = self._rc
        if rc is None or rc.hot("AI_ORCHESTRATOR") is not True:
            return await self.ai.analyze(snapshots, balance)
        picked = await asyncio.to_thread(
            self._orchestrator.pick,
            snapshots,
            self._market_data,
            "spot" if rc.get_market_type() == "spot" else "futures",
            rc.get_disabled_strategies(),
            time.time(),
        )
        rc.record_orchestrator(len(picked), len(snapshots))
        self.logger.info(
            "Оркестратор: к AI уходит %d из %d монет", len(picked), len(snapshots)
        )
        if not picked:
            return []
        recs = await self.ai.analyze(picked, balance)
        if self.ai.unavailable:
            self._orchestrator.forget(picked)
        return recs

    # ── Захват входов для replay (только наблюдение) ──────────────────────────

    def _cap(self, key: str, value: Any) -> None:
        try:
            self.last_inputs[key] = copy.deepcopy(value)
        except Exception:  # захват не должен влиять на решение
            pass

    def _cap_sac(self, snap: Dict[str, Any], sig: Any) -> None:
        try:
            self.last_inputs.setdefault("sac", {})[snap["symbol"]] = dict(sig)
        except Exception:
            pass

    def _veto(
        self,
        sym: str,
        reason: str,
        ai: Dict[str, Any] | None,
        sac_sig: Dict[str, Any],
        regime: str,
    ) -> None:
        """Причина, по которой предложение политик не стало рекомендацией.

        Отклонённые возможности нужны для оценки вето (например, «SAC hold
        отменил сильный сигнал AI»); на решения не влияет.
        """
        try:
            self.last_inputs.setdefault("vetoes", {})[sym] = {
                "reason": reason,
                "regime": regime,
                "ai": (
                    {"action": ai.get("action"), "confidence": ai.get("confidence")}
                    if ai
                    else None
                ),
                "sac": {
                    "action": sac_sig.get("action"),
                    "confidence": sac_sig.get("confidence"),
                },
            }
        except Exception:
            pass

    def _shadow(
        self,
        sym: str,
        ai: Dict[str, Any] | None,
        sac_sig: Dict[str, Any],
        regime: str,
    ) -> None:
        """Вердикты альтернативных стратегий объединения — только в журнал."""
        try:
            sac_action = str(sac_sig.get("action", "hold"))
            if ai is None and sac_action == "hold":
                return  # предложений нет — сравнивать нечего
            ai_view = (
                Proposal(str(ai.get("action", "hold")), float(ai.get("confidence", 0)))
                if ai
                else None
            )
            sac_view = Proposal(sac_action, float(sac_sig.get("confidence", 0)))
            verdicts = evaluate_all(
                Views(ai_view, sac_view, regime, float(self._min_conf()))
            )
            self.last_inputs.setdefault("shadow", {})[sym] = {
                "regime": regime,
                "ai": ai_view
                and {"action": ai_view.action, "confidence": ai_view.confidence},
                "sac": {"action": sac_view.action, "confidence": sac_view.confidence},
                "verdicts": {
                    name: {
                        "action": v.action,
                        "confidence": v.confidence,
                        "reasons": list(v.reasons),
                    }
                    for name, v in verdicts.items()
                },
            }
        except Exception:
            pass

    def _capture_settings(
        self, mode: str, regime: str, regimes: Dict[str, str] | None
    ) -> None:
        """Настройки, от которых зависит расчёт; сбрасывает входы прошлого вызова."""
        rc = self._rc
        try:
            settings = {
                "mode": mode,
                "min_conf": float(self._min_conf()),
                "market_type": str(
                    rc.get_market_type() if rc is not None else Config.MARKET_TYPE
                ),
                "profile": str(rc.get_market_profile() or "") if rc is not None else "",
                "chronos_enabled": bool(
                    rc is not None and rc.get_chronos_enabled() is True
                ),
                "regime": regime,
                "regimes": dict(regimes or {}),
                "sac_votes": bool(self.sac_votes()),
            }
        except Exception:
            settings = {"mode": mode, "incomplete": True}
        self.last_inputs = {"settings": settings, "sac": {}, "chronos": {}}

    def decider_unavailable(self, mode: str) -> bool:
        """
        Модель, которая решает в этом режиме, не смогла решить в последнем combine():
        AI-цепочка не ответила целиком (или пуста), либо модель SAC не загружена.
        «Ответила, но входа нет» — это решение модели, а не недоступность.
        """
        if mode in ("ai", "hybrid"):  # в Hybrid без SAC решает AI
            return self.ai.unavailable
        if mode == "dqn":
            return not getattr(self.sac, "loaded", False)
        return False

    def _min_conf(self) -> float:
        """Порог уверенности как во всём боте: из настроек (Paper или Live, меняется
        в приложении). Без RuntimeConfig — значение по умолчанию из Config."""
        if self._rc is None:
            return Config.MIN_SIGNAL_CONFIDENCE
        return self._rc.get_signal_confidence(Config.PAPER_TRADING)

    def _drop_invalid_for_market(
        self, recs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Отсекает sell-рекомендации как вход на spot — шорта без маржи нет.

        SAC — обученная политика, ей нельзя "объяснить" ограничение
        промптом (в отличие от AI, см. AIAnalyzer._build_prompt). Единая
        точка отсева для всех режимов (ai/dqn/hybrid) сразу после выбора
        MODE — до контекстных фильтров, чтобы не гонять дальше по пайплайну
        рекомендацию, которую order_executor.execute() всё равно отбросит
        последним рубежом. AI тоже проходит через этот же фильтр —
        подстраховка на случай, если модель проигнорировала инструкцию
        промпта.
        """
        rc = self._rc
        market_type = rc.get_market_type() if rc is not None else Config.MARKET_TYPE
        if market_type != "spot":
            return recs
        return [r for r in recs if r.get("action") != "sell"]

    @staticmethod
    def _sl_tp(price: float, atr: float, action: str) -> Tuple[float, float]:
        """
        Рассчитывает стоп-лосс и тейк-профит через ATR (1.5x / 3.0x).

        :param price: Текущая цена актива.
        :param atr: Средний истинный диапазон (ATR).
        :param action: Направление сделки ("buy" или "sell").
        :return: Кортеж (stop_loss, take_profit).
        """
        if action == "buy":
            sl = price - 1.5 * atr
            tp = price + 3.0 * atr
        else:
            sl = price + 1.5 * atr
            tp = price - 3.0 * atr
        return round(sl, 6), round(tp, 6)

    def _sac_rec(
        self, snap: Dict[str, Any], sig: Dict[str, Any], why: str
    ) -> Dict[str, Any]:
        """Сделка нейросети. Стоп — тот, с которым она училась; цели по прибыли нет:
        когда выходить, решает сама сеть (steps/sac_manage.py)."""
        price = float(snap.get("price") or 0.0)
        stop = price * float(getattr(self.sac, "stop", 0.05))
        sign = 1.0 if sig["action"] == "buy" else -1.0
        return {
            "symbol": snap["symbol"],
            "action": sig["action"],
            "strategy": "sac",
            "confidence": sig["confidence"],
            "sac_size": sig.get("size", sig["confidence"]),
            "entry": price,
            "stop_loss": round(price - sign * stop, 8),
            "take_profit": 0.0,
            "reasoning": why,
            "conf_trail": [["sac", round(float(sig["confidence"]), 3)]],
        }

    def _sac_only(
        self,
        snapshots: List[Dict[str, Any]],
        balance: float,
    ) -> List[Dict[str, Any]]:
        """
        Формирует рекомендации только на основе SAC-сигналов.

        :param snapshots: Снэпшоты из MarketScanner.
        :param balance: Баланс USDT.
        :return: Список рекомендаций с action, confidence, entry, sl/tp.
        """
        results: List[Dict[str, Any]] = []
        min_conf = self._min_conf()
        for snap in snapshots:
            sig = self._sac_view(snap, balance)
            if sig["action"] == "hold" or sig["confidence"] < min_conf:
                continue
            results.append(
                self._sac_rec(snap, sig, f"Нейросеть: держать {sig['confidence']:.0%}")
            )
        return results

    async def _hybrid(
        self,
        snapshots: List[Dict],
        balance: float,
        regime: str = "unknown",
        regimes: Dict[str, str] | None = None,
        market_data: Dict[str, Any] | None = None,
    ) -> List[Dict]:
        """
        Гибридный режим: согласие SAC + AI с режим-зависимыми весами.

        Так — только если SAC доказала, что предсказывает точнее AI (`sac_votes`). Слабая сеть
        с правом «против» отбрасывала бы хорошие сделки AI наугад, поэтому до этого решает
        один AI, а SAC отвечает рядом и ни на что не влияет.

        Веса определяются per-symbol режимом из regimes (если передан),
        иначе используется общий fallback-режим.
        trending_up → SAC 50%/AI 50%, trending_down → SAC 30%/AI 70%,
        ranging / unknown → SAC 40%/AI 60%.
        """
        use_chronos = self._rc is not None and self._rc.get_chronos_enabled()
        if use_chronos:
            self.logger.info(
                "Hybrid+Chronos: enhanced triple-confirmation active (paper=%s)",
                Config.PAPER_TRADING,
            )

        ai_recs = await self._ask_ai(snapshots, balance)
        self._cap("ai_recs", ai_recs)
        ready = getattr(self.sac, "loaded", False) and getattr(
            self.sac, "tradable", True
        )
        if not (ready and self.sac_votes()):
            return await self._ai_alone(ai_recs, snapshots, market_data or {})
        ai_map: Dict[str, Dict] = {r["symbol"]: r for r in ai_recs}

        results = []
        for snap in snapshots:
            sym = snap["symbol"]
            sym_regime = (regimes or {}).get(sym, regime)
            w_sac, w_ai = _REGIME_WEIGHTS.get(sym_regime, (self._W_SAC, self._W_AI))

            sac_sig = self._sac_view(snap, balance)
            ai = ai_map.get(sym)
            self._shadow(sym, ai, sac_sig, sym_regime)

            d_action = sac_sig["action"]
            d_conf = sac_sig["confidence"]

            if d_action == "hold":
                if ai is not None:  # AI предлагал, SAC отменил
                    self._veto(sym, "sac_hold", ai, sac_sig, sym_regime)
                continue

            # AI молчит — принимаем SAC только при высоком conf
            if ai is None:
                if d_conf >= self._SAC_SOLO_MIN:
                    why = f"Нейросеть: держать {d_conf:.0%}, AI промолчал"
                    results.append(self._sac_rec(snap, sac_sig, why))
                if d_conf < self._SAC_SOLO_MIN:
                    self._veto(sym, "ai_silent_sac_below_solo", ai, sac_sig, sym_regime)
                continue

            a_action = ai.get("action", "hold")

            if d_action == a_action:
                a_conf = ai.get("confidence", 0)
                combined = round(d_conf * w_sac + a_conf * w_ai, 3)
                if combined < self._min_conf():
                    self._veto(sym, "below_min_conf", ai, sac_sig, sym_regime)
                    continue

                # Прогнозист — третья, независимая от LLM/RL точка зрения.
                chronos_dir = "off"
                if use_chronos:
                    chronos_dir, combined = await self._forecast_check(
                        snap, d_action, combined, market_data or {}
                    )
                    if combined < self._min_conf():
                        self._veto(
                            sym,
                            "below_min_conf_after_chronos",
                            ai,
                            sac_sig,
                            sym_regime,
                        )
                        continue

                rec = dict(ai)
                rec["confidence"] = combined
                rec["sac_size"] = sac_sig.get("size", d_conf)
                rec["chronos_signal"] = chronos_dir
                if use_chronos:
                    rec["forecaster"] = self.forecaster_name()
                rec["conf_trail"] = [
                    ["ai", round(float(a_conf), 3)],
                    ["sac", round(float(d_conf), 3)],
                    ["hybrid", combined],
                ]
                base_strat = ai.get("strategy", "ai")
                enhanced = "+chronos" if use_chronos else ""
                rec["strategy"] = f"hybrid({base_strat}+sac{enhanced})"
                reason = ai.get("reasoning", "").strip()
                rec["reasoning"] = (
                    f"{reason} [SAC {d_conf:.0%}, regime={sym_regime}]"
                    if reason
                    else f"AI+SAC agree, SAC {d_conf:.0%}, regime={sym_regime}"
                )
                results.append(rec)
            else:
                self.logger.debug("%s: AI=%s vs SAC=%s → hold", sym, a_action, d_action)
                self._veto(sym, "disagree", ai, sac_sig, sym_regime)

        return results

    async def _forecast_check(
        self,
        snap: Dict[str, Any],
        action: str,
        conf: float,
        market_data: Dict[str, Any],
    ) -> Tuple[str, float]:
        """Прогноз цены сверяет сделку: (направление, поправленная уверенность).

        Мягкий модификатор, а не запрет: одна непроверенная модель не должна
        единолично отменять решение.
        """
        sym = snap["symbol"]
        df = market_data.get(sym)
        if df is None or df.empty or "close" not in df.columns:
            return "off", conf
        price = snap.get("price", 0)
        atr = snap.get("atr", price * 0.02)
        atr_pct = (atr / price) if price else 0.0
        # Синхронный инференс модели — в потоке, чтобы не блокировать цикл событий.
        seen = await asyncio.to_thread(
            self._pick_forecaster().predict_direction,
            df["close"].tolist(),
            threshold_pct=max(_CHRONOS_MIN_THRESHOLD, _CHRONOS_ATR_MULT * atr_pct),
        )
        self.last_inputs.setdefault("chronos", {})[sym] = seen
        expected = "up" if action == "buy" else "down"
        if seen == expected:
            conf = min(0.95, round(conf + _CHRONOS_AGREE_BONUS, 3))
        elif seen != "neutral":
            conf = round(conf - _CHRONOS_DISAGREE_PENALTY, 3)
            self.logger.info(
                "%s: прогноз против (ждали %s, вышло %s) → уверенность %.3f",
                sym,
                expected,
                seen,
                conf,
            )
        return seen, conf

    async def _ai_alone(
        self,
        ai_recs: List[Dict[str, Any]],
        snapshots: List[Dict[str, Any]],
        market_data: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Hybrid, пока SAC не доказала точность: сделки AI, прогнозист (если включён) сверяет."""
        if self._rc is None or not self._rc.get_chronos_enabled():
            return ai_recs
        by_sym = {s["symbol"]: s for s in snapshots}
        out = []
        for ai in ai_recs:
            snap = by_sym.get(ai.get("symbol", ""))
            if snap is None or ai.get("action") not in ("buy", "sell"):
                out.append(ai)
                continue
            conf = float(ai.get("confidence", 0.0))
            seen, new = await self._forecast_check(
                snap, ai["action"], conf, market_data
            )
            rec = {**ai, "confidence": new, "chronos_signal": seen}
            rec["forecaster"] = self.forecaster_name()
            rec["conf_trail"] = [["ai", round(conf, 3)], ["forecast", new]]
            out.append(rec)
        return out

    def _apply_market_context_filter(
        self, recs: List[Dict[str, Any]], context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Корректирует confidence рекомендаций на основе рыночного контекста.

        Принимает либо flat dict (один контекст для всех), либо per-symbol map
        {"BTC/USDT": {...}, "ETH/USDT": {...}}.
        """
        min_conf = self._min_conf()

        # Определяем, является ли context per-symbol map
        first_val = next(iter(context.values()), None) if context else None
        is_per_symbol = isinstance(first_val, dict)

        result = []
        for rec in recs:
            action = rec.get("action", "hold")
            conf = rec.get("confidence", 0.0)
            original_conf = conf
            symbol = rec.get("symbol", "?")

            if is_per_symbol:
                ctx = context.get(symbol) or {}
            else:
                ctx = context

            funding = ctx.get("funding_signal", "neutral")
            fng = ctx.get("fear_greed_signal", "neutral")
            fng_value = int(ctx.get("fear_greed", 50))
            oi = ctx.get("oi_signal", "oi_neutral")
            liquidation = ctx.get("liquidation_pressure", "neutral")
            basis = ctx.get("basis_signal", "neutral")
            google_trends = ctx.get("google_trends_signal", "neutral")
            pcr = ctx.get("pcr_signal", "neutral")
            ob = ctx.get("ob_signal", "balanced")
            iv = ctx.get("iv_signal", "neutral")
            macro = ctx.get("macro_signal", "neutral")
            etf = ctx.get("etf_signal", "neutral")
            reddit = ctx.get("reddit_signal", "neutral")
            stablecoin = ctx.get("stablecoin_signal", "neutral")

            # Штраф-сторона funding идёт в общий потолок; бонус-сторона (сигнал
            # согласен с фильтром) — нет, там нет риска стекинга.
            penalty = 0.0

            if funding == "long_overheated":
                if action == "buy":
                    penalty += 0.15
                elif action == "sell":
                    conf = min(0.95, conf + 0.05)
            elif funding == "short_overheated":
                if action == "sell":
                    penalty += 0.15
                elif action == "buy":
                    conf = min(0.95, conf + 0.05)

            # Fear & Greed — осознанные hard-override правила, не часть
            # накопительного стека, потолок на них не действует.
            if fng_value <= 15:  # extreme fear — contrarian window
                if action == "buy":
                    if liquidation == "long_liquidation":
                        # каскад ещё идёт — не покупаем в падающий нож
                        conf = 0.0
                    else:
                        # каскад закончился — контрарный буст
                        conf = min(0.95, conf * 1.15)
                elif action == "sell":
                    # не шортим на дне паники
                    conf = 0.0
            elif fng_value >= 85:  # extreme greed — рынок перегрет
                if action == "buy":
                    conf = round(conf * 0.85, 3)

            if oi == "oi_bearish" and action == "buy":
                penalty += 0.08

            if liquidation == "long_liquidation" and action == "buy":
                penalty += 0.12
            elif liquidation == "short_squeeze" and action == "sell":
                penalty += 0.12

            if basis == "greed_premium" and action == "buy":
                penalty += 0.10
            elif basis == "backwardation" and action == "sell":
                penalty += 0.10

            if google_trends == "retail_fomo" and action == "buy":
                penalty += 0.08
            elif google_trends == "retail_absent" and action == "sell":
                penalty += 0.08

            if pcr == "greed_calls" and action == "buy":
                penalty += 0.10
            elif pcr == "fear_puts" and action == "sell":
                penalty += 0.10

            if ob == "ask_dominant" and action == "buy":
                penalty += 0.10
            elif ob == "bid_dominant" and action == "sell":
                penalty += 0.10

            if iv == "put_skew" and action == "buy":
                penalty += 0.08
            elif iv == "call_skew" and action == "sell":
                penalty += 0.08

            if macro == "macro_bearish" and action == "buy":
                penalty += 0.07

            if etf == "etf_outflow" and action == "buy":
                penalty += 0.08
            elif etf == "etf_inflow" and action == "sell":
                penalty += 0.08

            if reddit == "reddit_bearish" and action == "buy":
                penalty += 0.05

            if stablecoin == "stablecoin_outflow" and action == "buy":
                penalty += 0.06

            capped_penalty = min(penalty, _MAX_CONTEXT_PENALTY)
            if capped_penalty > 0:
                conf -= capped_penalty
                if penalty > _MAX_CONTEXT_PENALTY:
                    self.logger.debug(
                        "Context penalty capped %s %s: raw=%.3f capped=%.3f",
                        symbol,
                        action,
                        penalty,
                        capped_penalty,
                    )

            conf = round(conf, 3)

            # Инструментация: сохраняем, какие контекстные сигналы были
            # НЕ нейтральными на момент входа — чтобы после накопления
            # 100+ сделок можно было сопоставить сработавшие фильтры
            # с фактическим исходом (win/loss), а не гадать.
            _neutral = {"neutral", "oi_neutral", "balanced"}
            fired = {
                name: val
                for name, val in (
                    ("funding", funding),
                    ("fng", fng),
                    ("oi", oi),
                    ("liquidation", liquidation),
                    ("basis", basis),
                    ("trends", google_trends),
                    ("pcr", pcr),
                    ("ob", ob),
                    ("iv", iv),
                    ("macro", macro),
                    ("etf", etf),
                    ("reddit", reddit),
                    ("stablecoin", stablecoin),
                )
                if val not in _neutral
            }
            chronos_signal = rec.get("chronos_signal")
            if chronos_signal not in (None, "off", "neutral"):
                fired["chronos"] = chronos_signal

            # Тег действующего рыночного профиля на момент входа — нужен для
            # п.6 роадмапа: сопоставить реализованный PnL/Sharpe с периодами
            # bluechip/altcoin/meme, а не полагаться на голый счётчик
            # срабатываний season-сигнала (см. paper_alpha_report.py).
            if self._rc is not None:
                profile = self._rc.get_market_profile()
                if profile:
                    fired["profile"] = profile
                # Тег типа рынка (spot/futures) на момент входа — механика
                # сделки принципиально разная (плечо, шорт, funding, риск
                # ликвидации только на futures), смешивать их в одну
                # win_rate/EV-выборку так же некорректно, как смешивать
                # разные рыночные профили (см. п.6 роадмапа выше).
                fired["market_type"] = self._rc.get_market_type()

            if conf < min_conf:
                self.logger.info(
                    "Context filter dropped %s %s: conf %.3f→%.3f < %.2f "
                    "(funding=%s fng=%s oi=%s liq=%s basis=%s trends=%s pcr=%s "
                    "ob=%s iv=%s macro=%s etf=%s reddit=%s stable=%s)",
                    symbol,
                    action,
                    original_conf,
                    conf,
                    min_conf,
                    funding,
                    fng,
                    oi,
                    liquidation,
                    basis,
                    google_trends,
                    pcr,
                    ob,
                    iv,
                    macro,
                    etf,
                    reddit,
                    stablecoin,
                )
                continue

            if conf != original_conf:
                self.logger.debug(
                    "Context filter adjusted %s %s: conf %.3f→%.3f",
                    symbol,
                    action,
                    original_conf,
                    conf,
                )
            rec = dict(rec)
            rec["confidence"] = conf
            rec["context_flags"] = (
                json.dumps(fired, ensure_ascii=False) if fired else ""
            )
            if penalty:
                rec["ctx_penalty"] = round(capped_penalty, 3)
                rec["ctx_penalty_raw"] = round(penalty, 3)
            _trail(rec, "context_filter", conf)
            result.append(rec)

        return result

    def _apply_sentiment_filter(
        self, recs: List[Dict[str, Any]], sentiment: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Корректирует confidence на основе новостного сентимента.

        Очень негативный сентимент блокирует BUY-сигналы;
        очень позитивный немного усиливает их и ослабляет SELL.
        """
        min_conf = self._min_conf()

        result = []
        for rec in recs:
            action = rec.get("action", "hold")
            conf = rec.get("confidence", 0.0)
            original_conf = conf
            symbol = rec.get("symbol", "?")

            score = sentiment.get(symbol, 0.0)

            if score < -0.6 and action == "buy":
                self.logger.info(
                    "Sentiment filter dropped %s buy: score=%.3f (very negative news)",
                    symbol,
                    score,
                )
                continue

            if score < -0.3 and action == "buy":
                conf -= 0.12
            elif score > 0.5 and action == "sell":
                conf -= 0.10

            if score > 0.7 and action == "buy":
                conf = min(0.95, conf + 0.05)

            conf = round(conf, 3)
            if conf < min_conf:
                self.logger.info(
                    "Sentiment filter dropped %s %s: conf %.3f→%.3f (score=%.3f)",
                    symbol,
                    action,
                    original_conf,
                    conf,
                    score,
                )
                continue

            if conf != original_conf:
                self.logger.debug(
                    "Sentiment filter adjusted %s %s: conf %.3f→%.3f (score=%.3f)",
                    symbol,
                    action,
                    original_conf,
                    conf,
                    score,
                )
            rec = dict(rec)
            rec["confidence"] = conf
            _trail(rec, "sentiment_filter", conf)
            result.append(rec)

        return result

    def _generate_context_signals(
        self,
        snapshots: List[Dict[str, Any]],
        market_context: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Генерирует прямые BUY/SELL сигналы на основе экстремальных значений
        рыночного контекста, независимо от AI/стратегии.

        Принимает per-symbol map {"BTC/USDT": {...}, ...} или flat dict
        (применяется ко всем символам). Использует contrarian-логику для
        funding rate, PCR, Fear&Greed, basis, ETF flows и импульсную для
        ликвидаций и orderbook imbalance.
        """
        min_conf = self._min_conf()

        # Строим lookup: symbol → snapshot для быстрого доступа
        snap_map: Dict[str, Dict[str, Any]] = {s["symbol"]: s for s in snapshots}

        # Определяем, является ли context per-symbol map
        first_val = (
            next(iter(market_context.values()), None) if market_context else None
        )
        is_per_symbol = isinstance(first_val, dict)

        results: List[Dict[str, Any]] = []

        for symbol, snap in snap_map.items():
            price = snap.get("price", 0.0)
            atr = snap.get("atr", price * 0.02)

            if not price or not atr:
                continue

            if is_per_symbol:
                ctx = market_context.get(symbol) or {}
            else:
                ctx = market_context

            if not ctx:
                continue

            funding_rate: float = ctx.get("funding_rate", 0.0)
            funding_signal: str = ctx.get("funding_signal", "neutral")
            liquidation_pressure: str = ctx.get("liquidation_pressure", "neutral")
            fear_greed: int = ctx.get("fear_greed", 50)
            basis_pct: float = ctx.get("basis_pct", 0.0)
            basis_signal: str = ctx.get("basis_signal", "neutral")
            ob_imbalance: float = ctx.get("ob_imbalance", 0.0)
            ob_signal: str = ctx.get("ob_signal", "balanced")
            pcr: float = ctx.get("pcr", 1.0)
            pcr_signal: str = ctx.get("pcr_signal", "neutral")
            etf_flow: float = ctx.get("etf_flow", 0.0)
            etf_signal: str = ctx.get("etf_signal", "neutral")

            # Список кандидатов: (action, confidence, reason)
            candidates: List[Tuple[str, float, str]] = []

            # ── Funding Rate (contrarian) ──────────────────────────────────
            if funding_signal == "long_overheated":
                conf = min(0.60 + abs(funding_rate) * 100, 0.88)
                reason = (
                    f"Funding overheated {funding_rate * 100:.3f}% → contrarian sell"
                )
                candidates.append(("sell", conf, reason))
            elif funding_signal == "short_overheated":
                conf = min(0.60 + abs(funding_rate) * 100, 0.85)
                reason = f"Funding negative {funding_rate * 100:.3f}% → contrarian buy"
                candidates.append(("buy", conf, reason))

            # ── Liquidation pressure (impulse) ────────────────────────────
            if liquidation_pressure == "long_liquidation":
                candidates.append(
                    (
                        "sell",
                        0.72,
                        "Long liquidation cascade detected → momentum sell",
                    )
                )
            elif liquidation_pressure == "short_squeeze":
                candidates.append(
                    (
                        "buy",
                        0.70,
                        "Short squeeze detected → momentum buy",
                    )
                )

            # ── Orderbook imbalance (short-term) ──────────────────────────
            if ob_signal == "bid_dominant" and ob_imbalance > 0.4:
                conf = 0.55 + ob_imbalance * 0.2
                reason = f"Orderbook bid dominant (imbalance={ob_imbalance:.2f})"
                candidates.append(("buy", conf, reason))
            elif ob_signal == "ask_dominant" and abs(ob_imbalance) > 0.4:
                conf = 0.55 + abs(ob_imbalance) * 0.2
                reason = f"Orderbook ask dominant (imbalance={ob_imbalance:.2f})"
                candidates.append(("sell", conf, reason))

            # ── Put/Call Ratio (institutional sentiment, contrarian) ───────
            if pcr_signal == "greed_calls":
                reason = f"Options PCR={pcr:.2f} (greed) → contrarian sell"
                candidates.append(("sell", 0.65, reason))
            elif pcr_signal == "fear_puts":
                reason = f"Options PCR={pcr:.2f} (fear) → contrarian buy"
                candidates.append(("buy", 0.63, reason))

            # ── Fear & Greed (only extreme panics/euphoria) ───────────────
            if fear_greed <= 10:
                reason = f"Fear&Greed={fear_greed} (extreme panic) → contrarian buy"
                candidates.append(("buy", 0.68, reason))
            elif fear_greed >= 92:
                reason = f"Fear&Greed={fear_greed} (extreme greed) → contrarian sell"
                candidates.append(("sell", 0.67, reason))

            # ── Basis premium (only strong premium > 2%) ──────────────────
            if basis_signal == "greed_premium" and basis_pct > 2.0:
                conf = 0.63 + min(basis_pct - 2.0, 1.0) * 0.05
                reason = (
                    f"Futures basis={basis_pct:.2f}% (greed premium) → contrarian sell"
                )
                candidates.append(("sell", conf, reason))

            # ── BTC ETF flows ──────────────────────────────────────────────
            base = symbol.split("/")[0]
            if base == "BTC":
                if etf_signal == "etf_outflow" and etf_flow < -100:
                    reason = f"BTC ETF outflow=${etf_flow:.0f}M → institutional selling"
                    candidates.append(("sell", 0.66, reason))
                elif etf_signal == "etf_inflow" and etf_flow > 150:
                    reason = f"BTC ETF inflow=${etf_flow:.0f}M → institutional buying"
                    candidates.append(("buy", 0.65, reason))

            # Генерируем сигналы из кандидатов
            for action, confidence, reason in candidates:
                confidence = round(confidence, 3)
                if confidence < min_conf:
                    continue
                sl, tp = self._sl_tp(price, atr, action)
                results.append(
                    {
                        "symbol": symbol,
                        "action": action,
                        "strategy": "context_signal",
                        "confidence": confidence,
                        "entry": price,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "reasoning": reason,
                        "conf_trail": [["context_signal", confidence]],
                    }
                )

        return results

    def _merge_with_context(
        self,
        existing: List[Dict[str, Any]],
        context_recs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Объединяет существующие сигналы с контекстными.

        Если в existing уже есть сигнал по тому же символу И тому же action —
        увеличивает confidence на 0.05 (не добавляет дубль).
        Иначе добавляет контекстный сигнал в список.
        Возвращает список отсортированный по confidence по убыванию.
        """
        # Строим индекс (symbol, action) → индекс в existing
        existing = [dict(r) for r in existing]
        index: Dict[Tuple[str, str], int] = {}
        for i, rec in enumerate(existing):
            key = (rec.get("symbol", ""), rec.get("action", ""))
            index[key] = i

        for ctx_rec in context_recs:
            key = (ctx_rec.get("symbol", ""), ctx_rec.get("action", ""))
            if key in index:
                # Усиливаем confidence существующего сигнала
                i = index[key]
                existing[i]["confidence"] = round(
                    min(0.95, existing[i]["confidence"] + 0.05), 3
                )
                existing[i]["context_boost"] = True
                _trail(existing[i], "context_merge", existing[i]["confidence"])
                self.logger.debug(
                    "Context boosted existing %s %s conf → %.3f",
                    key[0],
                    key[1],
                    existing[i]["confidence"],
                )
            else:
                existing.append(ctx_rec)
                index[key] = len(existing) - 1

        existing.sort(key=lambda r: r.get("confidence", 0.0), reverse=True)
        return existing
