"""
Параллельный сканер рынка.

За одну итерацию:
1. fetch_tickers() — один API-вызов, получаем все пары.
2. Фильтр: только /USDT, топ-N по объёму за 24ч.
3. asyncio.gather() — параллельная загрузка OHLCV + индикаторов.
4. build_snapshot() — снэпшот монеты для AI-анализатора.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import (
    Any,
    AsyncIterator,
    Collection,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

import pandas as pd

from bitbot.adapters.exchange.bybit import BybitAPI
from bitbot.config.runtime.active import coin_pick
from bitbot.config.runtime.presets import CoinPick
from bitbot.config.settings import (
    JUNK_BASES,
    JUNK_PREFIXES,
    NON_CRYPTO_TYPES,
    Config,
)
from bitbot.market import coin_classes
from bitbot.market.data_loader import DataLoader
from bitbot.market.data_quality import (
    UNAVAILABLE,
    DataQuality,
    check_ohlcv,
    make_snapshot_id,
)

logger = logging.getLogger(__name__)

# SMA-50 is the slowest indicator — need at least this many bars before
# calculate_technical_indicators() produces meaningful (non-zero) values.
_MIN_INDICATOR_ROWS = 50


class CoinStat(NamedTuple):
    symbol: str
    volume: float  # $ за сутки
    range_pct: float  # от низа до верха суток, %; 0 — биржа не дала


PROFILES = ("bluechip", "altcoin", "meme")


def sort_coins(
    tickers: Mapping[str, Any], markets: Any, blue_n: int
) -> Dict[str, List[CoinStat]]:
    """Все монеты биржи по профилям, каждая ровно в одном; внутри — по убыванию оборота."""
    classes = coin_classes.load()
    best: Dict[str, CoinStat] = {}
    for sym, t in tickers.items():
        if "/USDT" not in sym or "-" in sym:
            # «-» — срочный контракт (BTC/USDT:USDT-261225) почти без оборота:
            # под тем же именем он затирал бессрочный, и BTC уходил в конец.
            continue
        base_sym = sym.split(":")[0]
        base = base_sym.split("/")[0]
        if classes.is_skipped(base) or base in JUNK_BASES:
            continue
        if base.startswith(JUNK_PREFIXES) and not classes.is_meme(base):
            continue
        if isinstance(markets, dict):
            info = (markets.get(sym) or {}).get("info") or {}
            if info.get("symbolType") in NON_CRYPTO_TYPES:
                continue  # акции, фонды, сырьё, валюты
        high, low = float(t.get("high") or 0.0), float(t.get("low") or 0.0)
        stat = CoinStat(
            base_sym,
            float(t.get("quoteVolume") or 0.0),
            (high / low - 1.0) * 100 if low > 0 else 0.0,
        )
        known = best.get(base_sym)
        if known is None or stat.volume > known.volume:
            best[base_sym] = stat

    def base_of(c: CoinStat) -> str:
        return c.symbol.split("/")[0]

    by_volume = sorted(best.values(), key=lambda c: c.volume, reverse=True)
    memes = [c for c in by_volume if classes.is_meme(base_of(c))]
    rest = [c for c in by_volume if not classes.is_meme(base_of(c))]
    # сортировка устойчива: без капитализации порядок остаётся по обороту
    biggest = sorted(rest, key=lambda c: classes.cap(base_of(c)), reverse=True)
    blue = {c.symbol for c in biggest[:blue_n]}
    return {
        "bluechip": [c for c in rest if c.symbol in blue],
        "altcoin": [c for c in rest if c.symbol not in blue],
        "meme": memes,
    }


class MarketScanner:
    """
    Параллельный сканер рынка.

    За одну итерацию:
    1. fetch_tickers() — один API-вызов, получаем все пары.
    2. Фильтр: только /USDT, топ-N по объёму за 24ч.
    3. asyncio.gather() — параллельная загрузка OHLCV + индикаторов.
    4. build_snapshot() — снэпшот монеты для AI-анализатора.
    """

    def __init__(self, api: BybitAPI, data_loader: DataLoader, rc: "Any | None" = None):
        self.api = api
        self.data_loader = data_loader
        self._rc = rc
        self.logger = logging.getLogger(__name__)
        # Качество свечей по символам за текущий цикл: пишется в
        # снэпшот и Decision Ledger; торговлю само по себе не блокирует.
        self.quality: Dict[str, DataQuality] = {}
        self._timeframe = ""

    def reset_quality(self) -> None:
        """Начало цикла: забываем статусы прошлого цикла."""
        self.quality = {}

    def _pick(self, profile: str) -> CoinPick:
        rc = self._rc
        return rc.get_coin_pick(profile) if rc is not None else coin_pick(profile)

    async def board(self, blue_n: Optional[int] = None) -> Dict[str, List[CoinStat]]:
        """Рынок сейчас, разложенный по профилям без повторов.

        :param blue_n: Сколько крупнейших монет считать блючипами (по умолчанию — как
            выбрано у блючипов): альткоины начинаются сразу за ними.
        """
        rc = self._rc
        market_type = rc.get_market_type() if rc is not None else Config.MARKET_TYPE
        params = {"category": "linear"} if market_type == "linear" else {}
        try:
            tickers = await self.api.exchange.fetch_tickers(params=params)
        except Exception as e:
            self.logger.error("fetch_tickers failed: %s", e)
            raise
        markets = getattr(self.api.exchange, "markets", None)
        return sort_coins(tickers, markets, blue_n or self._pick("bluechip").n)

    async def get_top_symbols(
        self,
        n: int = 20,
        forced: Collection[str] = (),
        excluded: Collection[str] = (),
        buffer: int = 0,
        profile: Optional[str] = None,
    ) -> List[str]:
        """
        Топ-(N+buffer) монет профиля по обороту за 24ч, в формате 'BTC/USDT'.

        По умолчанию buffer=n (100% запас): один сетевой вызов покрывает практически
        любой процент провалов при загрузке свечей; _scan_and_update_correlations
        обрезает итог до n.

        :param forced: Всегда в списке и первыми: иначе обрезка до n их выбросит.
        :param excluded: Монеты, которых в списке не будет.
        :param profile: Чьи монеты и пределы; по умолчанию — торгующего профиля.
        """
        if profile is None:
            profile = self._rc.get_market_profile() if self._rc is not None else ""
        board, pick = await self.board(), self._pick(profile)
        # профиль не выбран — всё, кроме мемов
        mine = board.get(profile)
        if mine is None:
            mine = sorted(board["bluechip"] + board["altcoin"], key=lambda c: -c.volume)
        first = sorted(set(forced) - set(excluded))
        ranked = [
            c.symbol
            for c in mine
            if pick.fits(c.volume, c.range_pct)
            and c.symbol not in excluded
            and c.symbol not in first
        ]
        symbols = first + ranked[: n + (buffer if buffer > 0 else n)]
        self.logger.info(
            "Top %d by volume: %s...", len(symbols), ", ".join(symbols[:5])
        )
        return symbols

    async def _fetch_one(
        self,
        symbol: str,
        timeframe: str,
    ) -> Optional[Tuple[str, pd.DataFrame]]:
        """
        Загружает OHLCV + индикаторы для одного символа.

        :param symbol: Символ торговой пары.
        :param timeframe: Таймфрейм ccxt.
        :return: Кортеж (symbol, DataFrame) или None при ошибке/нехватке данных.
        """
        try:
            df = await self.data_loader.get_historical_data(symbol, timeframe, days=30)
            if df.empty:
                df = await self.data_loader.get_market_data(
                    symbol, timeframe, limit=100
                )
            if len(df) < _MIN_INDICATOR_ROWS:
                self.logger.debug(
                    "Skip %s: only %d bars, need >= %d for valid indicators",
                    symbol,
                    len(df),
                    _MIN_INDICATOR_ROWS,
                )
                self.quality[symbol] = check_ohlcv(df, timeframe)
                return None
            df = self.data_loader.calculate_technical_indicators(df)
            self.quality[symbol] = check_ohlcv(df, timeframe)
            return symbol, df
        except Exception as e:
            self.logger.debug("Skip %s: %s", symbol, e)
            self.quality[symbol] = DataQuality(
                UNAVAILABLE, (f"error:{type(e).__name__}",)
            )
            return None

    async def scan_all(
        self,
        symbols: List[str],
        timeframe: str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Параллельная загрузка данных для всех символов.

        :param symbols: Список торговых пар.
        :param timeframe: Таймфрейм ccxt ('15m', '1h', ...).
        :return: {symbol: DataFrame с индикаторами}
        """
        self._timeframe = timeframe
        tasks = [self._fetch_one(s, timeframe) for s in symbols]
        results = await asyncio.gather(*tasks)

        data: Dict[str, pd.DataFrame] = {}
        for r in results:
            if r is not None:
                sym, df = r
                data[sym] = df

        self.logger.info("Scanned %d/%d symbols", len(data), len(symbols))
        return data

    @staticmethod
    def _safe(row: pd.Series, col: str, default: float = 0.0) -> float:
        """
        Безопасно извлекает числовое значение из строки DataFrame.

        :param row: Строка DataFrame.
        :param col: Название колонки.
        :param default: Значение по умолчанию если колонка отсутствует.
        :return: Числовое значение или default.
        """
        if col in row.index and pd.notna(row[col]):
            return float(row[col])
        return default

    def _pct(self, current: float, df: pd.DataFrame, bars_back: int) -> float:
        """
        Рассчитывает процентное изменение цены за N свечей назад.

        :param current: Текущая цена.
        :param df: DataFrame с колонкой 'close'.
        :param bars_back: Количество свечей назад.
        :return: Изменение в процентах, округлённое до 2 знаков.
        """
        if len(df) > bars_back:
            past = float(df.iloc[-(bars_back + 1)]["close"])
        else:
            past = float(df.iloc[0]["close"])
        return round((current - past) / past * 100, 2) if past else 0.0

    def build_snapshot(
        self,
        symbol: str,
        df: pd.DataFrame,
        news_sentiment: float,
        headlines: List[str],
    ) -> Dict[str, Any]:
        """
        Строит снэпшот монеты для AIAnalyzer.

        Содержит: цену, изменения за 1ч/24ч/7д, индикаторы (RSI,
        MACD, BB, тренд), уровни поддержки/сопротивления, ATR,
        объём, новостной сентимент и заголовки.

        :param symbol: Символ ('SOL/USDT').
        :param df: DataFrame с OHLCV + индикаторами.
        :param news_sentiment: Compound VADER (-1..1).
        :param headlines: Заголовки новостей.
        :return: Словарь-снэпшот.
        """
        if df.empty or len(df) < 2:
            return {}

        last = df.iloc[-1]
        close = float(last["close"])

        # Изменения (на 15m свечах: 4=1h, 96=24h, 672=7d)
        ch_1h = self._pct(close, df, 4)
        ch_24h = self._pct(close, df, 96)
        ch_7d = self._pct(close, df, 672)

        rsi = self._safe(last, "rsi", 50)
        macd = self._safe(last, "macd")
        macd_sig = self._safe(last, "macd_signal")
        bb_u = self._safe(last, "bb_upper", close * 1.02)
        bb_l = self._safe(last, "bb_lower", close * 0.98)
        bb_m = self._safe(last, "bb_middle", close)
        ema_s = self._safe(last, "ema_short", close)
        ema_l = self._safe(last, "ema_long", close)
        sma20 = self._safe(last, "sma_20", close)
        sma50 = self._safe(last, "sma_50", close)
        vol_ratio = self._safe(last, "volume_ratio", 1.0)
        atr = self._safe(last, "atr", close * 0.02)

        bb_width = (bb_u - bb_l) / bb_m if bb_m > 0 else 0
        candle_time = self._candle_time(df)
        quality = getattr(self, "quality", {}).get(symbol)

        if ema_s > ema_l and sma20 > sma50:
            trend = "uptrend"
        elif ema_s < ema_l and sma20 < sma50:
            trend = "downtrend"
        else:
            trend = "sideways"

        if close <= bb_l * 1.005:
            bb_pos = "near_lower"
        elif close >= bb_u * 0.995:
            bb_pos = "near_upper"
        else:
            bb_pos = "middle"

        prev20 = df.iloc[-21:-1] if len(df) >= 21 else df.iloc[:-1]
        resistance = float(prev20["high"].max())
        support = float(prev20["low"].min())

        # Twitter + Telegram (TradingBot._inject_sentiment). Нули — «нет данных»,
        # а не нейтральное настроение: для AI это None.
        social_score = self._safe(last, "social_sentiment")
        mentions = int(self._safe(last, "social_mentions"))
        social = (
            {"score": round(social_score, 3), "mentions": mentions}
            if social_score or mentions
            else None
        )

        return {
            "symbol": symbol,
            "price": round(close, 6),
            "atr": round(atr, 6),
            "changes": {
                "1h": f"{ch_1h:+.2f}%",
                "24h": f"{ch_24h:+.2f}%",
                "7d": f"{ch_7d:+.2f}%",
            },
            "volume_ratio": round(vol_ratio, 2),
            # Точные значения последней свечи для SAC-инференса
            "ohlcv": {
                "open": round(self._safe(last, "open", close), 6),
                "high": round(self._safe(last, "high", close), 6),
                "low": round(self._safe(last, "low", close), 6),
                "close": round(close, 6),
                "volume": round(self._safe(last, "volume", 0.0), 2),
                "macd": round(macd, 6),
                "macd_signal": round(macd_sig, 6),
            },
            "indicators": {
                "rsi": round(rsi, 1),
                "macd": "bullish" if macd > macd_sig else "bearish",
                "bb_position": bb_pos,
                "bb_width": round(bb_width, 4),
                "trend": trend,
            },
            "levels": {
                "resistance": round(resistance, 6),
                "support": round(support, 6),
            },
            "news_sentiment": round(news_sentiment, 3),
            "social_sentiment": social,
            "top_headlines": headlines[:3],
            "timestamp": datetime.now().isoformat(),
            # Время последней свечи и момент построения в UTC — чтобы проверять
            # свежесть данных и воспроизводить снэпшот.
            "candle_time": candle_time,
            "snapshot_utc": datetime.now(timezone.utc).isoformat(),
            # Детерминированный id входных данных и статус их качества.
            "snapshot_id": make_snapshot_id(
                symbol, getattr(self, "_timeframe", ""), candle_time, close
            ),
            "data_quality": quality.to_dict() if quality else None,
        }

    @staticmethod
    def _candle_time(df: pd.DataFrame) -> Optional[str]:
        """ISO-время последней свечи (UTC) или None, если индекс не временной."""
        try:
            idx = df.index[-1]
            if hasattr(idx, "isoformat"):
                return str(idx.isoformat())
            value = float(idx)  # int, numpy.int64 и т.п.: время в миллисекундах
            if value > 1e11:
                return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
        except Exception:
            pass
        return None


async def select_symbols(
    scanner: MarketScanner,
    profile: str,
    n: int,
    forced: Collection[str] = (),
    excluded: Collection[str] = (),
) -> Tuple[List[str], Dict[str, Any]]:
    """Монеты профиля и параметры добора — один отбор для торговли и обучения.

    Модель профиля должна учиться на тех же монетах, которыми профиль торгует. Какая монета
    чья — `coin_classes`; `forced` и `excluded` — списки владельца.
    """
    symbols = await scanner.get_top_symbols(
        n=n, forced=forced, excluded=excluded, profile=profile
    )
    return symbols, {"profile": profile}


class ProfileView:
    """Настройки отбора монет заданного профиля — для обучения в отдельном процессе.

    Профиль, который учат, не обязан быть тем, что сейчас торгует, поэтому рынок и
    отбор берутся из окружения процесса, а не из живых настроек бота.
    """

    def __init__(self, profile: str) -> None:
        self._profile = profile

    def get_market_profile(self) -> str:
        return self._profile

    def get_market_type(self) -> str:
        return Config.MARKET_TYPE

    def get_coin_pick(self, profile: str = "") -> CoinPick:
        return coin_pick(profile or self._profile)


ATTEMPTS = 4


@asynccontextmanager
async def profile_market(
    profile: str, top_n: int
) -> AsyncIterator[Tuple[DataLoader, List[str]]]:
    """Загрузчик свечей и монеты профиля — для обучения и бэктеста в отдельном процессе."""
    # Свечи и список монет публичные — ключ не нужен. С ключом истёкший или
    # отозванный ключ ронял обучение на авторизации (бот при этом торгует дальше).
    for attempt in range(1, ATTEMPTS + 1):
        api, loader = BybitAPI(), DataLoader()
        try:
            await api.initialize(api_key="", api_secret="")
            await loader.initialize(api_key="", api_secret="")
            scanner = MarketScanner(api, loader, rc=ProfileView(profile))
            scan_n = max(coin_pick(profile).n, top_n)
            symbols, _ = await select_symbols(scanner, profile, scan_n)
            break
        except Exception as exc:  # разовый обрыв связи не должен ронять задачу
            await _close_all(api, loader)
            if attempt == ATTEMPTS:
                raise
            logger.warning("Список монет не получен (%s) — повтор", exc)
            await asyncio.sleep(5 * attempt)
    logger.info("Профиль %s: монеты %s…", profile or "—", ", ".join(symbols[:8]))
    try:
        yield loader, symbols
    finally:
        await _close_all(api, loader)


async def _close_all(*clients: Any) -> None:
    for client in clients:
        try:
            await client.close()
        except Exception as exc:
            logger.debug("close failed: %s", exc)
