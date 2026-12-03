<div align="center">

<img src="docs/assets/cover.png" alt="BitbotBY: график с входом, стопом и целью и объяснение, почему бот открыл сделку" width="100%">

Ищет сделки, ставит стоп и цель, ведёт позицию до выхода.<br>
Управление в браузере, в Telegram и на телефоне.

[![CI](https://github.com/deuteriumZzz/BitbotBY/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/deuteriumZzz/BitbotBY/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-2700%2B-4BE08A)](#разработка)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=white)](frontend)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](#запуск)
[![License](https://img.shields.io/badge/license-MIT-8b949e)](LICENSE)

[Запуск](#запуск) · [Как решает](#как-бот-принимает-решение) · [Безопасность](#безопасность) · [Документация](#документация)

</div>

<br>

<img src="docs/assets/screens/terminal.webp" alt="Терминал: баланс, что делает бот и открытые позиции с причиной входа" width="100%">

<p align="center"><sub>График на обложке нарисован, скриншоты сняты в демо-режиме. Это не результаты торговли.</sub></p>

## Возможности

| | |
|---|---|
| 🧠 **Решает как вы выберете** | Стратегии, AI, нейросеть SAC или AI вместе с нейросетью |
| 🔍 **Объясняет сделки** | У каждой позиции видно, почему она открыта и какие шаги прошла |
| 🛡 **Защищает счёт** | Стоп и цель сразу на бирже, дневной лимит убытка, пауза на новостях и при серии потерь |
| 🪙 **Сам выбирает монеты** | Блючипы, альткоины и мемы: списки не пересекаются, пределы настраиваются |
| ⚖️ **Проверяет себя** | Каждый прогноз AI сверяется с ценой, нейросеть получает голос, только когда доказала точность |
| 🔐 **Пускает по приглашению** | Вход через Telegram, у гостя свой кабинет без доступа к вашему боту |

## Приложение

<table>
  <tr>
    <td width="50%"><img src="docs/assets/screens/strategy.webp" alt="Стратегия: живая схема решения от биржи до выхода"></td>
    <td width="50%"><img src="docs/assets/screens/analytics.webp" alt="Аналитика: итог, показатели и разбор, что с ботом"></td>
  </tr>
  <tr>
    <td align="center"><b>Стратегия</b><br><sub>путь монеты от биржи до сделки</sub></td>
    <td align="center"><b>Аналитика</b><br><sub>сколько заработано и почему</sub></td>
  </tr>
</table>

<table>
  <tr>
    <td width="33%"><img src="docs/assets/screens/phone-terminal.webp" alt="Терминал на телефоне"></td>
    <td width="33%"><img src="docs/assets/screens/phone-strategy.webp" alt="Схема стратегии на телефоне"></td>
    <td width="33%"><img src="docs/assets/screens/phone-cabinet.webp" alt="Кабинет: ключ биржи и его права"></td>
  </tr>
  <tr>
    <td align="center"><b>Терминал</b></td>
    <td align="center"><b>Стратегия</b></td>
    <td align="center"><b>Кабинет</b></td>
  </tr>
</table>

## Запуск

Нужны [Docker Desktop](https://www.docker.com/products/docker-desktop/) и Python 3.

```bash
git clone https://github.com/deuteriumZzz/BitbotBY.git && cd BitbotBY
./bitbot start
```

Первая сборка занимает 5–15 минут, потом приложение откроется само. Без терминала: двойной щелчок по
`BitbotBY.command` (macOS) или `BitbotBY.bat` (Windows).

Ключи для начала не нужны. Бот стартует на виртуальном счёте и ждёт, пока вы нажмёте «Запустить».

| | |
|---|---|
| `./bitbot stop` | остановить |
| `./bitbot phone on` | открыть с телефона, в Telegram |
| `./bitbot server --domain=bot.example.com` | поставить на сервер с HTTPS |
| `./bitbot help` | все команды |

## Как бот принимает решение

```mermaid
flowchart LR
    A[Биржа] --> B[Сканер] --> C[Стратегии] --> D{Решение<br>AI · нейросеть}
    N[Новости и Telegram] -.-> D
    D -->|уверенность выше порога| E[Риск] --> F[Ордер] --> G[Выход]
```

Сделка открывается, только если прошла все шаги. Стоп и цель ставятся на бирже сразу, поэтому позиция защищена,
даже если бот выключится.

> [!IMPORTANT]
> Проверки пока не нашли у стратегий, AI и нейросети устойчивого преимущества над рынком.
> Держите бота на виртуальном счёте, пока его не покажет ваша статистика.

## Безопасность

- Ключи лежат только в зашифрованном хранилище, приложение не отдаёт их обратно.
- Ключ Bybit с правом вывода бот не примет.
- Реальные деньги включаются отдельно, с кодовым словом.
- После запуска и сбоя бот не торгует, пока вы не разрешите.
- Видно, где выполнен вход, выйти можно на всех устройствах сразу.

## Разработка

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e "backend[dev]"
./bitbot test     # тесты сервера и приложения
./bitbot lint     # ruff, black, слои, mypy, типы
```

`backend/bitbot` — бот и API на FastAPI · `frontend` — приложение на React · `cli` — запуск и команды

## Документация

| | |
|---|---|
| [Архитектура](docs/ARCHITECTURE.md) | слои, цикл и путь сделки |
| [Настройки](docs/CONFIGURATION.md) | все параметры |
| [Сервер](docs/DEPLOY_SERVER.md) | установка и обновление |
| [Если что-то сломалось](docs/RUNBOOK.md) | порядок действий |
| [Словарь](docs/GLOSSARY.md) | термины простыми словами |

---

<div align="center">
<sub>Торговля криптовалютой связана с риском потерять деньги. BitbotBY не даёт финансовых советов.<br>Лицензия <a href="LICENSE">MIT</a></sub>
</div>
