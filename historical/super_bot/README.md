# Super Bot – Unified Autonomous Quantitative Crypto Futures System

**Location:** `D:\raman\Trading-final\Trading\data\historical\super_bot`  
**Mode:** Localhost Research & Paper Trading (`DRY_RUN=True`, Live Execution Disabled)

## Architecture (4 Unified Engines)
1. **Engine 1 – Intelligent Market Scanner** (`superbot/engine_scanner.py`): Evaluates eligible coins with coin-specific validated strategies, BTC regime/correlation, wick ratios, and HTF confirmation.
2. **Engine 2 – Independent Trade Supervisor** (`superbot/engine_supervisor.py`): Absolute veto authority enforcing R:R, margin/exposure caps, correlation limits, wick-trap rejection, and post-cost net expectancy.
3. **Engine 3 – Execution & Position Manager** (`superbot/engine_execution.py`): Paper-first position tracking, breakeven lock, duplicate prevention, zero martingale/averaging down.
4. **Engine 4 – Discovery & Evolution** (`superbot/optimizer.py`, `superbot/engine_evolution.py`): Progressive `1k -> 100k` strategy search with Optuna Bayesian refinement, 70/30 In-Sample/Out-of-Sample Walk-Forward validation, rolling health monitoring, and version rollback.

## Local Database & CSV Dataset
- **MariaDB (`127.0.0.1:3307`, `superbot_db`)** via WampServer64 (`C:\wamp64\bin\mariadb\mariadb11.4.9`).
- **Historical CSVs**: Reads directly from parent directory `..\` (`D:\raman\Trading-final\Trading\data\historical`, 600 CSVs / 118 coins).

## How to Run Locally
1. Double-click `start_superbot.bat` (or run `python app.py` inside this folder).
2. Open `http://127.0.0.1:8500` in your browser.
3. Run verification tests anytime via `python verify_superbot.py`.
