"""Run the whole volatility study end to end.

Usage (from this directory):
    python run_study.py

Prints the sample, the walk-forward split, the leaderboard and the
Diebold-Mariano test. Takes about a minute: the five heavy model fits
run in parallel processes.
"""
import time

from volforecast.config import CFG, test_start_index
from volforecast.data import load_returns
from volforecast.evaluate import build_leaderboard, dm_vs_best_baseline
from volforecast.pipeline import run_all_forecasts


def main():
    t0 = time.perf_counter()

    r = load_returns(CFG)
    ts = test_start_index(r, CFG)
    print(f"{len(r)} daily returns, {r.index[0].date()} to {r.index[-1].date()}")
    print(f"train {ts} days (to {r.index[ts-1].date()})   "
          f"test {len(r)-ts} days ({r.index[ts].date()} to {r.index[-1].date()})\n")

    forecasts = run_all_forecasts(r, CFG)

    leaderboard = build_leaderboard(forecasts, r, CFG)
    print("\n" + leaderboard.round(6).to_string())

    best, ref, stat, p = dm_vs_best_baseline(forecasts, leaderboard, r, CFG)
    print(f"\nDM: {best} vs {ref}  (QLIKE)  stat={stat:.3f}  p={p:.4f}")
    print(f"-> {'significant' if p < 0.05 else 'NOT significant'} at 5% "
          f"({best if stat < 0 else ref} better)")

    print(f"\ntotal wall clock: {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":       # required: the parallel pool re-imports this file
    main()
