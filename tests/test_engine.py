"""End-to-end pipeline: robustness to hostile input, quote round-trips, determinism."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.datagen import generate_bond_rows, market_dict
from bondengine.engine import price_portfolio
from bondengine.io import load_market, market_from_dict, read_rows
from bondengine.issuance import run_issue

ROOT = Path(__file__).resolve().parents[1]
MARKET = market_from_dict(market_dict())
FIELDS = ["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count", "bdc",
          "calendar", "eom", "redemption", "first_coupon_date", "yield_convention", "settlement_date",
          "curve", "quote_type", "quote_value"]


def test_sample_portfolio_prices_and_rejects_cleanly():
    rows = read_rows(ROOT / "data" / "sample_bonds.csv")
    res = price_portfolio(rows, load_market(ROOT / "data" / "market.json"))
    assert len(res) == len(rows)
    assert [r["bond_id"] for r in res] == [r["bond_id"] for r in rows]  # input order preserved
    ok = [r for r in res if r["status"] == "OK"]
    bad = [r for r in res if r["status"] == "ERROR"]
    assert len(ok) > 0.95 * len(rows)
    assert all(r["error"] for r in bad)


def test_quotes_round_trip_through_solver():
    rows = generate_bond_rows(400, seed=11, error_rate=0.0)
    res = price_portfolio(rows, MARKET)
    for row, r in zip(rows, res):
        assert r["status"] == "OK", r
        q = row["quote_type"]
        if q == "CLEAN_PRICE":
            assert float(r["clean_price"]) == pytest.approx(float(row["quote_value"]), abs=1e-8)
        elif q == "DIRTY_PRICE":
            assert float(r["dirty_price"]) == pytest.approx(float(row["quote_value"]), abs=1e-8)
        elif q == "YIELD":
            assert float(r["ytm_pct"]) == pytest.approx(float(row["quote_value"]), abs=1e-9)
        elif q == "SPREAD_BP":
            assert float(r["z_spread_bp"]) == pytest.approx(float(row["quote_value"]), abs=1e-5)
        else:  # fair value on curve: priced at zero spread
            assert float(r["z_spread_bp"]) == pytest.approx(0.0, abs=1e-5)
            assert float(r["clean_price"]) == pytest.approx(float(r["curve_fair_clean"]), abs=1e-8)
        assert float(r["clean_price"]) == pytest.approx(float(r["dirty_price"]) - float(r["accrued"]), abs=1e-9)


junk = st.one_of(st.text(max_size=12), st.sampled_from(["", "nan", "inf", "-1", "1e308", "2024-02-30",
                                                         "2024-13-01", "0", "12", "ACT/ACT", "CLEAN_PRICE"]))


@given(st.lists(st.fixed_dictionaries({f: junk for f in FIELDS}), min_size=1, max_size=8))
def test_hostile_rows_never_crash_the_batch(rows):
    res = price_portfolio(rows, MARKET)
    assert len(res) == len(rows)
    assert all(r["status"] in ("OK", "ERROR") for r in res)


def test_issue_flow_allots_exactly():
    spec = json.loads((ROOT / "data" / "sample_issue.json").read_text())
    res = run_issue(spec, read_rows(ROOT / "data" / "sample_bids.csv"), MARKET)
    assert res.allotment.total_allotted == spec["issue_size_units"]
    assert res.elasticity is not None and res.elasticity.elasticity < 0  # demand falls as price rises


def test_cli_output_is_byte_identical_across_processes(tmp_path):
    digests = []
    for i in range(2):
        out = tmp_path / f"r{i}.csv"
        subprocess.run([sys.executable, "-m", "bondengine", "price", "--out", str(out)],
                       cwd=ROOT, check=True, capture_output=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                                       "PYTHONHASHSEED": str(i),
                                                                       "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")})
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
        with open(out, newline="") as fh:
            assert next(csv.reader(fh))[0] == "bond_id"
    assert digests[0] == digests[1]
