import numpy as np
import pytest
from test_core import synthetic

from land_painter.data.config import ROLE_SALES, ColumnRef, FileSpec, SalesMapping, parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.land_table import LOT, FlatRate, LandTable
from land_painter.metrics import (
    cod,
    compute,
    cov,
    over_price_sales,
    per_unit_land_evidence,
    ratio_study,
    value_range,
)
from land_painter.neighborhoods import ROOT
from land_painter.sales import DISQUALIFIED
from land_painter.session import Session


def test_ratio_study_known_values():
    study = ratio_study(np.array([90.0, 100.0, 110.0]), np.array([100.0, 100.0, 100.0]))
    assert study.n == 3 and study.median == pytest.approx(1.0)
    assert study.cod == pytest.approx(100 * (0.1 + 0 + 0.1) / 3)
    assert study.prd == pytest.approx(1.0)
    x = np.log2([95.0, 100.0, 105.0])
    assert study.prb == pytest.approx(np.polyfit(x, [-0.1, 0.0, 0.1], 1)[0])


def test_ratio_study_regressive_prd():
    # Low-priced sale over-assessed, high-priced under-assessed -> PRD > 1, PRB < 0
    study = ratio_study(np.array([60.0, 800.0]), np.array([50.0, 1000.0]))
    assert study.prd > 1 and study.prb < 0


def test_undefined_only_when_impossible():
    empty = ratio_study(np.zeros(0), np.zeros(0))
    assert (empty.n, empty.median, empty.cod, empty.prd, empty.prb) == (0, None, None, None, None)
    single = ratio_study(np.array([50.0]), np.array([100.0]))
    assert single.median == 0.5 and single.cod == 0.0 and single.prd == pytest.approx(1.0)
    assert single.prb is None  # a regression needs two sales
    zero = ratio_study(np.array([0.0, 0.0]), np.array([100.0, 200.0]))
    assert zero.median == 0 and zero.cod is None and zero.prd is None and zero.prb is None
    assert cov(np.array([5.0])) is None and cod(np.zeros(0)) is None
    assert cov(np.array([1.0, 3.0])) == pytest.approx(100 * np.std([1, 3], ddof=1) / 2)
    r = value_range(np.array([3.0, 1.0, 2.0]))
    assert (r.n, r.minimum, r.mean, r.maximum) == (3, 1.0, 2.0, 3.0)


@pytest.fixture
def session(tmp_path):
    gdf = synthetic.make_parcels(6)
    gdf["area"] = [100.0, 200.0, 100.0, 400.0, 100.0, 0.0]
    gdf["frontage"] = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    gdf["cost"] = [0.0, 0.0, 50.0, 100.0, 300.0, 0.0]
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    sales = tmp_path / "sales.csv"
    sales.write_text("key,price,date,vacant\n"
                     "P0,1000,2024-01-01,Y\n"   # vacant: 10/area, 100/frontage
                     "P1,2400,2024-01-02,Y\n"   # vacant: 12/area, 240/frontage
                     "P2,250,2024-01-03,N\n"    # improved: residual 200
                     "P3,600,2024-01-04,N\n"    # improved: residual 500
                     "P4,200,2024-01-05,N\n")   # improved: land value will exceed price
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Area": ColumnRef(p, "area"), "Road frontage": ColumnRef(p, "frontage")}
    config.depreciated_cost = [ColumnRef(p, "cost")]
    return Session.new(build_dataset(config))


def everything(session):
    return np.ones(session.layer.n_parcels, dtype=bool)


def test_metrics_without_land_table(session):
    m = compute(session, everything(session))
    assert (m.n_parcels, m.n_vacant, m.n_improved) == (6, 2, 3)
    assert m.ratio.n == 0 and m.ratio.median is None  # no land values yet
    area = next(e for e in m.evidence if e.unit == "Area")
    assert (area.vacant.minimum, area.vacant.mean, area.vacant.maximum) == (10.0, 11.0, 12.0)
    # residuals per sqft: (250-50)/100 = 2, (600-100)/400 = 1.25, (200-300)/100 = -1
    assert (area.residual.minimum, area.residual.maximum) == (pytest.approx(-1.0), pytest.approx(2.0))
    assert area.residuals_dropped == 1  # P4: cost exceeds price
    # 2 vacant and 2 positive residuals are under MIN_SALES: no spreads, no best unit
    assert all(e.vacant_spread is None and e.residual_spread is None and e.score is None for e in m.evidence)
    assert m.best_unit is None and m.weights.vacant_weight is None and m.weights.improved_weight is None
    assert m.allocation_sales == pytest.approx(np.median([1 - 50 / 250, 1 - 100 / 600, 1 - 300 / 200]))
    assert m.allocation_table is None  # needs land values


def test_metrics_with_land_table(session):
    session.set_land_table(ROOT, LandTable("Area", FlatRate(10.0)))
    m = compute(session, everything(session), "Area")
    # ratio study on vacant sales: 1000/1000 and 2000/2400
    assert m.ratio.n == 2 and m.ratio.median == pytest.approx(np.median([1.0, 2000 / 2400]))
    assert m.chd == 0.0  # value per sqft is 10 everywhere (parcel with 0 area is skipped)
    assert m.chd_n == 5
    # built parcels 2, 3, 4: land 1000, 4000, 1000 vs cost 50, 100, 300
    assert m.allocation_table == pytest.approx(np.median([1000 / 1050, 4000 / 4100, 1000 / 1300]))
    # vacant-sales rate: mean(10, 12) = 11 per sqft
    assert m.allocation_vacant == pytest.approx(np.median([1100 / 1150, 4400 / 4500, 1100 / 1400]))
    # land value > price: P2 (1000 > 250), P3 (4000 > 600), P4 (1000 > 200)
    assert (m.over_price, m.over_price_checked) == (3, 5)
    assert over_price_sales(session, everything(session)).tolist() == [2, 3, 4]


def test_disqualified_sales_are_excluded(session):
    session.set_land_table(ROOT, LandTable("Area", FlatRate(10.0)))
    session.set_sale_flags([1, 4], DISQUALIFIED)
    m = compute(session, everything(session), "Area")
    assert (m.n_vacant, m.n_improved, m.ratio.n) == (1, 2, 1)
    assert m.ratio.prb is None  # one sale left
    assert m.over_price == 2


def test_per_unit_land_evidence(session):
    all_parcels = everything(session)
    # vacant price/area: 10, 12; improved residual/area: 2, 1.25, -1
    area = per_unit_land_evidence(session, all_parcels, "Area")
    assert sorted(area.tolist()) == pytest.approx(sorted([10.0, 12.0, 2.0, 1.25, -1.0]))
    # subset mask: only P0 (vacant) and P2 (improved)
    mask = np.zeros(6, dtype=bool)
    mask[[0, 2]] = True
    assert sorted(per_unit_land_evidence(session, mask, "Area").tolist()) == pytest.approx([2.0, 10.0])
    # LOT units are 1, so vacant = price and improved = residual
    lot = per_unit_land_evidence(session, all_parcels, LOT)
    assert sorted(lot.tolist()) == pytest.approx(sorted([1000.0, 2400.0, 200.0, 500.0, -100.0]))
    # disqualified sales drop out
    session.set_sale_flags([0], DISQUALIFIED)
    assert sorted(per_unit_land_evidence(session, all_parcels, "Area").tolist()) == pytest.approx(
        [-1.0, 1.25, 2.0, 12.0])


def test_scope_is_the_given_parcels(session):
    session.set_land_table(ROOT, LandTable(LOT, FlatRate(500.0)))
    mask = np.zeros(6, dtype=bool)
    mask[[0, 2]] = True
    m = compute(session, mask, LOT)
    assert (m.n_parcels, m.n_vacant, m.n_improved) == (2, 1, 1)
    assert m.ratio.median == pytest.approx(0.5)


# --- Precision-weighted unit scoring -------------------------------------------------------

V_AREA = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
V_NOISE = [1.0, 1.05, 0.95, 1.02, 0.98, 1.03]  # vacant: tight around $10/sqft
I_AREA = [150.0, 250.0, 350.0, 450.0, 550.0, 650.0]
I_NOISE = [1.1, 0.9, 1.2, 0.85, 1.0, 1.15]  # improved residuals: looser around $10/sqft
COST = 1000.0


@pytest.fixture
def market(tmp_path):
    n = len(V_AREA) + len(I_AREA) + 1
    gdf = synthetic.make_parcels(n)
    gdf["area"] = V_AREA + I_AREA + [100.0]
    gdf["frontage"] = [10.0, 30.0, 15.0, 40.0, 20.0, 25.0, 35.0, 10.0, 45.0, 20.0, 30.0, 15.0, 10.0]
    gdf["cost"] = [0.0] * len(V_AREA) + [COST] * len(I_AREA) + [5000.0]
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    rows = ["key,price,date,vacant"]
    for i, (a, k) in enumerate(zip(V_AREA, V_NOISE)):
        rows.append(f"P{i},{10 * a * k},2024-01-01,Y")
    for j, (a, k) in enumerate(zip(I_AREA, I_NOISE)):
        rows.append(f"P{len(V_AREA) + j},{COST + 10 * a * k},2024-01-01,N")
    rows.append(f"P{n - 1},2000,2024-01-01,N")  # cost 5000 > price: residual ≤ 0, left out
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Area": ColumnRef(p, "area"), "Road frontage": ColumnRef(p, "frontage")}
    config.depreciated_cost = [ColumnRef(p, "cost")]
    return Session.new(build_dataset(config))


def _log_sd(values) -> float:
    return 100 * float(np.std(np.log(values), ddof=1))


def test_unit_score_is_precision_weighted(market):
    m = compute(market, everything(market))
    by_unit = {e.unit: e for e in m.evidence}
    area = by_unit["Area"]
    v = np.array([10 * k for k in V_NOISE])
    r = np.array([10 * k for k in I_NOISE])
    assert area.vacant_spread == pytest.approx(_log_sd(v))
    assert area.residual_spread == pytest.approx(_log_sd(r))
    assert area.residuals_dropped == 1

    # Each group's noise is its lowest spread across units, and is the same for every unit
    assert m.weights.vacant_noise == pytest.approx(min(e.vacant_spread for e in m.evidence))
    assert m.weights.improved_noise == pytest.approx(min(e.residual_spread for e in m.evidence))
    wv, wi = m.weights.vacant_weight, m.weights.improved_weight
    assert wv == pytest.approx(1 / (m.weights.vacant_noise / 100) ** 2)
    assert wv > wi  # vacant sales are tighter, so each counts for more

    # Score: weighted SD of logs around one shared mean, reliability-weight correction
    x = np.log(np.concatenate([v, r]))
    w = np.concatenate([np.full(len(v), wv), np.full(len(r), wi)])
    mean = (w * x).sum() / w.sum()
    expected = 100 * np.sqrt((w * (x - mean) ** 2).sum() / (w.sum() - (w ** 2).sum() / w.sum()))
    assert area.score == pytest.approx(expected)

    assert m.best_unit == "Area"
    assert all(e.score > area.score for e in m.evidence if e.unit != "Area")


def test_unit_score_from_improved_sales_alone(market):
    # Too few vacant sales: improved sales still pick the unit, at full weight
    market.set_sale_flags([0, 1], DISQUALIFIED)
    m = compute(market, everything(market))
    assert m.weights.vacant_weight is None and m.weights.improved_weight is not None
    assert m.best_unit == "Area"
    for e in m.evidence:  # one group with equal weights: the score is that group's own spread
        assert e.vacant_spread is None
        assert e.score == pytest.approx(e.residual_spread)


def test_a_unit_on_few_parcels_is_not_the_best_unit_however_well_it_fits(tmp_path):
    """A field present only on the sold parcels can fit their prices perfectly; a land table on
    it would still leave every other parcel without land value."""
    from land_painter.metrics import MIN_UNIT_COVERAGE

    sold, extra = len(V_AREA) + len(I_AREA), 20
    gdf = synthetic.make_parcels(sold + extra)
    prices = [10 * a * k for a, k in zip(V_AREA, V_NOISE)] + [COST + 10 * a * k for a, k in zip(I_AREA, I_NOISE)]
    gdf["area"] = V_AREA + I_AREA + [300.0] * extra
    gdf["cost"] = [0.0] * len(V_AREA) + [COST] * len(I_AREA) + [COST] * extra
    # Exactly a tenth of each sale's land: a flawless fit, on the sold parcels only.
    gdf["canal"] = [p / 10 for p in prices[:len(V_AREA)]] + [(p - COST) / 10 for p in prices[len(V_AREA):]] \
        + [0.0] * extra
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    rows = ["key,price,date,vacant"] + [f"P{i},{p},2024-01-01,{'Y' if i < len(V_AREA) else 'N'}"
                                        for i, p in enumerate(prices)]
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Area": ColumnRef(p, "area"), "Canal frontage": ColumnRef(p, "canal")}
    config.depreciated_cost = [ColumnRef(p, "cost")]
    session = Session.new(build_dataset(config))

    m = compute(session, everything(session))
    by_unit = {e.unit: e for e in m.evidence}
    canal, area = by_unit["Canal frontage"], by_unit["Area"]
    assert canal.coverage == pytest.approx(sold / (sold + extra)) and not canal.covers
    assert area.coverage == 1.0 and by_unit["Lot"].covers
    assert canal.score < area.score  # the better fit...
    assert m.best_unit == "Area"  # ...but on too few parcels to suggest

    # Over just the sold parcels it covers them all, and wins on its fit.
    only_sold = np.zeros(sold + extra, dtype=bool)
    only_sold[:sold] = True
    m = compute(session, only_sold)
    assert {e.unit: e for e in m.evidence}["Canal frontage"].coverage >= MIN_UNIT_COVERAGE
    assert m.best_unit == "Canal frontage"


def test_level_gap_between_groups_counts_against_a_unit():
    from land_painter.metrics import weighted_log_spread
    same = weighted_log_spread([(np.array([9.0, 10.0, 11.0]), 1.0), (np.array([9.0, 10.0, 11.0]), 1.0)])
    gap = weighted_log_spread([(np.array([9.0, 10.0, 11.0]), 1.0), (np.array([18.0, 20.0, 22.0]), 1.0)])
    assert gap > same


# --- Ranking candidate adjustment fields ---------------------------------------------------

def test_residual_signal_ranks_the_driving_field(tmp_path):
    from land_painter.data.config import CONTINUOUS
    from land_painter.metrics import residual_signal

    view = np.arange(8, dtype=float)  # 0..7, all distinct
    gdf = synthetic.make_parcels(8)
    gdf["view"] = view
    gdf["noise"] = [3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0]  # unrelated to the residual
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    # A vacant sale on every parcel; price rises with view, so a flat $1000 table
    # increasingly under-values the higher-view parcels.
    rows = ["key,price,date,vacant"] + [f"P{i},{1000 * (1 + 0.1 * v):.0f},2024-01-01,Y" for i, v in enumerate(view)]
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.characteristic_kinds = {f"{p}::view": CONTINUOUS, f"{p}::noise": CONTINUOUS}
    s = Session.new(build_dataset(config))
    s.set_land_table(ROOT, LandTable(LOT, FlatRate(1000.0)))

    signals = residual_signal(s, np.arange(8), s.neighborhoods.neighborhoods[ROOT].table)
    by_label = {sig.label: sig for sig in signals}
    assert "view" in by_label and by_label["view"].n == 8
    top = signals[0]
    assert top.label == "view"                       # the driving field ranks first
    assert top.strength > 0.95 and top.direction == -1  # near-perfect; higher view -> under-valued
    assert by_label["view"].strength > by_label["noise"].strength


def test_residual_signal_needs_a_table_and_sales(session):
    from land_painter.metrics import residual_signal
    # No land table set on this session yet -> nothing to measure residuals against.
    assert residual_signal(session, np.arange(6), None) == []


# --- Per-unit addition fit -----------------------------------------------------------------

def test_weighted_line_recovers_slope_and_respects_weights():
    from land_painter.metrics import weighted_line

    x = np.array([0.0, 1.0, 2.0, 3.0])
    slope, intercept, r2 = weighted_line(x, 7.0 + 2.0 * x, np.ones(4))
    assert (slope, intercept, r2) == pytest.approx((2.0, 7.0, 1.0))
    # An off-line point pulls the fit harder when it carries more weight.
    y = np.array([0.0, 1.0, 2.0, 6.0])
    light = weighted_line(x, y, np.array([1.0, 1.0, 1.0, 1.0]))[0]
    heavy = weighted_line(x, y, np.array([1.0, 1.0, 1.0, 3.0]))[0]
    assert heavy > light
    assert weighted_line(np.ones(3), np.arange(3.0), np.ones(3)) is None  # constant x: no slope


def _frontage_session(tmp_path, frontage, prices):
    from land_painter.data.config import CONTINUOUS

    n = len(frontage)
    gdf = synthetic.make_parcels(n)
    gdf["frontage"] = frontage
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    rows = ["key,price,date,vacant"] + [f"P{i},{price:.0f},2024-01-01,Y" for i, price in enumerate(prices)]
    sales = tmp_path / "sales.csv"
    sales.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.characteristic_kinds = {f"{p}::frontage": CONTINUOUS}
    return Session.new(build_dataset(config)), f"{p}::frontage"


def test_per_unit_fit_finds_the_excess_slope(tmp_path):
    from land_painter.metrics import PerUnitFit, per_unit_fit

    frontage = [40.0, 50.0, 60.0, 80.0, 100.0, 120.0]
    # Market: a $5,000 lot plus $10 per front foot over 50, and the whole group runs $2,000 high.
    prices = [7000 + 10 * max(f - 50, 0) for f in frontage]
    s, key = _frontage_session(tmp_path, frontage, prices)
    table = LandTable(LOT, FlatRate(5000.0))
    fit = per_unit_fit(s, np.arange(6), table, key, 50.0)
    assert isinstance(fit, PerUnitFit)
    assert fit.slope == pytest.approx(10.0)       # the slope is harvested...
    assert fit.intercept == pytest.approx(2000.0)  # ...the level gap is reported, not folded in
    assert fit.large_intercept and fit.n == 6 and fit.r2 == pytest.approx(1.0)
    # Too few sales on the matched parcels: a message instead of a fit.
    assert isinstance(per_unit_fit(s, np.arange(2), table, key, 50.0), str)


def test_per_unit_fit_weights_known_good_sales(tmp_path):
    from land_painter.metrics import per_unit_fit
    from land_painter.sales import KNOWN_GOOD

    frontage = [0.0, 10.0, 20.0, 30.0, 40.0]
    prices = [1000, 1100, 1200, 1300, 2000]  # $10/ft except the last sale
    s, key = _frontage_session(tmp_path, frontage, prices)
    table = LandTable(LOT, FlatRate(1000.0))
    plain = per_unit_fit(s, np.arange(5), table, key, 0.0).slope
    s.set_sale_flags(np.array([4]), KNOWN_GOOD)
    weighted = per_unit_fit(s, np.arange(5), table, key, 0.0)
    assert weighted.slope > plain and weighted.n_known_good == 1
