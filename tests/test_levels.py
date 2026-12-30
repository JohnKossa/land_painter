"""Proposing levels for a region: own sales, an anchor from the roll, and leave-one-out to weigh them."""

import math

import numpy as np
import pytest
from test_core import synthetic

from land_painter.data.config import ROLE_SALES, ColumnRef, FileSpec, SalesMapping, parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.land_table import FlatRate, LandTable
from land_painter.levels import K_CANDIDATES, REGION, ROLL, _blend, loo_medians, propose_levels, standard_errors
from land_painter.metrics import IMPROVED, VACANT
from land_painter.session import Session

HOODS = 12
PER = 20
N = HOODS * PER


def make(tmp_path, noise: float, roll_error: float, sales_per=None, roll: bool = True, seed: int = 3) -> Session:
    """12 neighborhoods of 20 parcels, each with its own true rate per unit of size. The roll
    booked 80% of each true rate, give or take ``roll_error``; vacant sales scatter by ``noise``."""
    rng = np.random.default_rng(seed)
    hood = np.repeat(np.arange(HOODS), PER)
    true = np.exp(rng.normal(np.log(3.0), 0.35, HOODS))  # dollars per unit, by neighborhood
    size = rng.uniform(4_000, 12_000, N).round()
    gdf = synthetic.make_parcels(N)
    gdf["size"], gdf["nbhd"] = size, [f"H{h:02d}" for h in hood]
    gdf["roll_land"] = (0.8 * true * np.exp(rng.normal(0, roll_error, HOODS)))[hood] * size
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    sales_per = sales_per or [PER] * HOODS
    rows = ["key,price,date,vacant"]
    for h in range(HOODS):
        for i in np.flatnonzero(hood == h)[:sales_per[h]]:
            rows.append(f"P{i},{true[h] * size[i] * np.exp(rng.normal(0, noise)):.2f},2024-01-01,Y")
    path = tmp_path / "sales.csv"
    path.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(path), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Size": ColumnRef(p, "size")}
    config.neighborhood = ColumnRef(p, "nbhd")
    if roll:
        config.roll_land_value = [ColumnRef(p, "roll_land")]
    session = Session.new(build_dataset(config))  # the neighborhoods are 1..12
    session.true = true
    return session


SHAPE = LandTable("Size", FlatRate(1.0))  # the level is then the rate itself
ALL = list(range(1, HOODS + 1))


def propose(session, **kwargs):
    return propose_levels(session, ALL, VACANT, lambda g: SHAPE, **kwargs)


def test_the_median_of_the_others():
    values = np.array([5.0, 1.0, 3.0, 9.0])
    expected = [np.median(np.delete(values, i)) for i in range(4)]
    np.testing.assert_allclose(loo_medians(values), expected)
    odd = np.array([2.0, 8.0, 4.0, 6.0, 10.0])
    np.testing.assert_allclose(loo_medians(odd), [np.median(np.delete(odd, i)) for i in range(5)])
    assert np.isnan(loo_medians(np.array([7.0]))).all() and len(loo_medians(np.zeros(0))) == 0
    rng = np.random.default_rng(0)
    many = rng.normal(size=37)
    np.testing.assert_allclose(loo_medians(many), [np.median(np.delete(many, i)) for i in range(37)])


def test_the_blend_is_weighted_by_the_sale_count():
    own, anchor = np.array([4.0, 4.0, np.nan]), np.array([1.0, 1.0, 1.0])
    n = np.array([5, 20, 0])
    np.testing.assert_allclose(_blend(own, anchor, n, 5.0), [2.0, 4 ** 0.8, 1.0])  # half weight at k sales
    np.testing.assert_allclose(_blend(own, anchor, n, 0.0), [4.0, 4.0, 1.0])  # sales only, where there are any
    np.testing.assert_allclose(_blend(own, anchor, n, math.inf), [1.0, 1.0, 1.0])  # the anchor only


def test_plenty_of_clean_sales_and_the_levels_follow_the_sales(tmp_path):
    session = make(tmp_path, noise=0.03, roll_error=0.3)
    proposal = propose(session)
    assert proposal.problem is None and proposal.n == N and proposal.anchor == ROLL and not proposal.k_given
    assert proposal.k <= 2  # the roll is a poor guide here and the sales are tight: lean on the sales
    for found in proposal.levels:
        assert found.n == PER and found.level == pytest.approx(session.true[found.neighborhood - 1], rel=0.05)
        assert found.weight > 0.9 and found.own == pytest.approx(found.level, rel=0.05)
    assert proposal.shift == pytest.approx(1 / 0.8, rel=0.15)  # the market against the roll, across the set
    assert [s.k for s in proposal.scores] == list(K_CANDIDATES)
    assert proposal.score().loo_cod == min(s.loo_cod for s in proposal.scores)
    anchor_only = proposal.scores[-1]
    assert math.isinf(anchor_only.k) and anchor_only.loo_cod > 3 * proposal.score().loo_cod


def test_noisy_sales_and_a_good_roll_and_the_levels_lean_on_the_roll(tmp_path):
    session = make(tmp_path, noise=0.45, roll_error=0.02, sales_per=[3] * HOODS)
    proposal = propose(session)
    assert proposal.k >= 10  # three noisy sales each: the anchor predicts held-out sales better
    sales_only = proposal.scores[0]
    assert sales_only.k == 0 and sales_only.loo_cod > proposal.score().loo_cod
    assert sales_only.cod < sales_only.loo_cod  # in-sample flatters: each sale helped set its own level
    errors = [abs(math.log(f.level / session.true[f.neighborhood - 1])) for f in proposal.levels]
    own = [abs(math.log(f.own / session.true[f.neighborhood - 1])) for f in proposal.levels]
    assert np.mean(errors) < np.mean(own)  # and the blended levels are nearer the truth than the raw ones
    assert all(f.roll is not None and f.anchor == pytest.approx(f.roll * proposal.shift) for f in proposal.levels)


def test_a_neighborhood_without_sales_takes_its_anchor(tmp_path):
    per = [PER] * HOODS
    per[4], per[7] = 0, 1
    session = make(tmp_path, noise=0.1, roll_error=0.05, sales_per=per)
    proposal = propose(session)
    none, one = proposal.levels[4], proposal.levels[7]
    assert (none.n, none.own, none.weight) == (0, None, 0.0) and none.level == none.anchor
    assert none.level == pytest.approx(session.true[4], rel=0.2)  # the roll's level, moved by the market's shift
    assert one.n == 1 and 0 <= one.weight <= 1
    given = propose(session, k=5.0)
    assert given.k == 5.0 and given.k_given and given.levels[7].weight == pytest.approx(1 / 6)
    odd = propose(session, k=7.0)  # a k that isn't a candidate is scored too
    assert odd.k == 7.0 and odd.score().k == 7.0 and len(odd.scores) == len(K_CANDIDATES) + 1


def test_without_a_roll_the_region_is_the_anchor(tmp_path):
    session = make(tmp_path, noise=0.2, roll_error=0.0, roll=False)
    proposal = propose(session)
    assert proposal.anchor == REGION and proposal.shift is None
    assert len({f.anchor for f in proposal.levels}) == 1 and all(f.roll is None for f in proposal.levels)
    assert propose(session, anchor=REGION).anchor == REGION


def test_what_cannot_be_proposed_is_said(tmp_path):
    session = make(tmp_path, noise=0.1, roll_error=0.1, sales_per=[1, 1, 1] + [0] * 9)
    thin = propose(session)
    assert thin.levels == [] and "Only 3 vacant sales in the whole set" in thin.problem
    none = propose_levels(session, ALL, VACANT, lambda g: None)
    assert none.skipped == ALL and "no structure was given" in none.problem
    improved = propose_levels(session, ALL, IMPROVED, lambda g: SHAPE)
    assert "Only 0 improved sales" in improved.problem
    with pytest.raises(ValueError):
        propose_levels(session, ALL, "resale", lambda g: SHAPE)


# --- The margin: how far off a level could be, with no line drawn at a number of sales ---------------------


def errors_for(sales: list[np.ndarray], population, k: float, anchors=None):
    """The standard errors for neighborhoods whose sales say these levels."""
    group = np.concatenate([np.full(len(s), g, dtype=np.int64) for g, s in enumerate(sales)])
    own = np.array([np.median(s) if len(s) else np.nan for s in sales])
    anchors = np.full(len(sales), 3.0) if anchors is None else np.asarray(anchors, dtype=float)
    return standard_errors(np.concatenate(sales), group, own, anchors, np.asarray(population), k)


def test_the_margin_follows_count_scatter_and_share_of_the_neighborhood():
    rng = np.random.default_rng(5)

    def drawn(n: int, noise: float) -> np.ndarray:
        return 3.0 * np.exp(rng.normal(0, noise, n))

    sales = [drawn(40, 0.2), drawn(10, 0.2), drawn(40, 0.5), drawn(40, 0.2), drawn(1, 0.2), np.zeros(0)]
    population = [10_000, 10_000, 10_000, 50, 10_000, 10_000]
    errors, scatter, anchor = errors_for(sales, population, k=0.0)  # sales only, so each margin is its sales' own
    many, few, noisy, mostly_sold, lone, none = errors
    assert few == pytest.approx(2 * many, rel=0.5)  # a quarter of the sales, about twice the error
    assert noisy == pytest.approx(2.5 * many, rel=0.4)  # the same count, disagreeing more
    assert mostly_sold == pytest.approx(many * math.sqrt(1 - 40 / 50), rel=0.4)  # 40 of 50 parcels: little unseen
    assert scatter == pytest.approx(0.25, rel=0.3)  # the set's typical scatter of a sale about its level
    assert lone == pytest.approx(1.2533 * scatter, rel=1e-3)  # one sale can't say how much sales disagree: the set does
    assert none == anchor and anchor > 0  # nothing but the anchor to go on

    sold_out, _, _ = errors_for([drawn(8, 0.2), drawn(8, 0.2)], [8, 6], k=0.0)
    assert list(sold_out) == [0.0, 0.0]  # every parcel sold (or resold): nothing left to be wrong about

    # Leaning on the anchor trades the sales' error for the anchor's, by the blend's weight.
    blended, _, anchor = errors_for(sales, population, k=10.0)
    weight = 10 / 20
    assert blended[1] == pytest.approx(math.hypot(weight * few, (1 - weight) * anchor))
    assert blended[5] == anchor
    anchor_only, _, anchor = errors_for(sales, population, k=math.inf)
    assert all(e == anchor for e in anchor_only)


def test_the_anchor_margin_is_how_far_levels_sit_from_their_anchors():
    rng = np.random.default_rng(8)
    true = 3.0 * np.exp(rng.normal(0, 0.3, 30))  # the neighborhoods' levels are 30% from the anchor, typically
    tight = [t * np.exp(rng.normal(0, 0.02, 25)) for t in true]
    _, _, anchor = errors_for(tight, [10_000] * 30, k=5.0)
    assert anchor == pytest.approx(0.3, rel=0.4)
    # Sales that scatter widely make own levels sit far from a *good* anchor too; that part is the
    # sales' error and is taken out, so thin noisy neighborhoods don't make the anchor look bad.
    noisy = [3.0 * np.exp(rng.normal(0, 0.5, 3)) for _ in range(30)]
    _, _, good = errors_for(noisy, [10_000] * 30, k=5.0)
    assert good < 0.2
    # Two lone sales: nothing says how much sales disagree, so their own margins can't be said.
    errors, scatter, _ = errors_for([np.array([2.0]), np.array([4.0])], [100, 100], k=0.0)
    assert math.isnan(scatter) and np.isnan(errors).all()


def test_proposals_carry_a_margin(tmp_path):
    per = [PER] * HOODS
    per[2], per[4], per[7] = 6, 0, 1
    session = make(tmp_path, noise=0.2, roll_error=0.1, sales_per=per)
    proposal = propose(session, k=2.0)
    full, some, none, one = (proposal.levels[i] for i in (0, 2, 4, 7))
    assert all(f.parcels == PER for f in proposal.levels)  # no cost mapped: every parcel is in the vacant market
    assert none.error == proposal.anchor_error and none.margin == proposal.anchor_margin
    # All 20 parcels sold: what is left is the anchor's share of the blend.
    assert full.error == pytest.approx((2 / 22) * proposal.anchor_error)
    assert full.margin < some.margin < one.margin
    assert proposal.scatter == pytest.approx(0.2, rel=0.4) and 0 < full.margin < 0.1
    assert some.margin == pytest.approx(math.exp(2 * some.error) - 1)
    thin = propose(make(tmp_path, noise=0.1, roll_error=0.1, sales_per=[1, 1, 1] + [0] * 9))
    assert thin.levels == [] and thin.scatter is None and thin.anchor_margin is None


# --- The tools ------------------------------------------------------------------------------------------


def run(session, tool, /, **arguments):
    from land_painter.mcp import tools
    from land_painter.mcp.tools import Context

    return tools.call(tools.spec(tool), Context(session), arguments)


def test_propose_levels_tool(tmp_path):
    from land_painter.mcp.server import ToolError

    per = [PER] * HOODS
    per[4] = 0
    session = make(tmp_path, noise=0.1, roll_error=0.05, sales_per=per)
    before = (session.revision, session.land_values.copy())
    expected = propose(session)
    result = run(session, "propose_levels", neighborhoods=ALL, table={"unit": "Size"})
    vacant = result["vacant"]
    assert vacant["problem"] is None and vacant["sales"] == expected.n and vacant["anchor"] == "roll"
    assert vacant["k"] == expected.k and vacant["k_chosen_by"] == "leave_one_out"
    assert vacant["shift"] == round(expected.shift, 4)
    table = vacant["k_table"]
    assert [row["k"] for row in table] == [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, None]  # null: the anchor only
    best = min(table, key=lambda row: row["leave_one_out_cod"])
    assert best["k"] == vacant["k"] and all(row["in_sample_cod"] <= row["leave_one_out_cod"] + 1 for row in table)
    assert "Only 0 improved sales" in result["improved"]["problem"] and result["improved"]["k"] is None

    rows = result["neighborhoods"]
    assert (result["total"], len(rows), result["not_levelled"]) == (HOODS, HOODS, 0)
    for row, level in zip(rows, expected.levels):
        assert (row["id"], row["solves"], row["improved"]) == (level.neighborhood, "rate", None)
        assert row["vacant"] == {"sales": level.n, "own": None if level.own is None else round(level.own, 4),
                                 "anchor": round(level.anchor, 4), "weight": round(level.weight, 3),
                                 "level": round(level.level, 4), "margin": round(level.margin, 3)}
        assert row["roll"] == round(level.roll, 4)
    assert rows[4]["vacant"]["sales"] == 0 and rows[4]["vacant"]["level"] == rows[4]["vacant"]["anchor"]
    assert rows[4]["vacant"]["margin"] == vacant["anchor_margin"] == round(expected.anchor_margin, 3)
    assert result["improved"]["anchor_margin"] is None
    assert session.revision == before[0]
    np.testing.assert_array_equal(session.land_values, before[1])

    # The levels are what a batch takes: under them the region's median ratio is on target.
    edits = [{"neighborhood": row["id"], "table": "flat", "rate": row["vacant"]["level"]} for row in rows]
    previewed = run(session, "preview_land_tables", tables={"flat": {"unit": "Size"}}, edits=edits)
    assert previewed["valid"] and previewed["pooled"]["after"]["median"] == pytest.approx(1.0, abs=0.03)

    given = run(session, "propose_levels", neighborhoods=ALL, table={"unit": "Size"}, k=0, anchor="region",
                limit=3, offset=2)
    assert given["vacant"]["k"] == 0 and given["vacant"]["k_chosen_by"] == "given"
    assert given["vacant"]["anchor"] == "region" and given["vacant"]["shift"] is None
    assert [row["id"] for row in given["neighborhoods"]] == [3, 4, 5] and given["total"] == HOODS
    assert given["neighborhoods"][0]["vacant"]["weight"] == 1.0  # sales only
    with pytest.raises(ToolError, match="k must be a number, 0 or more"):
        run(session, "propose_levels", neighborhoods=ALL, k=-1)
    with pytest.raises(ToolError, match="nothing to level"):
        run(session, "propose_levels", name_contains="zzz")


def test_propose_levels_for_tables_already_applied(tmp_path):
    from land_painter.land_table import MarginalRate

    session = make(tmp_path, noise=0.1, roll_error=0.05)
    session.set_land_table(1, LandTable("Size", FlatRate(2.0)))
    curve = MarginalRate((3.0, 1.0), (8_000,))
    session.set_land_table(2, LandTable("Size", curve))
    result = run(session, "propose_levels", neighborhoods=[1, 2, 3])
    assert result["not_levelled"] == 1 and result["total"] == 2  # 3 has no table and none was given
    flat, marginal = result["neighborhoods"]
    assert (flat["solves"], flat["current"]) == ("rate", 2.0) and flat["vacant"]["level"] == pytest.approx(
        session.true[0], rel=0.1)
    assert (marginal["solves"], marginal["current"]) == ("scale", 1.0)  # its curve as it stands, and how far to move it
    applied = run(session, "preview_land_tables", show="all",
                  edits=[{"neighborhood": 2, "scale": marginal["vacant"]["level"]}])
    assert applied["valid"] and applied["neighborhoods"][0]["median"] == pytest.approx(1.0, abs=0.05)
    assert not any("Two markets" in note for note in result["notes"])  # only one market had anything to say


def test_replicate_roll(tmp_path):
    from land_painter.size_fit import replicate_roll

    session = make(tmp_path, noise=0.1, roll_error=0.05)
    found = replicate_roll(session, ALL, breakpoints=1)
    assert [r.unit for r in found] == ["Size", "Lot"]  # the roll was booked per unit of size: best first
    size, lot = found
    assert size.n == N and size.cod == pytest.approx(0, abs=1e-6) and size.fit.rate.breakpoints == ()
    assert set(size.fit.levels) == set(ALL)  # one shape, a level for each neighborhood
    assert lot.fit is None and lot.flat_cod > 10  # one value per lot misses the roll by the spread of sizes

    result = run(session, "replicate_roll", neighborhoods=ALL, breakpoints=1)
    assert (result["neighborhoods"], result["best_unit"], result["problem"]) == (HOODS, "Size", None)
    by_unit = {u["unit"]: u for u in result["units"]}
    assert by_unit["Size"]["cod"] == 0 and by_unit["Size"]["rate"]["type"] == "marginal"
    assert by_unit["Size"]["parcels"] == N and by_unit["Lot"]["rate"] is None and by_unit["Lot"]["cod"] > 10
    one = run(session, "replicate_roll", neighborhoods=[3])
    assert one["best_unit"] == "Size" and one["units"][0]["flat_rate"] == pytest.approx(
        np.median(session.dataset.float_column("roll_land_value")[40:60] / session.dataset.unit_values("Size")[40:60]))


def test_replicate_roll_puts_units_on_few_parcels_last(tmp_path, monkeypatch):
    from land_painter import size_fit

    session = make(tmp_path, noise=0.1, roll_error=0.05)
    real = size_fit.unit_coverage
    monkeypatch.setattr(size_fit, "unit_coverage",  # pretend Size is blank on most parcels
                        lambda dataset, unit, parcels: 0.5 if unit == "Size" else real(dataset, unit, parcels))
    found = size_fit.replicate_roll(session, ALL, breakpoints=1)
    assert [(r.unit, r.covers) for r in found] == [("Lot", True), ("Size", False)]
    assert found[1].cod < found[0].cod  # Size still fits the roll better; it just can't be suggested
    result = run(session, "replicate_roll", neighborhoods=ALL, breakpoints=1)
    assert result["best_unit"] == "Lot"
    assert {u["unit"]: u["parcel_coverage"] for u in result["units"]} == {"Lot": 1.0, "Size": 0.5}


def test_replicate_roll_without_a_roll(tmp_path):
    session = make(tmp_path, noise=0.1, roll_error=0.0, roll=False)
    result = run(session, "replicate_roll", neighborhoods=ALL)
    assert result["units"] == [] and result["best_unit"] is None and "No previous roll" in result["problem"]
