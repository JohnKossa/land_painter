"""The MCP tools against plain sessions: no event loop, no server.

Each metric tool is checked against the core function the UI uses, so the model and the human
can't drift apart; every result is checked against the tool's own output schema.
"""

import json

import numpy as np
import pytest
from mcp_fixtures import age_key, lake_table, parcel_only_session, rich_session, view_key

from land_painter.land_table import ADD, MULTIPLY, FlatRate, LandTable
from land_painter.mcp import serialize, tools, validate
from land_painter.mcp.server import ToolError
from land_painter.mcp.tools import Context
from land_painter.metrics import (
    compute,
    guess_addition,
    guess_multiplier,
    neighborhood_table,
    per_unit_fit,
    preview,
    residual_signal,
)
from land_painter.neighborhoods import ROOT
from land_painter.sales import DISQUALIFIED
from land_painter.spatial import residual_autocorrelation

A, B = 1, 2  # the imported neighborhoods


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


def run(session, name, **arguments):
    return tools.call(tools.spec(name), Context(session), arguments)


def lake_json(session, rate=2.0, amount=1.2):
    return {"unit": "Area", "rate": {"type": "flat", "rate": rate}, "adjustments": [
        {"name": "Lake", "condition": {"terms": [{"field": view_key(session), "op": "in", "values": ["LAKE"]}]},
         "kind": "multiply", "amount": amount}]}


# --- Every tool: schemas and read-only --------------------------------------------------------


def representative_calls(session, rich: bool) -> list[tuple[str, dict]]:
    """A call of every tool that is valid for the session."""
    calls = [
        ("get_session", {}), ("list_fields", {}), ("list_neighborhoods", {}),
        ("list_neighborhoods", {"parent": 0, "name_contains": "a", "limit": 1}),
        ("get_neighborhood", {"neighborhood": 0}), ("get_metrics", {}), ("get_metrics", {"neighborhood": 0}),
        ("get_spatial_clustering", {"neighborhood": 0}), ("list_neighborhood_metrics", {}),
        ("list_compare_attributes", {}),
        ("compare_neighborhoods", {"attribute": "land", "groups": [{"neighborhood": 0}], "histogram": True}),
        ("split_check", {}), ("query_parcels", {"limit": 3}), ("get_parcel", {"key": "P1"}), ("query_sales", {}),
        ("preview_land_table", {"neighborhood": 0, "table": None}),
        ("preview_land_table", {"neighborhood": 0, "table": {"unit": "Lot", "rate": {"type": "flat", "rate": 5}}}),
        ("preview_land_table", {"neighborhood": 0, "table": {"unit": "Furlongs", "rate": {"rate": 1}}}),
        ("rank_adjustment_candidates", {"neighborhood": 0}),
    ]
    if rich:
        lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
        calls += [
            ("get_neighborhood", {"neighborhood": A}), ("get_metrics", {"neighborhood": A}),
            ("get_metrics", {"neighborhood": B}), ("get_spatial_clustering", {"neighborhood": A}),
            ("list_neighborhood_metrics", {"sort_by": "cod", "descending": True, "min_sales": 1}),
            ("describe_field", {"field": "view"}), ("describe_field", {"field": "age", "neighborhood": A}),
            ("describe_field", {"field": "unit:Area"}),
            ("compare_neighborhoods", {"attribute": "char:" + view_key(session),
                                       "groups": [{"neighborhood": A}, {"neighborhood": B}]}),
            ("compare_neighborhoods", {"attribute": "Sale price", "population": "sales", "log": True,
                                       "histogram": True,
                                       "groups": [{"neighborhood": A}, {"neighborhood": A, "scope": "rest_of_parent"},
                                                  {"neighborhood": 0, "scope": "subtree"}]}),
            ("split_check", {"group_by": "session", "unit": "Lot"}),
            ("query_parcels", {"neighborhood": A, "filter": lake, "fields": ["age", "Area"], "limit": 5}),
            ("query_parcels", {"keys": ["P3", "nope"], "neighborhood": 0, "include_children": True}),
            ("get_parcel", {"key": "P0"}),
            ("query_sales", {"neighborhood": A, "type": "vacant", "sort_by": "ratio", "descending": True}),
            ("query_sales", {"over_price": True, "flag": "unflagged", "sort_by": "date"}),
            ("query_sales", {"parcel": "P1"}),
            ("preview_land_table", {"neighborhood": A, "table": lake_json(session, 2.5)}),
            ("rank_adjustment_candidates", {"neighborhood": A, "limit": 3,
                                            "table": {"unit": "Area", "rate": {"rate": 2}}}),
            ("suggest_adjustment_amount", {"neighborhood": A, "condition": lake, "kind": "multiply",
                                           "base_table": {"unit": "Area", "rate": {"rate": 2}}}),
            ("suggest_adjustment_amount", {"neighborhood": A, "condition": lake, "kind": "add"}),
            ("suggest_adjustment_amount", {"neighborhood": A, "condition": lake, "kind": "add", "per": "Area",
                                           "above": 6000}),
            ("check_adjustment_against_market", {"neighborhood": A, "adjustment": 0}),
            ("check_adjustment_against_market", {"neighborhood": A, "condition": lake, "scope": "neighborhood",
                                                 "controls": ["age", "unit:Area"], "per": None,
                                                 "table": lake_json(session, 3.0)}),
        ]
    return calls


@pytest.mark.parametrize("rich", [True, False])
def test_every_tool_result_fits_its_schema_and_changes_nothing(tmp_path, rich):
    jsonschema = pytest.importorskip("jsonschema")
    session = rich_session(tmp_path) if rich else parcel_only_session(tmp_path)
    calls = representative_calls(session, rich)
    if rich:
        assert {name for name, _ in calls} == {spec.name for spec in tools.SPECS if spec.read_only}  # all of them
    before = (session.revision, session.journal.length, session.land_values.copy())
    for name, arguments in calls:
        spec = tools.spec(name)
        jsonschema.Draft202012Validator.check_schema(spec.input_schema)
        jsonschema.Draft202012Validator.check_schema(spec.output_schema)
        jsonschema.validate(arguments, spec.input_schema)
        result = run(session, name, **arguments)
        json.dumps(result, allow_nan=False)  # NaN must never reach the wire
        jsonschema.validate(result, spec.output_schema)
        assert result["revision"] == session.revision
    assert (session.revision, session.journal.length) == before[:2]
    np.testing.assert_array_equal(session.land_values, before[2])


def test_tool_names_and_descriptions_are_unique_and_present():
    names = [spec.name for spec in tools.SPECS]
    assert len(names) == len(set(names)) == 21
    assert all(len(spec.description) > 40 for spec in tools.SPECS)
    listed = tools.mcp_tools(lambda: None)
    assert [t.name for t in listed] == names and all(t.output_schema for t in listed)


def test_bad_arguments_are_explained(session):
    with pytest.raises(ToolError, match="no argument nbhd"):
        run(session, "get_neighborhood", nbhd=1)
    with pytest.raises(ToolError, match="needs neighborhood"):
        run(session, "get_neighborhood")
    with pytest.raises(ToolError, match="no neighborhood 99"):
        run(session, "get_neighborhood", neighborhood=99)
    with pytest.raises(ToolError, match="whole number"):
        run(session, "get_neighborhood", neighborhood="A")
    with pytest.raises(ToolError, match="whole number"):
        run(session, "get_neighborhood", neighborhood=True)
    with pytest.raises(ToolError, match="limit"):
        run(session, "query_parcels", limit=0)
    with pytest.raises(ToolError, match="not a known field"):
        run(session, "describe_field", field="colour")
    with pytest.raises(ToolError, match="no parcel"):
        run(session, "get_parcel", key="nope")
    with pytest.raises(ToolError, match="sort_by must be one of"):
        run(session, "list_neighborhood_metrics", sort_by="vibes")
    with pytest.raises(ToolError, match="per sale"):
        run(session, "compare_neighborhoods", attribute="price", groups=[{"neighborhood": A}])
    with pytest.raises(ToolError, match="continuous field"):  # a filter error, from validate
        run(session, "query_parcels", filter={"terms": [{"field": "age", "op": "in", "values": ["1"]}]})
    with pytest.raises(ToolError, match="Name the amenity"):
        run(session, "check_adjustment_against_market", neighborhood=A)
    with pytest.raises(ToolError, match="no adjustment 5"):
        run(session, "check_adjustment_against_market", neighborhood=A, adjustment=5)
    assert run(session, "query_parcels", limit=10_000)["total"] == 120  # the cap applies quietly


def test_deleted_neighborhoods_are_not_addressable(session):
    session.delete_neighborhood(B, A)
    with pytest.raises(ToolError, match="no neighborhood 2"):
        run(session, "get_metrics", neighborhood=B)
    assert [n["id"] for n in run(session, "list_neighborhoods")["neighborhoods"]] == [ROOT, A]


# --- Reading -----------------------------------------------------------------------------------


def test_get_session(session):
    result = tools.call(tools.spec("get_session"), Context(session, 7, selected=A, unapplied=A), {})
    assert result["revision"] == 7 + session.revision and result["access"] == "read_only"
    assert (result["parcels"], result["sales"], result["vacant_sales"], result["neighborhoods"]) == (120, 120, 60, 3)
    assert result["units"] == ["Lot", "Area"]
    assert result["mapped"] == {"sales": True, "sale_dates": True, "depreciated_cost": True,
                                "replacement_cost": False, "roll_land_value": True, "roll_building_value": True,
                                "imported_neighborhood_codes": True}
    assert result["ui"] == {"selected_neighborhood": {"id": A, "name": "A"},
                            "unapplied_edits_in": {"id": A, "name": "A"}}
    assert result["undo"] == "Edit Land Table" and result["redo"] is None
    assert result["targets"]["cod"] == {"low": 0.0, "high": 25.0}
    assert result["session_file"] is None


def test_fields(session):
    result = run(session, "list_fields")
    assert [(f["label"], f["kind"], f["per_unit"]) for f in result["fields"]] == [
        ("age", "continuous", True), ("view", "categorical", False)]
    assert result["units"] == [{"name": "Lot", "key": None}, {"name": "Area", "key": "unit:Area"}]

    view = run(session, "describe_field", field="view", neighborhood=A)
    assert view["kind"] == "categorical" and view["parcels"] == 80 and view["distinct"] == 2
    assert view["values"][0] == {"value": "NONE", "count": 60, "share": 0.75}
    area = run(session, "describe_field", field="unit:Area")
    values = session.dataset.unit_values("Area")
    assert area["numeric"]["quantiles"]["50"] == pytest.approx(np.median(values))
    assert area["numeric"]["minimum"] == values.min() and area["missing"] == 0 and area["values"] is None


def test_neighborhood_tree(session):
    result = run(session, "list_neighborhoods")
    assert result["total"] == 3
    assert result["neighborhoods"][0] == {"id": 0, "name": "Everything", "path": "Everything", "parent": None,
                                          "parcels": 0, "children": 2, "unit": None, "rate": None, "adjustments": 0}
    assert result["neighborhoods"][1] == {"id": A, "name": "A", "path": "Everything / A", "parent": 0,
                                          "parcels": 80, "children": 0, "unit": "Area", "rate": 2.0,
                                          "adjustments": 1}
    assert [n["id"] for n in run(session, "list_neighborhoods", parent=0, name_contains="b")["neighborhoods"]] == [B]
    assert run(session, "list_neighborhoods", limit=1, offset=2)["neighborhoods"][0]["id"] == B

    a = run(session, "get_neighborhood", neighborhood=A)
    assert a["parent"] == {"id": 0, "name": "Everything"} and a["parcels"] == 80
    assert a["adjacent"] == [{"id": B, "name": "B"}]
    adjustment = a["land_table"]["adjustments"][0]
    assert adjustment["matches"] == 20 and adjustment["description"] == "Lake: view is LAKE → × 1.2"
    assert a["land_table"]["rate"] == {"type": "flat", "rate": 2.0}
    values = session.land_values[session.neighborhoods.assignment == A]
    assert a["land_values"]["median"] == pytest.approx(np.median(values)) and a["land_values"]["valued"] == 80
    # What we hand out can be handed straight back.
    assert validate.land_table(session.dataset, a["land_table"]) == lake_table(session)
    b = run(session, "get_neighborhood", neighborhood=B)
    assert b["land_table"] is None and b["land_values"]["valued"] == 0
    root = run(session, "get_neighborhood", neighborhood=0)
    assert [c["id"] for c in root["children"]] == [A, B] and root["children_total"] == 2
    assert tools.call(tools.spec("get_neighborhood"), Context(session, unapplied=A),
                      {"neighborhood": A})["user_has_unapplied_edits"] is True


def test_metrics_match_the_core(session):
    model = session.neighborhoods
    expected = compute(session, model.assignment == A, "Area")
    result = run(session, "get_metrics", neighborhood=A)
    assert result["scope"] == {"id": A, "name": "A"}
    assert result["metrics"] == serialize.jsonable(serialize.metrics(expected, "Area"))
    m = result["metrics"]
    assert m["ratio_study"]["land_tables"]["median"] == expected.ratio.median
    assert m["ratio_study"]["land_tables"]["highlighted"] == expected.ratio.outside_targets()
    assert m["ratio_study"]["previous_roll"]["n"] == expected.roll.roll_ratio.n
    assert m["chd"]["value"] == expected.chd and m["chd"]["unit"] == "Area"
    assert m["roll_change"]["median_change"] == expected.roll.median_change
    assert m["evidence"]["best_unit"] == expected.best_unit
    assert [u["unit"] for u in m["evidence"]["units"]] == ["Lot", "Area"]
    assert m["land_value_over_price"]["count"] == expected.over_price

    county = run(session, "get_metrics")
    everything = compute(session, np.ones(120, dtype=bool)).ratio
    assert county["metrics"] is None and county["county_ratio_study"]["median"] == everything.median
    assert county["county_ratio_study"]["n"] == everything.n

    empty = run(session, "get_metrics", neighborhood=B)
    assert empty["metrics"]["has_land_table"] is False and empty["metrics"]["ratio_study"]["land_tables"]["n"] == 0
    assert any("No land table" in note for note in empty["notes"])


def test_highlight_flags_follow_the_ui_ranges(session):
    session.set_land_table(A, LandTable("Area", FlatRate(4.0)))  # about twice the market
    study = run(session, "get_metrics", neighborhood=A)["metrics"]["ratio_study"]["land_tables"]
    assert study["median"] > 1.1 and "median" in study["highlighted"]
    assert run(session, "get_metrics", neighborhood=A)["metrics"]["land_value_over_price"]["highlighted"] is True


def test_spatial_clustering_matches_the_core(session):
    expected = residual_autocorrelation(session, session.neighborhoods.assignment == A)
    result = run(session, "get_spatial_clustering", neighborhood=A)
    assert result["sales"] == expected.n_sales and result["all_pairs"]["rho"] == expected.all_pairs.rho
    assert result["all_pairs"]["p_value"] == expected.all_pairs.p_value
    assert result["highlighted"] == (expected.all_pairs.p_value < 0.05)
    assert run(session, "get_spatial_clustering", neighborhood=B)["defined"] is False


def test_neighborhood_metrics_table(session):
    result = run(session, "list_neighborhood_metrics")
    assert result["total"] == result["all_neighborhoods"] == 3
    row = result["rows"][A]
    expected = compute(session, session.neighborhoods.assignment == A, "Area")
    assert row["ratio_study"] == serialize.jsonable(serialize.ratio_study(expected.ratio))
    assert (row["chd"], row["chd_parcels"], row["vacant_sales"]) == (expected.chd, expected.chd_n, expected.n_vacant)
    assert row["roll_change"] == expected.roll.median_change and row["unit"] == "Area" and row["rate"] == 2.0

    by_cod = run(session, "list_neighborhood_metrics", sort_by="cod", descending=True)["rows"]
    assert by_cod[0]["id"] == A and by_cod[-1]["ratio_study"]["cod"] is None  # undefined sorts last either way
    assert run(session, "list_neighborhood_metrics", sort_by="cod")["rows"][-1]["ratio_study"]["cod"] is None
    assert [r["id"] for r in run(session, "list_neighborhood_metrics", min_sales=1)["rows"]] == [A]
    assert run(session, "list_neighborhood_metrics", limit=1, offset=1)["rows"][0]["id"] == A


def test_compare(session):
    result = run(session, "compare_neighborhoods", attribute="Roll land value",
                 groups=[{"neighborhood": A}, {"neighborhood": B}])
    assert [g["label"] for g in result["groups"]] == ["A", "B"] and [g["n"] for g in result["groups"]] == [80, 40]
    effect = result["effects"][0]
    assert (effect["a"], effect["b"], effect["measure"]) == ("A", "B", "cliffs_delta")
    assert effect["magnitude"] in ("negligible", "small", "medium", "large") and result["histogram"] is None
    categorical = run(session, "compare_neighborhoods", attribute="view",
                      groups=[{"neighborhood": A}, {"neighborhood": B}])
    assert categorical["categories"]["names"] == ["NONE", "LAKE"]
    assert categorical["effects"][0]["measure"] == "cramers_v"
    both = run(session, "compare_neighborhoods", attribute="unit:Area", population="sales vs. parcels",
               groups=[{"neighborhood": A}], histogram=True)
    assert [g["population"] for g in both["groups"]] == ["parcels", "sales"]
    assert len(both["histogram"]["shares"]) == 2
    assert len(both["histogram"]["edges"]) == len(both["histogram"]["shares"][0]) + 1
    with pytest.raises(ToolError, match="no parent"):
        run(session, "compare_neighborhoods", attribute="land", groups=[{"neighborhood": 0, "scope": "rest_of_parent"}])
    assert "price" in [a["key"] for a in run(session, "list_compare_attributes")["attributes"]]


def test_split_check(session):
    result = run(session, "split_check")  # imported codes by default
    assert result["problem"] is None and result["group_by"] == "imported" and result["unit"] == "Area"
    assert result["improved_parcels"] == 60
    assert [g["name"] for g in result["groups"]] == ["B", "A"]  # B's buildings are booked at 1.4× cost
    assert result["groups"][0]["building_to_cost"] == pytest.approx(1.4)
    assert result["building"]["effect"] == "large" and result["building_highlighted"] is True
    assert run(session, "split_check", group_by="session", limit=1)["groups_total"] == 2


def test_query_parcels(session):
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    result = run(session, "query_parcels", neighborhood=A, filter=lake, fields=["age", "unit:Area"], limit=2)
    assert result["total"] == 20 and len(result["parcels"]) == 2
    row = result["parcels"][0]
    area = session.dataset.unit_values("Area")[0]
    assert row["key"] == "P0" and row["neighborhood"] == {"id": A, "name": "A"}
    assert (row["unit"], row["units"], row["base_value"], row["multiplier"], row["addition"]) == (
        "Area", area, pytest.approx(2 * area), 1.2, 0.0)
    assert row["land_value"] == pytest.approx(2.4 * area) == session.land_values[0]
    assert row["fields"] == {"age": session.dataset.characteristic(age_key(session))[0], "Area": area}
    assert row["roll_land_value"] == pytest.approx(1.8 * area * 1.2) and row["depreciated_cost"] == 0.0

    assert run(session, "query_parcels", filter=lake, limit=1)["total"] == 30  # just counting
    both = {"terms": [lake["terms"][0], {"field": "age", "op": ">=", "value": 30}]}
    ages = session.dataset.characteristic(age_key(session))
    old_lake = ((np.arange(120) // 2) % 4 == 0) & (ages >= 30)
    assert run(session, "query_parcels", filter=both)["total"] == int(old_lake.sum())
    assert run(session, "query_parcels", neighborhood=0)["total"] == 0
    assert run(session, "query_parcels", neighborhood=0, include_children=True)["total"] == 120
    keyed = run(session, "query_parcels", keys=["P119", "nope", "P5"])
    assert [p["key"] for p in keyed["parcels"]] == ["P5", "P119"] and keyed["keys_not_found"] == ["nope"]
    unvalued = keyed["parcels"][1]  # in B, which has no land table
    assert unvalued["land_value"] is None and unvalued["unit"] is None and unvalued["base_value"] is None
    assert run(session, "query_parcels", limit=5, offset=118)["parcels"][-1]["key"] == "P119"


def test_get_parcel(session):
    result = run(session, "get_parcel", key="P0")
    assert result["neighborhood"] == {"id": A, "name": "A"} and result["neighborhood_parcels"] == 80
    assert [s["title"] for s in result["sections"]] == ["Valuation", "Units", "Characteristics"]
    rows = {r["label"]: r for s in result["sections"] for r in s["rows"]}
    assert rows["view"]["value"] == "LAKE" and "25%" in rows["view"]["neighborhood"]
    valuation = result["valuation"]
    assert valuation["adjustments"] == [{"description": "Lake: view is LAKE → × 1.2", "matched": True, "effect": 1.2}]
    assert valuation["land_value"] == pytest.approx(valuation["base_value"] * valuation["multiplier"])
    assert [s["sale_id"] for s in result["sales"]] == [0] and result["sales"][0]["type"] == "vacant"
    plain = run(session, "get_parcel", key="P2")["valuation"]["adjustments"][0]
    assert plain["matched"] is False and plain["effect"] is None
    assert run(session, "get_parcel", key="P119")["valuation"] is None


def test_query_sales(session):
    everything = run(session, "query_sales", limit=500)
    assert everything["total"] == 120 and len(everything["sales"]) == 120
    first = everything["sales"][0]
    price = session.dataset.sales["price"][0]
    assert first == {"sale_id": 0, "key": "P0", "date": "2024-01-15", "price": price, "type": "vacant",
                     "flag": "unflagged", "usable": True, "neighborhood": {"id": A, "name": "A"},
                     "land_value": session.land_values[0], "ratio": session.land_values[0] / price,
                     "land_ratio": session.land_values[0] / price,
                     "price_per_unit": {"Area": price / session.dataset.unit_values("Area")[0]}}
    improved = everything["sales"][1]
    cost = session.dataset.float_column("depreciated_cost")[1]
    assert improved["type"] == "improved" and improved["price_per_unit"] == {}
    assert improved["land_ratio"] == pytest.approx(session.land_values[1] / (improved["price"] - cost))

    assert run(session, "query_sales", neighborhood=A, type="vacant")["total"] == 40
    assert run(session, "query_sales", neighborhood=0)["total"] == 0
    assert run(session, "query_sales", neighborhood=0, include_children=True, type="improved")["total"] == 60
    assert run(session, "query_sales", parcel="P7")["sales"][0]["key"] == "P7"
    ratios = [s["ratio"] for s in run(session, "query_sales", sort_by="ratio", descending=True, limit=500)["sales"]]
    known = [r for r in ratios if r is not None]
    assert known == sorted(known, reverse=True) and ratios[len(known):] == [None] * 40  # B has no land values

    session.set_sale_flags(np.array([0, 2]), DISQUALIFIED)
    flagged = run(session, "query_sales", flag="disqualified")
    assert [s["sale_id"] for s in flagged["sales"]] == [0, 2] and flagged["sales"][0]["usable"] is False
    session.set_land_table(A, LandTable("Area", FlatRate(40.0)))  # far above every price
    over = run(session, "query_sales", over_price=True, neighborhood=A)
    assert over["total"] == 78 and all(s["land_value"] > s["price"] for s in over["sales"])  # 80 less the 2 flagged


def test_sales_tools_without_sales(tmp_path):
    session = parcel_only_session(tmp_path)
    assert run(session, "query_sales") == {"total": 0, "offset": 0, "sales": [], "revision": session.revision}
    assert run(session, "get_parcel", key="P0")["sales"] == []
    with pytest.raises(ToolError, match="no sales"):
        run(session, "compare_neighborhoods", attribute="land", population="sales", groups=[{"neighborhood": 0}])
    with pytest.raises(ToolError, match="No imported neighborhood codes"):
        run(session, "split_check", group_by="imported")
    assert "Needs roll building value" in run(session, "split_check")["problem"]


# --- Checking a land table ---------------------------------------------------------------------


def test_preview_matches_the_core_and_applies_nothing(session):
    candidate = lake_table(session, 2.5, 1.3)
    expected = preview(session, A, candidate)
    result = run(session, "preview_land_table", neighborhood=A, table=lake_json(session, 2.5, 1.3))
    assert result["valid"] is True and result["errors"] == [] and result["same_as_applied"] is False
    assert result["metrics"] == serialize.jsonable(serialize.metrics(expected.metrics, "Area"))
    assert result["land_values"]["median"] == pytest.approx(np.median(expected.values))
    applied = compute(session, session.neighborhoods.assignment == A, "Area")
    assert result["applied_metrics"]["ratio_study"]["land_tables"]["median"] == applied.ratio.median
    assert result["metrics"]["ratio_study"]["land_tables"]["median"] == pytest.approx(
        applied.ratio.median * 1.25, rel=0.1)
    assert result["table"]["adjustments"][0]["matches"] == 20
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session)  # nothing applied
    assert session.revision == 2 and session.undo_label() == "Edit Land Table"

    assert run(session, "preview_land_table", neighborhood=A, table=lake_json(session))["same_as_applied"] is True
    # A neighborhood with no table can be previewed with one, and one with a table without.
    b = run(session, "preview_land_table", neighborhood=B, table={"unit": "Lot", "rate": 20000})
    assert b["land_values"]["median"] == 20000 and b["applied_land_values"]["valued"] == 0
    assert b["metrics"]["ratio_study"]["land_tables"]["n"] == 20 and b["applied_metrics"]["has_land_table"] is False
    removed = run(session, "preview_land_table", neighborhood=A, table=None)
    assert removed["table"] is None and removed["land_values"]["valued"] == 0


def test_preview_reports_validation_errors(session):
    result = run(session, "preview_land_table", neighborhood=A, table={
        "unit": "Acres", "rate": {"type": "flat", "rate": -1},
        "adjustments": [{"condition": {"terms": [{"field": "view", "op": ">", "value": 1}]}, "kind": "multiply",
                         "amount": 1.1, "per": "unit:Area"}]})
    assert result["valid"] is False and result["metrics"] is None
    text = " | ".join(result["errors"])
    assert "unit 'Acres' is not one of this session's units: Lot, Area" in text
    assert "rate.rate must be a number, 0 or more" in text
    assert "view is a categorical field" in text and "only an addition can be per unit" in text


def test_rank_candidates_matches_the_core(session):
    flat = LandTable("Area", FlatRate(2.0))  # ignores the lake premium, so view should rank first
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    expected = residual_signal(session, parcels, flat)
    result = run(session, "rank_adjustment_candidates", neighborhood=A, table={"unit": "Area", "rate": 2.0})
    assert result["total"] == len(expected) and result["note"] is None
    assert [(c["field"], c["strength"], c["direction"], c["sales"]) for c in result["candidates"]] == [
        (s.field, s.strength, s.direction, s.n) for s in expected]
    assert result["candidates"][0]["label"] == "view" and result["candidates"][0]["measure"] == "epsilon_squared"
    assert "no land table" in run(session, "rank_adjustment_candidates", neighborhood=B)["note"]


def test_suggested_amounts_match_the_core(session):
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    flat = LandTable("Area", FlatRate(2.0))
    parcels = np.flatnonzero(session.neighborhoods.assignment == A)
    matched = (np.arange(80) // 2) % 4 == 0
    base = {"unit": "Area", "rate": 2.0}

    multiplier = run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=MULTIPLY,
                     base_table=base)
    expected = guess_multiplier(session, parcels, flat, matched)
    assert multiplier["amount"] == expected.amount == pytest.approx(1.3, rel=0.1)  # the premium the sales carry
    assert multiplier["matched_parcels"] == 20 and multiplier["details"]["sale_observations"] == expected.n

    addition = run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD, base_table=base)
    assert addition["amount"] == guess_addition(session, parcels, flat, matched).amount

    per_unit = run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD, per="Area",
                   above=5000, base_table=base)
    fit = per_unit_fit(session, parcels[matched], flat, "unit:Area", 5000.0)
    assert per_unit["amount"] == fit.slope and per_unit["details"]["r2"] == fit.r2

    # Without base_table the applied table is the base; without one at all there is nothing to go on.
    assert run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD)["amount"] == \
        guess_addition(session, parcels, lake_table(session), matched).amount
    with pytest.raises(ToolError, match="no land table"):
        run(session, "suggest_adjustment_amount", neighborhood=B, condition=lake, kind=ADD)
    with pytest.raises(ToolError, match="Only an addition"):
        run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=MULTIPLY, per="Area")
    nobody = {"terms": [{"field": "view", "op": "in", "values": ["OCEAN"]}]}
    none = run(session, "suggest_adjustment_amount", neighborhood=A, condition=nobody, kind=MULTIPLY)
    assert none["amount"] is None and "No matched parcels" in none["reason"]


def test_amenity_check_matches_the_core(session):
    from land_painter.allocation import amenity_allocation
    from land_painter.land_table import excess_quantity

    area = session.dataset.unit_values("Area")
    condition = lake_table(session).adjustments[0].condition
    expected = amenity_allocation(session, condition, np.ones(120, dtype=bool), {"Area": area},
                                  session.land_values, excess_quantity(area, 0.0))
    result = run(session, "check_adjustment_against_market", neighborhood=A, adjustment=0)
    assert result["amenity"] == "view is LAKE" and result["per"] == "unit:Area" and result["sales_scope"] == "all"
    assert (result["sales"], result["sales_with_amenity"]) == (expected.n_sales, expected.n_amenity)
    assert result["controls"] == ["ln(Area)"]
    assert result["land"]["percent"] == pytest.approx(expected.land.percent) == pytest.approx(0.2)
    assert result["market"]["dollars"] == expected.market.dollars
    assert result["building_share"] == expected.building_share
    assert result["assessed_dollars_per_unit"] == expected.per_unit(expected.assessed_dollars)
    assert result["market"]["low"] < result["market"]["percent"] < result["market"]["high"]

    # A candidate table's land values are used for this neighborhood.
    richer = run(session, "check_adjustment_against_market", neighborhood=A, condition={
        "terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}, table=lake_json(session, 2.0, 1.5),
        scope="neighborhood", per=None)
    assert richer["land"]["percent"] == pytest.approx(0.5) and richer["per"] is None
    assert richer["neighborhoods"] == 1 and richer["mean_quantity"] is None


# --- Validation --------------------------------------------------------------------------------


def errors(session, table) -> str:
    with pytest.raises(validate.TableError) as caught:
        validate.land_table(session.dataset, table)
    return " | ".join(caught.value.messages)


def test_validation_accepts_what_the_ui_can_build(session):
    key = view_key(session)
    table = validate.land_table(session.dataset, {
        "unit": "area", "rate": {"type": "flat", "rate": 3},
        "adjustments": [
            {"name": " Lake ", "condition": {"field": "VIEW", "op": "in", "values": ["LAKE", "LAKE"]},  # bare term
             "kind": "multiply", "amount": 1.35},
            {"condition": {"terms": [{"field": age_key(session), "op": "!=", "value": 0},
                                     {"field": "age", "op": "<", "value": 50}]},
             "kind": "add", "amount": 5, "per": "Area", "above": 6000, "description": "ignored", "matches": 3},
        ]})
    assert table.unit == "Area" and table.rate == FlatRate(3.0)
    lake, excess = table.adjustments
    assert (lake.name, lake.condition.terms[0].field, lake.condition.terms[0].values) == ("Lake", key, ("LAKE",))
    assert [t.op for t in excess.condition.terms] == ["≠", "<"]
    assert (excess.per, excess.above, excess.kind) == ("unit:Area", 6000.0, ADD)
    assert validate.land_table(session.dataset, None) is None
    assert validate.land_table(session.dataset, {"unit": "Lot", "rate": 5}) == LandTable("Lot", FlatRate(5.0))
    # The journal's own format round-trips.
    assert validate.land_table(session.dataset, table.to_dict()) == table


@pytest.mark.parametrize("table, message", [
    ("Area", "must be an object"),
    ({"unit": "Acres", "rate": 1}, "unit 'Acres' is not one of this session's units: Lot, Area"),
    ({"unit": "Area"}, "rate must be"),
    ({"unit": "Area", "rate": {"type": "log", "rate": 1}}, "rate must be"),
    ({"unit": "Area", "rate": {"rate": "2"}}, "rate.rate must be a number"),
    ({"unit": "Area", "rate": float("nan")}, "rate must be"),
    ({"unit": "Area", "rate": 1, "notes": "x"}, "Unknown key(s) in the land table: notes"),
    ({"unit": "Area", "rate": 1, "adjustments": {}}, "adjustments must be a list"),
    ({"unit": "Area", "rate": 1, "adjustments": [7]}, "Adjustment 1 must be an object"),
])
def test_invalid_tables(session, table, message):
    assert message in errors(session, table)


@pytest.mark.parametrize("adjustment, message", [
    ({"kind": "multiply", "amount": 1}, "Adjustment 1: condition must be an object"),
    ({"condition": {"terms": []}, "kind": "multiply", "amount": 1}, "needs at least one term"),
    ({"condition": {"field": "colour", "op": "in", "values": ["x"]}, "kind": "multiply", "amount": 1},
     "'colour' is not a known field. Available: age, view"),
    ({"condition": {"field": "unit:Area", "op": ">", "value": 1}, "kind": "multiply", "amount": 1},
     "'unit:Area' is not a known field"),
    ({"condition": {"field": "view", "op": "=", "value": 1}, "kind": "multiply", "amount": 1},
     "view is a categorical field, so op must be \"in\""),
    ({"condition": {"field": "view", "op": "in", "values": []}, "kind": "multiply", "amount": 1},
     "needs \"values\": a non-empty list of strings"),
    ({"condition": {"field": "view", "op": "in", "values": [1]}, "kind": "multiply", "amount": 1},
     "needs \"values\": a non-empty list of strings"),
    ({"condition": {"field": "age", "op": "in", "values": ["1"]}, "kind": "multiply", "amount": 1},
     "age is a continuous field, so op must be one of"),
    ({"condition": {"field": "age", "op": ">"}, "kind": "multiply", "amount": 1}, "age > needs a numeric \"value\""),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "scale", "amount": 1},
     "kind must be \"multiply\" or \"add\""),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "add", "amount": "lots"},
     "amount must be a number"),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "multiply", "amount": 1, "per": "unit:Area"},
     "only an addition can be per unit"),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "add", "amount": 1, "per": "view"},
     "per 'view' is not a known field. Available: Area, age"),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "add", "amount": 1, "above": 5},
     "\"above\" is a threshold for a per-unit addition, so it needs \"per\""),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "add", "amount": 1, "per": "Area", "above": -1},
     "above must be a number, 0 or more"),
    ({"condition": {"field": "age", "op": ">", "value": 1}, "kind": "add", "amount": 1, "weight": 2},
     "unknown key(s) weight"),
    ({"name": "Old", "condition": {"field": "age", "op": ">", "value": 1}, "kind": "nope", "amount": 1},
     "Adjustment 1 (Old): kind"),
])
def test_invalid_adjustments(session, adjustment, message):
    assert message in errors(session, {"unit": "Area", "rate": 1, "adjustments": [adjustment]})


def test_every_problem_is_reported_at_once(session):
    with pytest.raises(validate.TableError) as caught:
        validate.land_table(session.dataset, {"unit": "x", "rate": -1, "adjustments": [{}, {"kind": "add"}]})
    assert len(caught.value.messages) >= 6


def test_ambiguous_labels_need_the_key():
    with pytest.raises(ValueError, match="ambiguous"):
        validate.resolve("Size", [("a::size", "size"), ("b::size", "Size")], "field")
    assert validate.resolve("b::size", [("a::size", "size"), ("b::size", "Size")], "field") == "b::size"


# --- Serialization and the core table ----------------------------------------------------------


def test_jsonable():
    value = {"a": np.float64("nan"), "b": [np.int64(3), float("inf"), np.bool_(True)], 4: (1.5, None),
             "c": np.array([1.0, np.nan])}
    assert serialize.jsonable(value) == {"a": None, "b": [3, None, True], "4": [1.5, None], "c": [1.0, None]}
    json.dumps(serialize.jsonable(value), allow_nan=False)


def test_neighborhood_table_equals_compute(session):
    child = session.create_neighborhood(A, np.arange(0, 30))  # a third level, sharing A's table
    session.set_sale_flags(np.array([4, 9]), DISQUALIFIED)
    session.set_land_table(B, LandTable("Lot", FlatRate(25_000.0)))
    rows = {row.index: row for row in neighborhood_table(session)}
    assert sorted(rows) == [ROOT, A, B, child]
    model = session.neighborhoods
    for index, row in rows.items():
        table = model.neighborhoods[index].table
        expected = compute(session, model.assignment == index, table.unit if table else None)
        assert row.ratio == expected.ratio
        assert (row.n_parcels, row.n_vacant, row.chd, row.chd_n) == (
            expected.n_parcels, expected.n_vacant, expected.chd, expected.chd_n)
        assert (row.over_price, row.over_price_checked) == (expected.over_price, expected.over_price_checked)
        assert row.roll_change == expected.roll.median_change
    assert rows[child].path == f"Everything / A / {model.neighborhoods[child].name}"
    assert (rows[ROOT].n_parcels, rows[ROOT].unit, rows[ROOT].ratio.n) == (0, None, 0)
    assert (rows[B].unit, rows[B].rate, rows[B].n_adjustments, rows[A].n_adjustments) == ("Lot", 25_000.0, 0, 1)


def test_neighborhood_table_without_sales_or_roll(tmp_path):
    rows = neighborhood_table(parcel_only_session(tmp_path))
    assert len(rows) == 1 and rows[0].n_parcels == 9 and rows[0].roll_change is None and rows[0].ratio.n == 0


def test_revision_counts_changes_undo_and_redo(session):
    assert session.revision == 2  # the fixture's neighborhood import and land table
    session.set_land_table(A, lake_table(session))  # no change: not an action
    assert session.revision == 2
    session.undo()
    session.redo()
    session.set_sale_flags(np.array([0]), DISQUALIFIED)
    assert session.revision == 5


# --- Editing (Full access) ---------------------------------------------------------------------

EDITING = ["set_land_table", "apply_land_table_to_children", "undo_own_action"]
WHY = "The lake premium in the sales is nearer 30% than 20%"


def edit(session, name, **arguments):
    """A call with Full access."""
    context = arguments.pop("context", None) or Context(session, access=tools.FULL, client="Test Model")
    return tools.call(tools.spec(name), context, arguments)


def snapshot(session):
    return session.revision, session.journal.length, session.land_values.copy(), session.undo_label()


def assert_unchanged(session, before):
    assert (session.revision, session.journal.length, session.undo_label()) == (before[0], before[1], before[3])
    np.testing.assert_array_equal(session.land_values, before[2])


def test_editing_tools_are_listed_and_marked(session):
    assert [s.name for s in tools.SPECS if not s.read_only] == EDITING
    listed = {t.name: t.listing() for t in tools.mcp_tools(lambda: None)}
    for name in EDITING:
        assert listed[name]["annotations"]["readOnlyHint"] is False
        assert "expected_revision" in listed[name]["inputSchema"]["properties"]
    assert "expected_revision" not in listed["get_session"]["inputSchema"]["properties"]


def test_editing_is_refused_at_read_only(session):
    before = snapshot(session)
    calls = {"set_land_table": {"neighborhood": A, "table": lake_json(session, 9.0), "rationale": WHY},
             "apply_land_table_to_children": {"neighborhood": 0, "rationale": WHY}, "undo_own_action": {}}
    for name, arguments in calls.items():
        with pytest.raises(ToolError, match="your access is read-only") as refusal:
            run(session, name, **arguments)
        assert "Nothing was changed" in str(refusal.value) and "Tools → AI Model Connections" in str(refusal.value)
    assert_unchanged(session, before)
    assert run(session, "get_session")["access"] == "read_only"
    assert edit(session, "get_session")["access"] == "full"


def test_set_land_table(session):
    jsonschema = pytest.importorskip("jsonschema")
    start = session.revision
    result = edit(session, "set_land_table", neighborhood=A, table=lake_json(session, 2.0, 1.3),
                  rationale=f"  {WHY}\n", expected_revision=start)
    jsonschema.validate(result, tools.spec("set_land_table").output_schema)
    assert result["changed"] is True and result["revision"] == start + 1 == session.revision
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session, 2.0, 1.3)
    assert result["land_table"]["adjustments"][0]["amount"] == 1.3
    expected = compute(session, session.neighborhoods.assignment == A, "Area")  # the metrics after the edit
    assert result["metrics"] == serialize.jsonable(serialize.metrics(expected, "Area"))
    assert result["land_values"]["median"] == pytest.approx(
        np.median(session.land_values[session.neighborhoods.assignment == A]))

    # One journaled action, attributed, and undoable like any other.
    assert result["undo"] == session.undo_label() == "Edit Land Table (Test Model)"
    assert session.last_action().origin == {"actor": "model", "client": "Test Model", "rationale": WHY}
    assert session.journal.length == start + 1
    session.undo()  # the user's own Ctrl+Z
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session)
    assert session.redo_label() == "Edit Land Table (Test Model)"

    # The same table again records nothing; null removes the table.
    same = edit(session, "set_land_table", neighborhood=A, table=lake_json(session), rationale=WHY)
    assert same["changed"] is False and session.redo_label() is not None and same["revision"] == session.revision
    removed = edit(session, "set_land_table", neighborhood=A, table=None, rationale="Start over")
    assert removed["changed"] and removed["land_table"] is None and removed["land_values"]["valued"] == 0
    assert removed["metrics"]["has_land_table"] is False
    assert session.neighborhoods.neighborhoods[A].table is None


def test_set_land_table_refusals_change_nothing(session):
    before = snapshot(session)
    good = lake_json(session, 3.0)
    with pytest.raises(ToolError, match="unit 'Acres' is not one of"):
        edit(session, "set_land_table", neighborhood=A, table={"unit": "Acres", "rate": {"rate": 1}}, rationale=WHY)
    for rationale in ("", "   ", None, 5):
        with pytest.raises(ToolError, match="rationale is required"):
            edit(session, "set_land_table", neighborhood=A, table=good, rationale=rationale)
    with pytest.raises(ToolError, match="needs rationale"):
        edit(session, "set_land_table", neighborhood=A, table=good)
    with pytest.raises(ToolError, match="no neighborhood 42"):
        edit(session, "set_land_table", neighborhood=42, table=good, rationale=WHY)
    with pytest.raises(ToolError, match=f"changed since revision {before[0] - 1} .it is now {before[0]}."):
        edit(session, "set_land_table", neighborhood=A, table=good, rationale=WHY, expected_revision=before[0] - 1)
    busy = Context(session, access=tools.FULL, busy="the user has a dialog open in Land Painter (Adjustment)")
    with pytest.raises(ToolError, match="Nothing was changed: the user has a dialog open .* Try again"):
        edit(session, "set_land_table", neighborhood=A, table=good, rationale=WHY, context=busy)
    editing = Context(session, access=tools.FULL, unapplied=A)
    with pytest.raises(ToolError, match="the user is editing the land table of A .neighborhood 1."):
        edit(session, "set_land_table", neighborhood=A, table=good, rationale=WHY, context=editing)
    assert_unchanged(session, before)
    # The user's unapplied edits elsewhere don't block an edit here.
    other = Context(session, access=tools.FULL, unapplied=A)
    assert edit(session, "set_land_table", neighborhood=B, table={"unit": "Lot", "rate": {"rate": 5}},
                rationale=WHY, context=other)["changed"] is True
    assert len(session.last_action().origin["rationale"]) <= 500
    long = edit(session, "set_land_table", neighborhood=B, table=None, rationale="x" * 900)
    assert long["changed"] and len(session.last_action().origin["rationale"]) == 500


def test_apply_land_table_to_children(session):
    jsonschema = pytest.importorskip("jsonschema")
    child = session.create_neighborhood(A, np.arange(0, 10))  # starts with a copy of A's table
    grandchild = session.create_neighborhood(child, np.arange(0, 4))
    session.set_land_table(child, LandTable("Lot", FlatRate(1.0)))
    session.set_land_table(ROOT, LandTable("Lot", FlatRate(7.0)))
    start = session.revision
    result = edit(session, "apply_land_table_to_children", neighborhood=ROOT, rationale=WHY)
    jsonschema.validate(result, tools.spec("apply_land_table_to_children").output_schema)
    assert result["children"] == 2 and [c["id"] for c in result["changed"]] == [A, B]
    tables = [n.table for n in session.neighborhoods.neighborhoods]
    assert tables[A] == tables[B] == LandTable("Lot", FlatRate(7.0))
    assert tables[child] == LandTable("Lot", FlatRate(1.0)) and tables[grandchild] == lake_table(session)  # direct only
    assert session.revision == start + 1 == result["revision"]
    assert result["undo"] == "Apply Land Table to Children (Test Model)"
    assert session.last_action().origin["rationale"] == WHY

    again = edit(session, "apply_land_table_to_children", neighborhood=ROOT, rationale=WHY)
    assert again["changed"] == [] and session.revision == start + 1  # all alike already: nothing recorded
    with pytest.raises(ToolError, match="no child neighborhoods"):
        edit(session, "apply_land_table_to_children", neighborhood=B, rationale=WHY)
    # Refused while the user has unapplied edits on the parent or on a child that would change.
    session.set_land_table(B, None)
    before = snapshot(session)
    for editing in (ROOT, B):
        context = Context(session, access=tools.FULL, unapplied=editing)
        with pytest.raises(ToolError, match="the user is editing"):
            edit(session, "apply_land_table_to_children", neighborhood=ROOT, rationale=WHY, context=context)
    assert_unchanged(session, before)
    unaffected = Context(session, access=tools.FULL, unapplied=A)  # A already matches: it would not change
    assert [c["id"] for c in edit(session, "apply_land_table_to_children", neighborhood=ROOT, rationale=WHY,
                                  context=unaffected)["changed"]] == [B]


def test_undo_own_action(session):
    jsonschema = pytest.importorskip("jsonschema")
    original = lake_table(session)
    with pytest.raises(ToolError, match="is the user's, not yours"):  # the fixture's own edit
        edit(session, "undo_own_action")
    edit(session, "set_land_table", neighborhood=A, table=lake_json(session, 3.0), rationale="first")
    edit(session, "set_land_table", neighborhood=A, table=lake_json(session, 4.0), rationale="second")
    start = session.revision
    result = edit(session, "undo_own_action", expected_revision=start)
    jsonschema.validate(result, tools.spec("undo_own_action").output_schema)
    assert result["undone"] == "Edit Land Table (Test Model)" and result["rationale"] == "second"
    assert result["neighborhoods"] == [{"id": A, "name": "A"}] and result["revision"] == start + 1
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session, 3.0)
    assert result["undo"] == "Edit Land Table (Test Model)"
    assert edit(session, "undo_own_action")["rationale"] == "first"  # steps back through its own edits
    assert session.neighborhoods.neighborhoods[A].table == original
    before = snapshot(session)
    with pytest.raises(ToolError, match="never undoes the user's work"):
        edit(session, "undo_own_action")
    assert_unchanged(session, before)

    # Anything the user does after the model's edit puts it out of reach.
    edit(session, "set_land_table", neighborhood=A, table=lake_json(session, 5.0), rationale="third")
    session.set_sale_flags(np.array([0]), DISQUALIFIED)
    with pytest.raises(ToolError, match="Flag Sales. is the user's"):
        edit(session, "undo_own_action")
    session.undo()
    # ...as do the user's unapplied edits on a neighborhood it would put back.
    with pytest.raises(ToolError, match="the user is editing"):
        edit(session, "undo_own_action", context=Context(session, access=tools.FULL, unapplied=A))
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session, 5.0)

    edit(session, "apply_land_table_to_children", neighborhood=ROOT, rationale="match the root")
    undone = edit(session, "undo_own_action")
    assert undone["undone"] == "Apply Land Table to Children (Test Model)"
    assert [n["id"] for n in undone["neighborhoods"]] == [A]  # B had no table, like the root, so only A changed
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session, 5.0)


def test_nothing_to_undo(tmp_path):
    session = parcel_only_session(tmp_path)
    with pytest.raises(ToolError, match="nothing to undo"):
        edit(session, "undo_own_action")


def test_attribution_survives_save_and_reopen(session, tmp_path):
    from land_painter.session import Session

    note = f"See {view_key(session)}: nothing::here is a field"  # free text that looks like field keys
    edit(session, "set_land_table", neighborhood=A, table=lake_json(session, 3.0), rationale=note)
    session.set_land_table(B, LandTable("Lot", FlatRate(4.0)))  # the user's, after it
    path = tmp_path / "saved.lpsession"
    session.save_as(path)
    assert session.referenced_fields() == {view_key(session)}  # the rationale's text is not read as fields
    session.journal.conn.close()

    reopened = Session.open(path)
    assert reopened.neighborhoods.neighborhoods[A].table == lake_table(session, 3.0)
    assert reopened.undo_label() == "Edit Land Table"
    reopened.undo()
    assert reopened.undo_label() == "Edit Land Table (Test Model)"
    assert reopened.last_action().origin == {"actor": "model", "client": "Test Model", "rationale": note}
    # A model can still take back its edit in a later run, while it is the latest action.
    assert edit(reopened, "undo_own_action")["rationale"] == note
    reopened.journal.conn.close()


def test_the_user_s_actions_carry_no_origin(session):
    assert session.last_action().origin is None and session.last_action().described() == "Edit Land Table"
    params = session.journal.conn.execute("SELECT params FROM actions ORDER BY seq DESC").fetchone()[0]
    assert "origin" not in json.loads(params)
