"""The MCP tools against plain sessions: no event loop, no server.

Each metric tool is checked against the core function the UI uses, so the model and the human
can't drift apart; every result is checked against the tool's own output schema.
"""

import json

import numpy as np
import pytest
from mcp_fixtures import age_key, lake_table, parcel_only_session, rich_session, view_key

from land_painter import groupby
from land_painter.actions import SetLandTables, decode
from land_painter.land_table import ADD, IN, MULTIPLY, Adjustment, Condition, FlatRate, LandTable
from land_painter.mcp import serialize, tools, validate
from land_painter.mcp.server import ToolError
from land_painter.mcp.tools import Context
from land_painter.metrics import (
    _solve_rate,
    compute,
    guess_addition,
    guess_multiplier,
    improved_land_ratios,
    neighborhood_table,
    per_unit_fit,
    preview,
    ratio_by_neighborhood,
    ratio_studies,
    residual_signal,
    solve_rate,
)
from land_painter.neighborhoods import ROOT
from land_painter.sales import DISQUALIFIED
from land_painter.spatial import residual_autocorrelation

A, B = 1, 2  # the imported neighborhoods


@pytest.fixture
def session(tmp_path):
    return rich_session(tmp_path)


def run(session, tool, /, **arguments):
    return tools.call(tools.spec(tool), Context(session), arguments)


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
        ("get_data_mappings", {}), ("pooled_ratio_study", {}), ("pooled_ratio_study", {"neighborhoods": [0]}),
        ("summarize_parcels", {"group_by": "neighborhood", "value": "land_value"}),
        ("summarize_sales", {"group_by": "neighborhood"}),
        ("solve_rate", {"neighborhood": 0, "table": {"unit": "Lot"}}),
        ("preview_land_tables", {"tables": {"lot": {"unit": "Lot"}},
                                 "edits": [{"neighborhood": 0, "table": "lot", "rate": 5}]}),
        ("preview_land_tables", {"edits": [{"neighborhood": 0, "table": "missing"}]}),
        ("list_neighborhoods", {"within": 0, "has_table": False}),
    ]
    if rich:
        calls += [("propose_levels", {"neighborhoods": [A, B]}),
                  ("propose_levels", {"within": 0, "table": {"unit": "Area"}, "k": 5, "anchor": "region", "limit": 2}),
                  ("replicate_roll", {"neighborhoods": [A, B]}), ("replicate_roll", {"within": 0, "breakpoints": 0}),
                  ("fit_size_curve", {"neighborhoods": [A, B], "breakpoints": 1}),
                  ("fit_size_curve", {"within": 0, "unit": "area", "market": "roll", "intercept": True,
                                      "breakpoints": 0})]
        lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
        calls += [
            ("get_neighborhood", {"neighborhood": A}), ("get_metrics", {"neighborhood": A}),
            ("get_metrics", {"neighborhood": B}), ("get_spatial_clustering", {"neighborhood": A}),
            ("list_neighborhood_metrics", {"sort_by": "cod", "descending": True, "min_sales": 1}),
            ("list_neighborhood_metrics", {"sort_by": "cod_vs_roll", "include_roll": True, "within": 0,
                                           "name_contains": "a", "has_table": True, "parcel_filter": lake}),
            ("list_neighborhoods", {"parcel_filter": lake}),
            ("pooled_ratio_study", {"neighborhoods": [0], "include_children": True}),
            ("pooled_ratio_study", {"parcel_filter": lake, "has_table": True}),
            ("summarize_parcels", {"group_by": "view", "value": "roll_change", "neighborhood": A}),
            ("summarize_parcels", {"group_by": "age", "value": "Area", "bins": 3, "filter": lake,
                                   "sort_by": "median", "descending": True}),
            ("summarize_sales", {"group_by": "quarter", "neighborhood": 0, "include_children": True}),
            ("summarize_sales", {"group_by": "view", "date_from": "2024-03-01", "date_to": "2024-09-30"}),
            ("summarize_sales", {"group_by": "age", "bins": 2}), ("summarize_sales", {"group_by": "type"}),
            ("query_sales", {"filter": lake, "fields": ["age", "view"], "neighborhood": A, "limit": 3}),
            ("split_check", {"group_by": "session", "within": A}), ("split_check", {"name_contains": "b"}),
            ("compare_neighborhoods", {"attribute": "Area", "population": "sales vs. parcels", "vacant_only": True,
                                       "groups": [{"neighborhood": A}, {"neighborhood": B}]}),
            ("preview_land_tables", {"edits": [{"neighborhood": A, "name": "a", "rate": 2.2}], "show": "all"}),
            ("solve_rate", {"neighborhood": A}), ("solve_rate", {"neighborhood": B, "target": 0.95,
                                                                 "table": {"unit": "Area", "adjustments": []}}),
            ("preview_land_tables", {
                "tables": {"lake": {k: v for k, v in lake_json(session).items() if k != "rate"},
                           "lot": {"unit": "Lot", "rate": {"type": "flat", "rate": 20000}}},
                "edits": [{"neighborhood": A, "table": "lake", "rate": 2.5}, {"neighborhood": B, "table": "lot"},
                          {"neighborhood": 0, "table": None}]}),
            ("query_sales", {"date_from": "2024-03-01", "date_to": "2024-05-31", "sort_by": "date"}),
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
            ("check_land_building_allocation", {"neighborhood": A, "adjustment": 0}),
            ("check_land_building_allocation", {"neighborhood": A, "condition": lake, "scope": "neighborhood",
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
    assert len(names) == len(set(names)) == 32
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
        run(session, "check_land_building_allocation", neighborhood=A)
    with pytest.raises(ToolError, match="no adjustment 5"):
        run(session, "check_land_building_allocation", neighborhood=A, adjustment=5)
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
    # One flat row, rounded as the app displays; the flags are judged on the unrounded values.
    assert {k: row[k] for k in ("sales", "median", "cod", "prd", "prb")} == {
        "sales": expected.ratio.n, "median": round(expected.ratio.median, 4), "cod": round(expected.ratio.cod, 2),
        "prd": round(expected.ratio.prd, 4), "prb": round(expected.ratio.prb, 4)}
    assert row["flags"] == expected.ratio.outside_targets() + (["chd"] if expected.chd > 15 else [])
    assert (row["chd"], row["vacant_sales"]) == (round(expected.chd, 2), expected.n_vacant)
    assert row["roll_change"] == round(expected.roll.median_change, 4) and row["unit"] == "Area"
    assert row["rate"] == 2.0 and "roll" not in row and "path" not in row and "matching_parcels" not in row

    by_cod = run(session, "list_neighborhood_metrics", sort_by="cod", descending=True)["rows"]
    assert by_cod[0]["id"] == A and by_cod[-1]["cod"] is None  # undefined sorts last either way
    assert run(session, "list_neighborhood_metrics", sort_by="cod")["rows"][-1]["cod"] is None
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
                     "price_per_unit": {"Area": price / session.dataset.unit_values("Area")[0]},
                     "roll_land_value": session.dataset.float_column("roll_land_value")[0]}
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
    assert run(session, "query_sales") == {"total": 0, "offset": 0, "sales": [], "truncated": None, "session": 1,
                                           "revision": session.revision}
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
    assert result["metrics"] == serialize.jsonable(serialize.metrics(expected.metrics, "Area", evidence=False))
    assert "evidence" not in result["metrics"] and "evidence" not in result["applied_metrics"]  # see get_metrics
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
    top = result["candidates"][0]
    assert top["label"] == "view" and top["measure"] == "epsilon_squared" and result["basis"] == "vacant"
    # Each market on its own: the same field, measured on the vacant sales and on the improved.
    assert top["vacant"] == {"strength": round(expected[0].vacant.strength, 3), "direction": 0, "sales": 40}
    assert top["improved"]["sales"] == 40 and top["sales"] == 40
    assert top["where"].startswith("LAKE: under-valued (median ratio ") and top["also"] == []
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
    # Two markets, two answers, and none chosen for you.
    assert multiplier["amount"] is None and "Two markets" in multiplier["reason"]
    assert multiplier["vacant"]["amount"] == expected.vacant.amount == pytest.approx(1.3, rel=0.1)  # the lake premium
    assert multiplier["improved"]["amount"] == expected.improved.amount
    assert (multiplier["vacant"]["sales"], multiplier["improved"]["sales"]) == (10, 10)
    assert multiplier["matched_parcels"] == 20 and multiplier["details"]["table_per_unit"] == 2.0
    assert multiplier["vacant"]["median_ratio_after"] == pytest.approx(1.0, abs=0.05)  # what using it would do
    assert multiplier["vacant"]["median_ratio_before"] < multiplier["vacant"]["median_ratio_after"]

    addition = run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD, base_table=base)
    assert addition["amount"] == guess_addition(session, parcels, flat, matched).amount

    per_unit = run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD, per="Area",
                   above=5000, base_table=base)
    for market in ("vacant", "improved"):
        fit = per_unit_fit(session, parcels[matched], flat, "unit:Area", 5000.0, market)
        assert per_unit[market]["amount"] == fit.slope and per_unit[market]["r2"] == fit.r2
        assert per_unit[market]["sales"] == fit.n == 10
    assert per_unit["amount"] is None and per_unit["details"] == {"per": "unit:Area", "above": 5000}

    # Without base_table the applied table is the base; without one at all there is nothing to go on.
    assert run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=ADD)["amount"] == \
        guess_addition(session, parcels, lake_table(session), matched).amount
    with pytest.raises(ToolError, match="no land table"):
        run(session, "suggest_adjustment_amount", neighborhood=B, condition=lake, kind=ADD)
    with pytest.raises(ToolError, match="Only an addition"):
        run(session, "suggest_adjustment_amount", neighborhood=A, condition=lake, kind=MULTIPLY, per="Area")
    nobody = {"terms": [{"field": "view", "op": "in", "values": ["OCEAN"]}]}
    none = run(session, "suggest_adjustment_amount", neighborhood=A, condition=nobody, kind=MULTIPLY)
    assert none["amount"] is None and "No matched parcels" in none["reason"] and none["vacant"] is None


def test_amenity_check_matches_the_core(session):
    from land_painter.allocation import amenity_allocation
    from land_painter.land_table import excess_quantity

    area = session.dataset.unit_values("Area")
    condition = lake_table(session).adjustments[0].condition
    expected = amenity_allocation(session, condition, np.ones(120, dtype=bool), {"Area": area},
                                  session.land_values, excess_quantity(area, 0.0))
    result = run(session, "check_land_building_allocation", neighborhood=A, adjustment=0)
    assert result["amenity"] == "view is LAKE" and result["per"] == "unit:Area" and result["sales_scope"] == "all"
    assert (result["sales"], result["sales_with_amenity"]) == (expected.n_sales, expected.n_amenity)
    assert result["controls"] == ["ln(Area)"]
    assert result["land"]["percent"] == pytest.approx(expected.land.percent) == pytest.approx(0.2)
    assert result["market"]["dollars"] == expected.market.dollars
    assert result["building_share"] == expected.building_share
    assert result["assessed_dollars_per_unit"] == expected.per_unit(expected.assessed_dollars)
    assert result["market"]["low"] < result["market"]["percent"] < result["market"]["high"]

    # A candidate table's land values are used for this neighborhood.
    richer = run(session, "check_land_building_allocation", neighborhood=A, condition={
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
    ({"unit": "Area", "rate": {"type": "log", "rate": 1}}, "rate.type must be"),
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

EDITING = ["set_land_table", "set_land_tables", "flag_sales", "apply_land_table_to_children", "undo_own_action"]
WHY = "The lake premium in the sales is nearer 30% than 20%"


def edit(session, tool, /, **arguments):
    """A call with Full access, naming the open session unless the test names another."""
    context = arguments.pop("context", None) or Context(session, access=tools.FULL, client="Test Model")
    named = arguments.pop("session_id", context.session_id)
    if not tools.spec(tool).read_only:
        arguments["session"] = named
    return tools.call(tools.spec(tool), context, arguments)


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
        assert "session" in listed[name]["inputSchema"]["required"]
    assert not {"expected_revision", "session"} & set(listed["get_session"]["inputSchema"]["properties"])


def test_editing_is_refused_at_read_only(session):
    before = snapshot(session)
    calls = {"set_land_table": {"neighborhood": A, "table": lake_json(session, 9.0), "rationale": WHY},
             "set_land_tables": {"edits": [{"neighborhood": A, "table": None}], "rationale": WHY},
             "flag_sales": {"flag": "disqualified", "sales": [0], "rationale": WHY},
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
    # A one-line summary of the neighborhood after the edit, not the table and metrics over again.
    assert set(result) == {"scope", "changed", "table_hash", "summary", "undo", "session", "revision"}
    expected = compute(session, session.neighborhoods.assignment == A, "Area")
    values = session.land_values[session.neighborhoods.assignment == A]
    assert result["summary"] == {"parcels": 80, "valued": 80, "total_land_value": round(values.sum()),
                                 **serialize.headline(expected.ratio)}
    assert result["table_hash"] == serialize.table_hash(lake_table(session, 2.0, 1.3)) != serialize.table_hash(
        lake_table(session))
    assert run(session, "get_neighborhood", neighborhood=A)["table_hash"] == result["table_hash"]
    assert len(json.dumps(result)) < 600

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
    assert removed["changed"] and removed["table_hash"] is None and removed["summary"]["valued"] == 0
    assert removed["summary"]["total_land_value"] is None and removed["summary"]["sales"] == 0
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
    with pytest.raises(ToolError, match="needs session"):
        tools.call(tools.spec("set_land_table"), Context(session, access=tools.FULL),
                   {"neighborhood": A, "table": good, "rationale": WHY})
    with pytest.raises(ToolError, match="you gave session 7, but the open session is 1.*Call get_session"):
        edit(session, "set_land_table", neighborhood=A, table=good, rationale=WHY, session_id=7)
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
    assert result["neighborhoods_total"] == 1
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


# --- Session id, size budget ---------------------------------------------------------------------


def test_every_result_names_the_session(session):
    assert run(session, "get_session")["session"] == 1
    other = Context(session, session_id=12)
    assert tools.call(tools.spec("list_fields"), other, {})["session"] == 12
    # An editing tool is refused for any other session's id, before anything is looked at.
    before = snapshot(session)
    stale = Context(session, access=tools.FULL, session_id=12)
    with pytest.raises(ToolError, match="Nothing was changed: you gave session 11, but the open session is 12"):
        edit(session, "undo_own_action", context=stale, session_id=11)
    with pytest.raises(ToolError, match="session must be a whole number"):
        edit(session, "undo_own_action", context=stale, session_id="12")
    assert_unchanged(session, before)
    assert "session" in tools.INSTRUCTIONS and "One writer" in tools.INSTRUCTIONS and "Ask first" in tools.INSTRUCTIONS


def test_rows_are_held_to_a_size_budget(session, monkeypatch):
    whole = run(session, "query_sales", limit=120)
    assert len(whole["sales"]) == 120 and whole["truncated"] is None
    monkeypatch.setattr(tools, "MAX_ROWS_CHARS", 3000)
    cut = run(session, "query_sales", limit=120, offset=10)
    kept = len(cut["sales"])
    assert 0 < kept < 110 and cut["total"] == 120  # the total still counts every match
    assert len(json.dumps(cut["sales"])) <= 3000 + 2 * kept
    assert f"Showing {kept} of the 110 rows asked for" in cut["truncated"]
    assert f"Continue with offset {10 + kept}" in cut["truncated"]
    rest = run(session, "query_sales", limit=120, offset=10 + kept)
    assert rest["sales"][0]["sale_id"] == 10 + kept  # nothing is skipped
    monkeypatch.setattr(tools, "MAX_ROWS_CHARS", 1)
    assert len(run(session, "list_neighborhoods")["neighborhoods"]) == 1  # always at least one row
    assert {s.name for s in tools.SPECS if s.rows} == {
        "list_neighborhoods", "list_neighborhood_metrics", "query_parcels", "query_sales", "split_check",
        "summarize_parcels", "summarize_sales", "preview_land_tables", "set_land_tables", "propose_levels"}


def test_metrics_leave_out_units_with_no_evidence(session, tmp_path):
    assert [u["unit"] for u in run(session, "get_metrics", neighborhood=A)["metrics"]["evidence"]["units"]] == [
        "Lot", "Area"]
    bare = parcel_only_session(tmp_path / "..")
    assert run(bare, "get_metrics", neighborhood=0)["metrics"]["evidence"]["units"] == []


# --- Data mappings and sale dates ------------------------------------------------------------------


def test_data_mappings(session, tmp_path):
    result = run(session, "get_data_mappings")
    assert [(f["file"], f["roles"], f["key_column"]) for f in result["files"]] == [
        ("parcels.parquet", ["parcels"], "key"), ("sales.csv", ["sales"], None)]
    assert result["files"][0]["path"] == session.dataset.config.parcel_file
    assert result["parcel_key"] == {"file": "parcels.parquet", "column": "key"}
    assert result["sales"] == {
        "file": "sales.csv", "parcel_key": "key", "price": "price", "date": "date", "date_format": None,
        "vacant": "vacant", "vacant_values": ["Y"], "dates_readable": True, "first_date": "2024-01-15",
        "last_date": "2024-11-20"}
    assert result["units"] == [{"unit": "Area", "file": "parcels.parquet", "column": "area"}]
    assert result["depreciated_cost"] == [{"file": "parcels.parquet", "column": "cost"}]
    assert result["roll_land_value"] == [{"file": "parcels.parquet", "column": "roll_land"}]
    assert result["replacement_cost"] == [] and result["cleaning"] == []
    assert result["neighborhood_codes"] == {"file": "parcels.parquet", "column": "nbhd"}

    bare = run(parcel_only_session(tmp_path / ".."), "get_data_mappings")
    assert bare["sales"] is None and bare["units"] == [] and bare["neighborhood_codes"] is None


def test_query_sales_by_date(session):
    window = run(session, "query_sales", date_from="2024-03-01", date_to="2024-05-31", limit=500)
    assert window["total"] == 40 and {s["date"][:7] for s in window["sales"]} == {"2024-03", "2024-05"}
    assert run(session, "query_sales", date_from="2024-11-16")["total"] == 10  # the 15th is before it
    assert run(session, "query_sales", date_to="2024-01-15", type="vacant")["total"] == 10  # inclusive
    with pytest.raises(ToolError, match="date_from must be a date like 2024-03-31"):
        run(session, "query_sales", date_from="March")


# --- Neighborhood filters and roll columns ------------------------------------------------------------


def test_neighborhood_filters(session):
    child = session.create_neighborhood(A, np.arange(0, 10))  # "N3", with A's table
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    for name, key in (("list_neighborhoods", "neighborhoods"), ("list_neighborhood_metrics", "rows")):
        def ids(**arguments):
            return [row["id"] for row in run(session, name, **arguments)[key]]  # noqa: B023

        assert ids() == [ROOT, A, B, child]
        assert ids(within=A) == [A, child] and ids(within=B) == [B]
        assert ids(name_contains="n3") == [child]
        assert ids(has_table=True) == [A, child] and ids(has_table=False) == [ROOT, B]
        assert ids(within=A, has_table=False) == []
        # A place: the neighborhoods with parcels matching a filter, and how many match in each.
        rows = run(session, name, parcel_filter=lake)[key]
        assert [(r["id"], r["matching_parcels"]) for r in rows] == [(A, 16), (B, 10), (child, 4)]
        assert run(session, name, parcel_filter=lake, has_table=True)["total"] == 2
        with pytest.raises(ToolError, match="not a known field"):
            run(session, name, parcel_filter={"terms": [{"field": "city", "op": "in", "values": ["X"]}]})
        with pytest.raises(ToolError, match="has_table must be true or false"):
            run(session, name, has_table="yes")
    assert run(session, "list_neighborhood_metrics", within=A)["all_neighborhoods"] == 4
    assert [n["id"] for n in run(session, "list_neighborhoods", parent=ROOT, has_table=True)["neighborhoods"]] == [A]


def test_roll_columns(session):
    plain = run(session, "list_neighborhood_metrics")["rows"][A]
    assert "roll" not in plain  # off unless asked for
    rows = run(session, "list_neighborhood_metrics", include_roll=True)["rows"]
    expected = compute(session, session.neighborhoods.assignment == A, "Area")
    assert rows[A]["roll"] == serialize.headline(expected.roll.roll_ratio)
    assert rows[B]["roll"]["sales"] == 20 and rows[B]["sales"] == 0  # the roll values B; no land table does
    # "Where am I worse than the roll?" is one call.
    session.set_land_table(A, lake_table(session, 2.0, 3.0))  # a lake premium far too high: a worse COD
    worst = run(session, "list_neighborhood_metrics", sort_by="cod_vs_roll", descending=True, include_roll=True)
    first = worst["rows"][0]
    assert first["id"] == A and first["cod"] > first["roll"]["cod"]
    assert [r["id"] for r in worst["rows"][1:]] == [ROOT, B]  # no comparison to make: last
    table = neighborhood_table(session)
    assert table[A].roll_ratio == compute(session, session.neighborhoods.assignment == A, "Area").roll.roll_ratio


# --- Arithmetic across neighborhoods -----------------------------------------------------------------


def test_ratio_studies_match_compute(session):
    model = session.neighborhoods
    for index in (A, B):
        mask = model.assignment == index
        m = compute(session, mask)
        assert ratio_studies(session, mask) == (m.ratio, m.roll.roll_ratio)
        assert ratio_by_neighborhood(session, [A, B])[index] == m.ratio
    land = session.land_values * 2
    assert ratio_studies(session, model.assignment == A, land)[0].median == pytest.approx(
        2 * compute(session, model.assignment == A).ratio.median)


def test_pooled_ratio_study(session):
    session.set_land_table(B, LandTable("Area", FlatRate(2.2)))
    everything = np.ones(120, dtype=bool)
    study, roll = ratio_studies(session, everything)
    pooled = run(session, "pooled_ratio_study", neighborhoods=[A, B])
    assert pooled["neighborhoods"] == 2 and pooled["parcels"] == 120 and pooled["vacant_sales"] == 60
    assert pooled["ratio_study"] == {"land_tables": serialize.jsonable(serialize.ratio_study(study)),
                                     "previous_roll": serialize.jsonable(serialize.ratio_study(roll))}
    assert pooled["ratio_study"]["land_tables"]["n"] == 60 and pooled["without_land_table"] == 0
    ratios = improved_land_ratios(session, everything)
    assert pooled["improved"] == {"sales": 60, "median_land_ratio": round(float(np.median(ratios)), 4)}
    # The same set, named other ways.
    for arguments in ({}, {"neighborhoods": [ROOT], "include_children": True}, {"within": ROOT}):
        assert run(session, "pooled_ratio_study", **arguments)["ratio_study"] == pooled["ratio_study"]
    one = run(session, "pooled_ratio_study", neighborhoods=[A])
    assert one["ratio_study"]["land_tables"]["median"] == compute(session, session.neighborhoods.assignment == A
                                                                  ).ratio.median
    # Only the root is without a table, and it has no parcels of its own: an empty pool, not an error.
    empty = run(session, "pooled_ratio_study", has_table=False)
    assert (empty["neighborhoods"], empty["without_land_table"], empty["parcels"]) == (1, 1, 0)
    assert empty["ratio_study"]["land_tables"] == {"n": 0, "median": None, "cod": None, "prd": None, "prb": None,
                                                   "highlighted": []}
    assert empty["improved"] == {"sales": 0, "median_land_ratio": None}
    with pytest.raises(ToolError, match="no neighborhood 9"):
        run(session, "pooled_ratio_study", neighborhoods=[A, 9])


def test_groupby():
    groups = groupby.by_category(np.array(["b", None, "a", "b"], dtype=object))
    assert groups.labels == ["a", "b"] and groups.codes.tolist() == [1, -1, 0, 1] and groups.sizes().tolist() == [1, 2]
    assert [m.tolist() for m in groupby.members(groups)] == [[2], [0, 3]]
    bins = groupby.by_quantile(np.array([1.0, 2.0, 3.0, 4.0, np.nan, 5.0, 6.0, 7.0, 8.0]), 4)
    assert bins.ordered and len(bins.labels) == 4 and bins.sizes().tolist() == [2, 2, 2, 2]
    assert bins.codes.tolist() == [0, 0, 1, 1, -1, 2, 2, 3, 3] and bins.labels[0] == "1 to 2.75"
    assert len(groupby.by_quantile(np.array([5.0, 5.0, 5.0]), 4).labels) == 1  # nothing to cut
    assert groupby.by_quantile(np.array([np.nan]), 4).labels == []
    s = groupby.summarize(np.array([1.0, 2.0, 3.0, np.nan]))
    assert (s.n, s.median, s.mean, s.total) == (3, 2.0, 2.0, 6.0) and groupby.summarize(np.array([np.nan])) is None

    import datetime

    import polars as pl
    dates = pl.Series([datetime.date(2024, 5, 1), None, datetime.date(2023, 12, 31), datetime.date(2024, 6, 30)])
    assert groupby.by_period(dates, "year").labels == ["2023", "2024"]
    quarters = groupby.by_period(dates, "quarter")
    assert quarters.labels == ["2023-Q4", "2024-Q2"] and quarters.codes.tolist() == [1, -1, 0, 1]
    assert groupby.by_period(dates, "month").labels == ["2023-12", "2024-05", "2024-06"]
    with pytest.raises(ValueError, match="not read as dates"):
        groupby.by_period(pl.Series(["2024-05-01"]), "year")


def test_summarize_parcels(session):
    lake = session.dataset.characteristic(view_key(session)) == "LAKE"
    by_view = run(session, "summarize_parcels", group_by="view", value="land_value")
    assert (by_view["group_by"], by_view["value"], by_view["parcels"], by_view["ungrouped"]) == (
        "view", "land_value", 120, 0)
    assert [(g["group"], g["parcels"], g["share"]) for g in by_view["groups"]] == [("NONE", 90, 0.75),
                                                                                   ("LAKE", 30, 0.25)]
    expected = groupby.summarize(session.land_values[lake])
    assert by_view["groups"][1]["value"] == {
        "n": 20, "median": round(expected.median, 4), "q25": round(expected.q25, 4), "q75": round(expected.q75, 4),
        "mean": round(expected.mean, 4), "total": round(expected.total, 4)}  # 20 of the 30: B has no values
    assert run(session, "summarize_parcels", group_by="view", sort_by="group")["groups"][0]["group"] == "LAKE"
    assert run(session, "summarize_parcels", group_by="view")["groups"][0]["value"] is None  # counts only

    by_hood = run(session, "summarize_parcels", group_by="neighborhood", value="Area")
    assert [(g["neighborhood"], g["parcels"]) for g in by_hood["groups"]] == [({"id": A, "name": "A"}, 80),
                                                                             ({"id": B, "name": "B"}, 40)]
    area = session.dataset.unit_values("Area")
    assert by_hood["groups"][0]["value"]["median"] == float(np.median(area[:80]))

    by_age = run(session, "summarize_parcels", group_by="age", bins=4, neighborhood=A, value="roll_change",
                 filter={"terms": [{"field": "view", "op": "in", "values": ["NONE"]}]})
    assert by_age["parcels"] == 60 and sum(g["parcels"] for g in by_age["groups"]) == 60
    assert by_age["total"] <= 4 and all(" to " in g["group"] for g in by_age["groups"])
    assert [g["group"] for g in by_age["groups"]] == sorted(
        (g["group"] for g in by_age["groups"]), key=lambda label: float(label.split(" to ")[0]))  # in bin order
    roll = session.dataset.float_column("roll_land_value")
    change = (session.land_values / roll - 1)[:80][~lake[:80]]
    assert sum(g["value"]["total"] for g in by_age["groups"]) == pytest.approx(change.sum(), abs=1e-3)
    assert run(session, "summarize_parcels", group_by="view", limit=1, offset=1)["groups"][0]["group"] == "LAKE"
    with pytest.raises(ToolError, match="bins must be from 2 to 10"):
        run(session, "summarize_parcels", group_by="age", bins=40)
    with pytest.raises(ToolError, match="value 'view' is not a known field"):
        run(session, "summarize_parcels", group_by="age", value="view")


def test_summarize_sales(session):
    everything = np.ones(120, dtype=bool)
    by_type = run(session, "summarize_sales", group_by="type")
    assert by_type["sales"] == 120 and [(g["group"], g["sales"]) for g in by_type["groups"]] == [("vacant", 60),
                                                                                                 ("improved", 60)]
    vacant, improved = by_type["groups"]
    study, roll = ratio_studies(session, everything)
    assert vacant["vacant"] == serialize.headline(study) and vacant["improved"] == {"sales": 0,
                                                                                    "median_land_ratio": None}
    assert vacant["previous_roll"] == serialize.headline(roll)  # the roll's whole study, not only its median
    ratios = improved_land_ratios(session, everything)
    assert improved["improved"] == {"sales": 40, "median_land_ratio": round(float(np.median(ratios)), 4)}  # valued
    assert improved["vacant"]["sales"] == 0

    by_quarter = run(session, "summarize_sales", group_by="quarter")
    assert [(g["group"], g["sales"]) for g in by_quarter["groups"]] == [
        ("2024-Q1", 40), ("2024-Q2", 20), ("2024-Q3", 40), ("2024-Q4", 20)]  # oldest first
    assert sum(g["vacant"]["sales"] for g in by_quarter["groups"]) == study.n
    assert [g["group"] for g in run(session, "summarize_sales", group_by="year")["groups"]] == ["2024"]
    months = run(session, "summarize_sales", group_by="month", date_from="2024-03-01", date_to="2024-05-31",
                 neighborhood=A)
    assert [(g["group"], g["sales"]) for g in months["groups"]] == [("2024-03", 14), ("2024-05", 14)]

    by_hood = run(session, "summarize_sales", group_by="neighborhood", sort_by="median")
    a, b = by_hood["groups"]
    assert (a["neighborhood"], a["sales"], b["neighborhood"]["id"]) == ({"id": A, "name": "A"}, 80, B)
    assert a["vacant"] == serialize.headline(compute(session, session.neighborhoods.assignment == A).ratio)
    assert b["vacant"]["median"] is None and b["previous_roll"]["sales"] == 20  # no table in B; the roll has one
    by_view = run(session, "summarize_sales", group_by="view", neighborhood=A)
    assert [(g["group"], g["sales"]) for g in by_view["groups"]] == [("NONE", 60), ("LAKE", 20)]

    # Disqualified sales are left out, as everywhere.
    session.set_sale_flags(np.array([0, 1]), DISQUALIFIED)
    assert run(session, "summarize_sales", group_by="type")["sales"] == 118


def test_summarize_sales_needs_real_dates(tmp_path):
    bare = parcel_only_session(tmp_path)
    assert run(bare, "summarize_sales", group_by="year")["groups"] == []


# --- Solving for the rate ---------------------------------------------------------------------------


def test_solve_rate_puts_the_median_on_target(session):
    model = session.neighborhoods
    mask = model.assignment == A
    table = lake_table(session, 99.0)  # its own rate is ignored
    for target in (1.0, 0.95):
        on_vacant, on_improved = solve_rate(session, A, table, target)
        assert on_vacant.n == 40 and on_improved.n == 40 and on_vacant.problem is None
        land = preview(session, A, lake_table(session, on_vacant.rate)).land
        assert ratio_studies(session, mask, land)[0].median == pytest.approx(target, abs=1e-9)
        land = preview(session, A, lake_table(session, on_improved.rate)).land
        assert float(np.median(improved_land_ratios(session, mask, land))) == pytest.approx(target, abs=1e-9)
    assert on_improved.rate > on_vacant.rate  # the fixture's improved sales carry a premium over cost

    # With an addition the ratio is no longer proportional to the rate: found by bisection.
    lake = Condition(view_key(session), IN, values=("LAKE",))
    with_addition = LandTable("Area", FlatRate(0.0), (Adjustment(lake, ADD, 3000.0, "Lake"),))
    solved = solve_rate(session, A, with_addition)[0]
    land = preview(session, A, LandTable("Area", FlatRate(solved.rate), with_addition.adjustments)).land
    assert ratio_studies(session, mask, land)[0].median == pytest.approx(1.0, abs=1e-6)

    assert _solve_rate(np.zeros(0), np.zeros(0), 1.0).problem.startswith("No usable sales")
    assert "additions alone" in _solve_rate(np.array([1.0, 1.0]), np.array([5.0, 5.0]), 1.0).problem
    assert "No rate reaches" in _solve_rate(np.array([0.0, 0.0, 1.0]), np.array([0.1, 0.1, 0.1]), 1.0).problem
    assert "no value at any rate" in _solve_rate(np.array([0.0, 0.0, 1.0]), np.zeros(3), 1.0).problem
    assert "negative multiplier" in _solve_rate(np.array([-1.0, 1.0]), np.zeros(2), 1.0).problem


def test_solve_rate_tool(session):
    on_vacant, on_improved = solve_rate(session, A, lake_table(session))
    result = run(session, "solve_rate", neighborhood=A)
    assert (result["unit"], result["adjustments"], result["target"], result["current_rate"]) == ("Area", 1, 1.0, 2.0)
    assert result["vacant"]["rate"] == on_vacant.rate and result["improved"]["rate"] == on_improved.rate
    assert result["vacant"]["sales"] == 40 and result["vacant"]["few_sales"] is False
    # Each answer shows both markets at that rate, so neither is taken on faith.
    assert result["vacant"]["at_this_rate"]["vacant"]["median"] == 1.0
    assert result["improved"]["at_this_rate"]["improved"]["median_land_ratio"] == pytest.approx(1.0)
    assert result["vacant"]["at_this_rate"]["improved"]["median_land_ratio"] < 1.0
    assert result["improved"]["at_this_rate"]["vacant"]["median"] > 1.0
    assert session.neighborhoods.neighborhoods[A].table == lake_table(session) and session.revision == 2  # no change

    with pytest.raises(ToolError, match="no land table. Pass table"):
        run(session, "solve_rate", neighborhood=B)
    b = run(session, "solve_rate", neighborhood=B, table={"unit": "Area"})
    assert b["current_rate"] is None and b["vacant"]["sales"] == 20 and 1.5 < b["vacant"]["rate"] < 3
    with pytest.raises(ToolError, match="unit 'Acres' is not one of"):
        run(session, "solve_rate", neighborhood=A, table={"unit": "Acres"})
    with pytest.raises(ToolError, match="target must be a number above 0"):
        run(session, "solve_rate", neighborhood=A, target=0)

    # Few sales and markets that disagree are said, not left to be noticed.
    session.set_sale_flags(np.arange(0, 74, 2), DISQUALIFIED)  # leaves A three vacant sales
    thin = run(session, "solve_rate", neighborhood=A)
    assert thin["vacant"]["few_sales"] is True and any("Only 3 vacant sales" in note for note in thin["notes"])
    apart = run(session, "solve_rate", neighborhood=ROOT, table={"unit": "Lot"})
    assert apart["vacant"]["problem"] and apart["vacant"]["rate"] is None and apart["vacant"]["at_this_rate"] is None


# --- Batches ----------------------------------------------------------------------------------------


def batch(session, rate=2.5):
    template = {k: v for k, v in lake_json(session).items() if k != "rate"}
    return {"tables": {"lake": template, "lot": {"unit": "Lot", "rate": {"type": "flat", "rate": 20000}}},
            "edits": [{"neighborhood": A, "table": "lake", "rate": rate}, {"neighborhood": B, "table": "lot"}],
            "show": "all"}


def test_preview_land_tables(session):
    jsonschema = pytest.importorskip("jsonschema")
    before = snapshot(session)
    result = run(session, "preview_land_tables", **batch(session))
    jsonschema.validate(result, tools.spec("preview_land_tables").output_schema)
    assert result["valid"] is True and result["errors"] == [] and (result["edits"], result["changed"]) == (2, 2)
    a, b = result["neighborhoods"]
    one = preview(session, A, lake_table(session, 2.5))  # the same as previewing each alone
    assert a == {"id": A, "name": "A", "changed": True, "parcels": 80,
                 "table_hash": serialize.table_hash(lake_table(session, 2.5)),
                 "median_before": round(compute(session, session.neighborhoods.assignment == A).ratio.median, 4),
                 **serialize.headline(one.metrics.ratio)}
    assert b["median_before"] is None and b["sales"] == 20 and b["median"] == round(
        preview(session, B, LandTable("Lot", FlatRate(20000.0))).metrics.ratio.median, 4)
    assert result["pooled"]["before"]["n"] == 40 and result["pooled"]["after"]["n"] == 60
    assert_unchanged(session, before)

    same = run(session, "preview_land_tables", tables=batch(session)["tables"],
               edits=[{"neighborhood": A, "table": "lake", "rate": 2.0}])
    assert same["changed"] == 0 and same["neighborhoods"][0]["changed"] is False
    assert same["pooled"]["before"] == same["pooled"]["after"]

    wrong = run(session, "preview_land_tables", tables={"bad": {"unit": "Acres"}, "norate": {"unit": "Lot"}},
                edits=[{"neighborhood": A, "table": "bad"}, {"neighborhood": B, "table": "norate"},
                       {"neighborhood": B, "table": None}, {"neighborhood": 40, "table": None},
                       {"neighborhood": ROOT, "table": "nope"}, "nonsense"])
    assert wrong["valid"] is False and wrong["neighborhoods"] == [] and wrong["pooled"] is None
    text = " | ".join(wrong["errors"])
    for expected in ('Table "bad": unit \'Acres\' is not one of', 'Edit 2 (neighborhood 2, B): no rate. Table "norate"',
                     "Edit 3 (neighborhood 2, B): this neighborhood is in the batch more than once",
                     "Edit 4: There is no neighborhood 40", "table must be the name of one of tables (bad, norate)",
                     'Edit 6 must be an object with "neighborhood"'):
        assert expected in text, expected
    assert len(wrong["errors"]) == 6  # every problem at once, and no second error for the bad table's edit


def test_set_land_tables_is_one_action(session, tmp_path):
    from land_painter.session import Session

    jsonschema = pytest.importorskip("jsonschema")
    start, journal = session.revision, session.journal.length
    previewed = run(session, "preview_land_tables", **batch(session))
    result = edit(session, "set_land_tables", rationale=WHY, **batch(session))
    jsonschema.validate(result, tools.spec("set_land_tables").output_schema)
    tables = session.neighborhoods.neighborhoods
    assert tables[A].table == lake_table(session, 2.5) and tables[B].table == LandTable("Lot", FlatRate(20000.0))
    # What the preview said is what happened.
    same = ("edits", "changed", "without_sales", "listed", "not_listed", "pooled", "neighborhoods")
    assert {k: result[k] for k in same} == {k: previewed[k] for k in same}
    # One action, attributed, however many neighborhoods.
    assert (session.revision, session.journal.length) == (start + 1, journal + 1) and result["revision"] == start + 1
    action = session.last_action()
    assert isinstance(action, SetLandTables) and action.neighborhoods == [A, B]
    assert action.origin == {"actor": "model", "client": "Test Model", "rationale": WHY}
    assert result["undo"] == session.undo_label() == "Edit 2 Land Tables (Test Model)"

    session.undo()  # the user's one Ctrl+Z takes back all of it
    assert tables[A].table == lake_table(session) and tables[B].table is None
    session.redo()
    undone = edit(session, "undo_own_action")  # and so does the model's
    assert undone["undone"] == "Edit 2 Land Tables (Test Model)" and undone["neighborhoods_total"] == 2
    assert [n["id"] for n in undone["neighborhoods"]] == [A, B]
    assert tables[A].table == lake_table(session) and tables[B].table is None

    # Neighborhoods that already have their table are not part of the action.
    partly = edit(session, "set_land_tables", rationale=WHY, **batch(session, rate=2.0))
    assert partly["changed"] == 1 and [n["changed"] for n in partly["neighborhoods"]] == [False, True]
    assert session.last_action().neighborhoods == [B] and partly["undo"] == "Edit Land Table (Test Model)"
    revision = session.revision
    nothing = edit(session, "set_land_tables", rationale=WHY, **batch(session, rate=2.0))
    assert nothing["changed"] == 0 and session.revision == revision  # nothing recorded

    # It replays from the session file like any other action.
    edit(session, "set_land_tables", rationale=WHY, tables={},
         edits=[{"neighborhood": A, "table": None}, {"neighborhood": B, "table": None}])
    path = tmp_path / "saved.lpsession"
    session.save_as(path)
    session.journal.conn.close()
    reopened = Session.open(path)
    assert [n.table for n in reopened.neighborhoods.neighborhoods] == [None, None, None]
    assert reopened.undo_label() == "Edit 2 Land Tables (Test Model)"
    reopened.undo()
    assert reopened.neighborhoods.neighborhoods[A].table == lake_table(session)
    assert reopened.neighborhoods.neighborhoods[B].table == LandTable("Lot", FlatRate(20000.0))
    reopened.journal.conn.close()


def test_set_land_tables_is_all_or_nothing(session, monkeypatch):
    before = snapshot(session)
    good = batch(session)
    with pytest.raises(ToolError, match="Nothing was changed: .*no neighborhood 40") as refusal:
        edit(session, "set_land_tables", rationale=WHY, tables=good["tables"],
             edits=[*good["edits"], {"neighborhood": 40, "table": "lot"}, {"neighborhood": ROOT, "table": "x"}])
    assert "table must be the name of one of tables" in str(refusal.value)  # every problem, not the first
    with pytest.raises(ToolError, match="rationale is required"):
        edit(session, "set_land_tables", rationale=" ", **good)
    with pytest.raises(ToolError, match="edits must list at least one"):
        edit(session, "set_land_tables", rationale=WHY, tables=good["tables"], edits=[])
    with pytest.raises(ToolError, match="rate must be a number, 0 or more"):
        edit(session, "set_land_tables", rationale=WHY, tables=good["tables"],
             edits=[{"neighborhood": A, "table": "lake", "rate": -1}])
    with pytest.raises(ToolError, match="a rate needs a table"):
        edit(session, "set_land_tables", rationale=WHY, edits=[{"neighborhood": A, "table": None, "rate": 2}])
    # The user's unapplied edits on any neighborhood in the batch hold back all of it.
    editing = Context(session, access=tools.FULL, unapplied=B)
    with pytest.raises(ToolError, match="the user is editing the land table of B"):
        edit(session, "set_land_tables", rationale=WHY, context=editing, **good)
    monkeypatch.setattr(tools, "MAX_BATCH", 1)
    with pytest.raises(ToolError, match="at most 1 edits .got 2.: split it"):
        edit(session, "set_land_tables", rationale=WHY, **good)
    assert_unchanged(session, before)


def test_set_land_tables_action_round_trips(session):
    lake, lot = lake_table(session), LandTable("Lot", FlatRate(1.0))
    action = SetLandTables([A, B, ROOT], [lake, None, lake], [lot, lot, None])
    params, data = action.to_record()
    assert len(params["distinct"]) == 3 and data is None  # each table stored once
    again = decode("set_land_tables", json.loads(json.dumps(params)), None)
    assert again == action and again.title() == "Edit 3 Land Tables"
    assert SetLandTables([A], [None], [lake]).title() == "Edit Land Table"


# --- After the second run: small fixes ------------------------------------------------------------------


def test_sales_of_a_place_with_parcel_fields(session):
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    result = run(session, "query_sales", filter=lake, fields=["age", "View"], limit=500)
    assert result["total"] == 30 and all(s["fields"]["view"] == "LAKE" for s in result["sales"])
    first = result["sales"][0]
    assert first["key"] == "P0" and first["fields"]["age"] == session.dataset.characteristic(age_key(session))[0]
    assert run(session, "query_sales", filter=lake, neighborhood=A, type="vacant")["total"] == 10
    assert "fields" not in run(session, "query_sales", limit=1)["sales"][0]  # only when asked for
    with pytest.raises(ToolError, match="'colour' is not a known field"):
        run(session, "query_sales", fields=["colour"])


def test_an_edit_can_name_its_neighborhood(session):
    before = snapshot(session)
    good = lake_json(session, 3.0)
    with pytest.raises(ToolError, match='Nothing was changed: neighborhood 1 is named "A", not \'B\'. Look the id up'):
        edit(session, "set_land_table", neighborhood=A, name="B", table=good, rationale=WHY)
    with pytest.raises(ToolError, match='neighborhood 0 is named "Everything"'):
        edit(session, "apply_land_table_to_children", neighborhood=ROOT, name="A", rationale=WHY)
    with pytest.raises(ToolError, match='Edit 2 .neighborhood 2, B.: neighborhood 2 is named "B", not \'A\''):
        edit(session, "set_land_tables", rationale=WHY, tables={"t": good},
             edits=[{"neighborhood": A, "name": "A", "table": "t"}, {"neighborhood": B, "name": "A", "table": "t"}])
    assert_unchanged(session, before)
    assert edit(session, "set_land_table", neighborhood=A, name=" a ", table=good, rationale=WHY)["changed"]
    assert "never work an id out from a name" in tools.INSTRUCTIONS


def test_a_batch_can_change_rates_alone(session):
    session.set_land_table(B, LandTable("Lot", FlatRate(20000.0)))
    preview = run(session, "preview_land_tables", show="all",
                  edits=[{"neighborhood": A, "rate": 2.6}, {"neighborhood": B, "rate": 25000}])
    assert preview["valid"] and preview["changed"] == 2
    assert preview["neighborhoods"][0]["table_hash"] == serialize.table_hash(lake_table(session, 2.6))
    result = edit(session, "set_land_tables", rationale="Re-level", show="all",
                  edits=[{"neighborhood": A, "rate": 2.6}, {"neighborhood": B, "rate": 25000}])
    assert result["changed"] == 2
    tables = session.neighborhoods.neighborhoods
    assert tables[A].table == lake_table(session, 2.6)  # its adjustments were left alone
    assert tables[B].table == LandTable("Lot", FlatRate(25000.0))
    assert session.undo_label() == "Edit 2 Land Tables (Test Model)"

    session.set_land_table(B, None)
    wrong = run(session, "preview_land_tables", edits=[{"neighborhood": B, "rate": 3}, {"neighborhood": A}])
    text = " | ".join(wrong["errors"])
    assert not wrong["valid"] and "it has no land table to keep" in text and "nothing to change" in text


def test_batch_results_list_only_what_is_worth_a_look(session):
    children = [session.create_neighborhood(A, np.arange(start, start + 10)) for start in range(0, 60, 10)]
    rates = [2.0, 2.0, 2.0, 2.0, 2.02, 4.0]  # the last far too high; the one before barely moved
    edits = [{"neighborhood": child, "rate": rate} for child, rate in zip(children, rates)]
    everything = run(session, "preview_land_tables", edits=edits, show="all")
    assert [n["id"] for n in everything["neighborhoods"]] == children and everything["not_listed"] == 0
    notable = run(session, "preview_land_tables", edits=edits)  # the default
    flagged = [n["id"] for n in everything["neighborhoods"] if n["flags"]]
    listed = [n["id"] for n in notable["neighborhoods"]]
    assert notable["listed"] == "notable" and set(flagged) <= set(listed) and children[5] == listed[0]  # worst first
    assert children[4] in listed  # it moved, so it is among the most moved even if nothing is out of range
    unmoved_and_fine = [c for c, n in zip(children, everything["neighborhoods"]) if not n["flags"]][:4]
    assert not set(unmoved_and_fine[:-1]) & set(listed) or len(listed) < 6
    assert notable["not_listed"] == 6 - len(listed) and notable["pooled"] == everything["pooled"]
    assert notable["edits"] == 6 and notable["changed"] == 2 and notable["without_sales"] == 0
    applied = edit(session, "set_land_tables", rationale=WHY, edits=edits)
    assert [n["id"] for n in applied["neighborhoods"]] == listed and applied["changed"] == 2


def test_amenity_check_leads_with_a_verdict_and_refuses_thin_samples(session):
    lake = {"terms": [{"field": "view", "op": "in", "values": ["LAKE"]}]}
    result = run(session, "check_land_building_allocation", neighborhood=A, condition=lake)
    assert next(iter(result)) == "verdict" and result["problem"] is None
    if result["market_distinguishable"]:
        assert result["verdict"].startswith("Buyers pay about ") and result["assessed_over_market"] is not None
    else:
        assert "can't be told from zero" in result["verdict"] and result["assessed_over_market"] is None

    ages = session.dataset.characteristic(age_key(session))[1:80:2]  # A's improved sales' parcels
    oldest = np.unique(ages)[-2]
    have = int((ages > oldest).sum())
    assert 1 <= have < 5
    thin = run(session, "check_land_building_allocation", neighborhood=A, scope="neighborhood",
               condition={"terms": [{"field": "age", "op": ">", "value": float(oldest)}]})
    assert thin["sales_with_amenity"] == have and f"have the amenity ({have})" in thin["problem"]
    assert thin["verdict"].startswith("No estimate. Too few") and "don't tune it" in thin["verdict"]
    assert thin["market"] is None and thin["building"] is None and thin["assessed_over_market"] is None
    assert thin["building_share_highlighted"] is False


def test_compare_pairs_and_vacant_sales(session):
    groups = [{"neighborhood": A}, {"neighborhood": B}]
    both = run(session, "compare_neighborhoods", attribute="Area", population="sales vs. parcels", groups=groups)
    assert len(both["groups"]) == 4
    assert [(e["a"], e["b"]) for e in both["effects"]] == [("A — parcels", "A — sales"), ("B — parcels", "B — sales")]
    assert len(run(session, "compare_neighborhoods", attribute="Area", population="sales vs. parcels",
                   groups=groups, pairs="all")["effects"]) == 6
    assert len(run(session, "compare_neighborhoods", attribute="Area", groups=groups)["effects"]) == 1
    sales = run(session, "compare_neighborhoods", attribute="Area", population="sales", groups=groups)
    vacant = run(session, "compare_neighborhoods", attribute="Area", population="sales", groups=groups,
                 vacant_only=True)
    assert [g["n"] for g in sales["groups"]] == [80, 40] and [g["n"] for g in vacant["groups"]] == [40, 20]
    with pytest.raises(ToolError, match="vacant_only applies to sales"):
        run(session, "compare_neighborhoods", attribute="Area", groups=groups, vacant_only=True)
    with pytest.raises(ToolError, match="within_group.*needs population"):
        run(session, "compare_neighborhoods", attribute="Area", groups=groups, pairs="within_group")


def test_split_check_can_be_asked_for_particular_neighborhoods(session, monkeypatch):
    county = run(session, "split_check", group_by="session")
    assert [(g["name"], g["neighborhood"], g["rank"]) for g in county["groups"]] == [("B", B, 1), ("A", A, 2)]
    assert county["groups_in_county"] == county["groups_total"] == 2 and not any(g["suspect"] for g in county["groups"])
    only_a = run(session, "split_check", group_by="session", within=A)
    assert [(g["name"], g["rank"]) for g in only_a["groups"]] == [("A", 2)]  # its place in the county is kept
    assert (only_a["groups_total"], only_a["groups_in_county"]) == (1, 2)
    assert only_a["building"] == county["building"]  # the statistics are still the county's
    assert [g["name"] for g in run(session, "split_check", group_by="session", has_table=False)["groups"]] == ["B"]
    imported = run(session, "split_check", name_contains="b")
    assert [(g["name"], g["neighborhood"]) for g in imported["groups"]] == [("B", None)]
    with pytest.raises(ToolError, match='use group_by "session" with them'):
        run(session, "split_check", has_table=True)
    monkeypatch.setattr(tools, "IMPLAUSIBLE_RATIO", 1.2)  # B's buildings are booked at 1.4 times cost
    assert [g["suspect"] for g in run(session, "split_check", group_by="session")["groups"]] == [True, False]


def test_few_sales_notes_say_what_to_do(session):
    session.set_sale_flags(np.arange(0, 74, 2), DISQUALIFIED)
    notes = run(session, "solve_rate", neighborhood=A)["notes"]
    assert any("not supported by them alone" in note and "pooled_ratio_study" in note for note in notes)
    assert "Read rho against null_mean" in tools.spec("get_spatial_clustering").description
    assert "A regional job, step by step" in tools.INSTRUCTIONS and "compare_neighborhoods" in tools.INSTRUCTIONS


# --- Flagging sales ---------------------------------------------------------------------------------------


def test_flag_sales(session):
    jsonschema = pytest.importorskip("jsonschema")
    start = session.revision
    pooled = run(session, "pooled_ratio_study")["ratio_study"]["land_tables"]["n"]
    result = edit(session, "flag_sales", flag="disqualified", sales=[0, 2], rationale="Sold after the storm")
    jsonschema.validate(result, tools.spec("flag_sales").output_schema)
    assert {k: result[k] for k in ("flag", "matched", "changed", "usable_sales")} == {
        "flag": "disqualified", "matched": 2, "changed": 2, "usable_sales": 118}
    assert session.sale_flags[[0, 1, 2]].tolist() == [DISQUALIFIED, 0, DISQUALIFIED]
    assert session.revision == start + 1 and result["undo"] == session.undo_label() == "Flag Sales (Test Model)"
    assert session.last_action().origin["rationale"] == "Sold after the storm"
    assert run(session, "pooled_ratio_study")["ratio_study"]["land_tables"]["n"] == pooled - 2  # out of the metrics

    again = edit(session, "flag_sales", flag="disqualified", sales=[0, 2], rationale=WHY)
    assert (again["matched"], again["changed"]) == (2, 0) and session.revision == start + 1  # nothing recorded

    # A selection, as query_sales takes it: here a date cut.
    cut = {"date_from": "2024-11-01"}
    listed = run(session, "query_sales", limit=500, **cut)
    by_date = edit(session, "flag_sales", flag="disqualified", rationale="After the cut", **cut)
    assert by_date["matched"] == listed["total"] == 20 and by_date["changed"] == 20
    assert all(session.sale_flags[s["sale_id"]] == DISQUALIFIED for s in listed["sales"])
    # Both: a list, narrowed by a selection.
    narrowed = edit(session, "flag_sales", flag="known_good", sales=[4, 5, 6, 7], type="vacant", neighborhood=A,
                    rationale="Verified with the buyer")
    assert narrowed["matched"] == 2 and session.sale_flags[[4, 5, 6, 7]].tolist() == [1, 0, 1, 0]
    cleared = edit(session, "flag_sales", flag="unflagged", current_flag="disqualified", rationale="Start over")
    assert cleared["changed"] == 22 and not (session.sale_flags == DISQUALIFIED).any()

    # The model can take its own flagging back; the user's is out of its reach.
    undone = edit(session, "undo_own_action")
    assert undone["undone"] == "Flag Sales (Test Model)" and undone["sales"] == 22 and undone["neighborhoods"] == []
    assert int((session.sale_flags == DISQUALIFIED).sum()) == 22
    session.set_sale_flags(np.array([30]), DISQUALIFIED)
    with pytest.raises(ToolError, match="is the user's, not yours"):
        edit(session, "undo_own_action")


def test_flag_sales_refusals_change_nothing(session, tmp_path):
    before = snapshot(session)
    flags = session.sale_flags.copy()
    with pytest.raises(ToolError, match="say which sales"):
        edit(session, "flag_sales", flag="disqualified", rationale=WHY)
    with pytest.raises(ToolError, match="there is no sale 500"):
        edit(session, "flag_sales", flag="disqualified", sales=[0, 500], rationale=WHY)
    with pytest.raises(ToolError, match="flag must be one of"):
        edit(session, "flag_sales", flag="bad", sales=[0], rationale=WHY)
    with pytest.raises(ToolError, match="rationale is required"):
        edit(session, "flag_sales", flag="disqualified", sales=[0], rationale="")
    with pytest.raises(ToolError, match="your access is read-only"):
        run(session, "flag_sales", flag="disqualified", sales=[0], rationale=WHY)
    nobody = edit(session, "flag_sales", flag="disqualified", date_from="2030-01-01", rationale=WHY)
    assert (nobody["matched"], nobody["changed"]) == (0, 0)
    assert_unchanged(session, before)
    np.testing.assert_array_equal(session.sale_flags, flags)
    with pytest.raises(ToolError, match="this session has no sales"):
        edit(parcel_only_session(tmp_path), "flag_sales", flag="disqualified", sales=[0], rationale=WHY)
