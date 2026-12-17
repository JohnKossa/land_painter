"""A session with a bit of everything, for the MCP tool tests."""

import numpy as np
from test_core import synthetic

from land_painter.data.config import (
    CATEGORICAL,
    CONTINUOUS,
    ROLE_SALES,
    ColumnRef,
    FileSpec,
    SalesMapping,
    parcel_only_config,
)
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.land_table import IN, MULTIPLY, Adjustment, Condition, FlatRate, LandTable
from land_painter.session import Session

N = 120


def rich_session(tmp_path) -> Session:
    """120 parcels in two imported neighborhoods (A, B), with an area unit, a lake view, an age,
    costs, roll values, and vacant and improved sales. A has a land table; B has none."""
    rng = np.random.default_rng(1)
    area = rng.uniform(5_000, 15_000, N).round()
    lake = (np.arange(N) // 2) % 4 == 0  # in pairs, so vacant and improved parcels both have it
    in_b = np.arange(N) >= 80
    gdf = synthetic.make_parcels(N)
    gdf["area"] = area
    gdf["view"] = np.where(lake, "LAKE", "NONE")
    gdf["age"] = rng.integers(0, 60, N).astype(float)
    gdf["cost"] = np.where(np.arange(N) % 2 == 0, 0.0, 100 * area ** 0.5)  # even parcels are vacant
    gdf["roll_land"] = 1.8 * area * np.where(lake, 1.2, 1.0)
    gdf["roll_bldg"] = gdf["cost"] * np.where(in_b, 1.4, 1.0)
    gdf["nbhd"] = np.where(in_b, "B", "A")
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)

    noise = rng.normal(1.0, 0.08, N)
    land = 2.0 * area * np.where(lake, 1.3, 1.0) * noise
    rows = []
    for i in range(0, N, 2):  # a sale on every other parcel pair: vacant on even, improved on odd
        rows.append(f"P{i},{land[i]:.2f},2024-{1 + i % 12:02d}-15,Y")
        rows.append(f"P{i + 1},{land[i + 1] + gdf['cost'][i + 1] * 1.1:.2f},2024-{1 + i % 12:02d}-20,N")
    sales = tmp_path / "sales.csv"
    sales.write_text("key,price,date,vacant\n" + "\n".join(rows) + "\n")

    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(sales), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Area": ColumnRef(p, "area")}
    config.depreciated_cost = [ColumnRef(p, "cost")]
    config.roll_land_value = [ColumnRef(p, "roll_land")]
    config.roll_building_value = [ColumnRef(p, "roll_bldg")]
    config.neighborhood = ColumnRef(p, "nbhd")
    config.characteristic_kinds[f"{p}::view"] = CATEGORICAL
    config.characteristic_kinds[f"{p}::age"] = CONTINUOUS
    session = Session.new(build_dataset(config))  # imports neighborhoods A (1) and B (2)
    session.set_land_table(1, lake_table(session))
    return session


def view_key(session) -> str:
    return f"{session.dataset.config.parcel_file}::view"


def age_key(session) -> str:
    return f"{session.dataset.config.parcel_file}::age"


def lake_table(session, rate: float = 2.0, lake: float = 1.2) -> LandTable:
    condition = Condition(view_key(session), IN, values=("LAKE",))
    return LandTable("Area", FlatRate(rate), (Adjustment(condition, MULTIPLY, lake, "Lake"),))


def parcel_only_session(tmp_path) -> Session:
    """No sales, no units, no characteristics: the least a session can have."""
    path = tmp_path / "bare.parquet"
    synthetic.make_parcels(9).to_parquet(path)
    return Session.new(build_dataset(parcel_only_config(inspect(path))))
