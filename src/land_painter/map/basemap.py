"""The street map drawn beneath the parcels, and remembering the choice between runs.

The default is OpenStreetMap's own raster tiles, viewed live. Their usage policy
(https://operations.osmfoundation.org/policies/tiles/) allows that for an app like this one
on these terms, which the app meets:

* only tiles the user is looking at are fetched: no pre-downloading or "save for offline";
* viewed tiles are cached per their HTTP headers (the map's disk cache, see ``view.py``);
* requests carry a User-Agent naming the app (``view.py``) and no Referer (``index.html``);
* the attribution is shown on the map;
* the tile URL is not hard-coded: View > Basemap can point at another source, or none.

A custom source is any ``{z}/{x}/{y}`` raster tile URL (a county imagery service, a paid
provider with its key in the URL, ...). Whoever chooses it is responsible for its terms.
"""

from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

OSM = "osm"
NONE = "none"
CUSTOM = "custom"
CHOICES = (OSM, NONE, CUSTOM)

OSM_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_MAX_ZOOM = 19
OSM_ATTRIBUTION = ('© <a href="https://www.openstreetmap.org/copyright" target="_blank">'
                   'OpenStreetMap</a> contributors')

DEFAULT_MAX_ZOOM = 19
# How much color to take out of the basemap (0 = as served, 1 = grayscale), so it stays in the
# background behind the parcel colors while its labels remain readable.
DESATURATE = 0.65
_PLACEHOLDERS = ("{z}", "{x}", "{y}")


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "basemap.json"


def url_problem(url: str) -> str:
    """Why ``url`` cannot be used as a tile source ("" if it can)."""
    url = url.strip()
    if not re.match(r"https?://", url, re.IGNORECASE):
        return "The address must start with https:// (or http://)."
    missing = [p for p in _PLACEHOLDERS if p not in url]
    if missing:
        return f"The address must contain {', '.join(missing)} where the tile's zoom, column and row go."
    return ""


@dataclass
class BasemapSettings:
    source: str = OSM
    custom_url: str = ""
    custom_max_zoom: int = DEFAULT_MAX_ZOOM
    custom_attribution: str = ""  # plain text, shown in the map's corner

    @classmethod
    def load(cls, path: Path | None = None) -> BasemapSettings:
        try:
            data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        source = data.get("source")
        url = data.get("custom_url")
        zoom = data.get("custom_max_zoom")
        attribution = data.get("custom_attribution")
        settings = cls(
            source if source in CHOICES else OSM,
            url if isinstance(url, str) else "",
            zoom if isinstance(zoom, int) and 0 <= zoom <= 24 else DEFAULT_MAX_ZOOM,
            attribution if isinstance(attribution, str) else "",
        )
        if settings.source == CUSTOM and url_problem(settings.custom_url):
            settings.source = OSM  # a hand-edited file with a broken address: fall back, don't go blank
        return settings

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "source": self.source,
                "custom_url": self.custom_url,
                "custom_max_zoom": self.custom_max_zoom,
                "custom_attribution": self.custom_attribution,
            }), encoding="utf-8")
        except OSError:
            pass  # a choice that cannot be saved still holds for this run

    def page_config(self) -> dict | None:
        """What the map page needs to draw this basemap, or None for no basemap.

        ``urls`` are templates with {z}/{x}/{y} left for the page to fill in; ``maxZoom`` is the
        deepest level the source has (the page enlarges those tiles past it rather than asking
        for levels that do not exist); ``attribution`` is HTML for the map's corner;
        ``desaturate`` is how much color the page takes out of the tiles (0 to 1).
        """
        if self.source == OSM:
            config = {"urls": [OSM_URL], "maxZoom": OSM_MAX_ZOOM, "attribution": OSM_ATTRIBUTION}
        elif self.source == CUSTOM and not url_problem(self.custom_url):
            config = {"urls": [self.custom_url.strip()], "maxZoom": self.custom_max_zoom,
                      "attribution": html.escape(self.custom_attribution.strip())}
        else:
            return None
        return {**config, "desaturate": DESATURATE}
