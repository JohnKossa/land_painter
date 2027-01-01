'use strict';
// The map without a GPU. boot.js loads this where WebGL 2 cannot be used.
//
// Python draws each map tile once with a parcel part number in every pixel (0 = no parcel,
// else part index + 1; see map/tiles.py). Parcel shapes never change, so those tiles are
// fetched once and kept. Everything that does change is a lookup from part number to color:
// a new assignment, a selection or a focus repaints only the tiles on screen, and a click
// reads the number under the cursor. Nothing here needs more than a 2D canvas.
//
// Same bridge, same data URLs and same behavior as map.js; only the drawing differs.

(() => {
const {DATA_URL, fetchArray, setStatus} = LP;

const TILE = 256;
const TILE_PIXELS = TILE * TILE;
const MAX_LEVEL = 20;          // deepest parcel tile Python draws; stretched beyond that
const STAND_IN_LEVELS = 6;     // how far up to look for a loaded tile to stretch meanwhile
const MAX_ZOOM = 22;
const OUTLINE_MIN_ZOOM = 15;
// Same looks as map.js: parcels translucent over the basemap, the selection stronger and the
// rest faded (LP.neighborhoodColors); a focus from the Compare pane stronger still.
const ALPHA_FOCUS = 230;
const ALPHA_UNFOCUSED = 18;
const FIT_MAX_ZOOM = 18;
const BACKGROUND = '#dfe3e6';
const KEPT_TILES = 160;        // 256 kB of numbers each, plus a painted canvas
const KEPT_BASEMAP = 300;
const BASEMAP_SETTLE_MS = 200;  // the view must be still this long before basemap tiles are fetched
const MANY_SALES = 4000;       // above this, sale points are drawn only when the map rests
const CLICK_SLOP = 4;          // a press that moves less than this many pixels is a click
const SALE_RADIUS = 4;         // a click this close (plus 2 px) picks a sale; markers reach 6 px

// Colors are written as one 32-bit number per pixel: red in the low byte (all supported
// machines are little-endian).
const rgba32 = (r, g, b, a) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
// Canvases are kept in ordinary memory. The browser would otherwise put them on the GPU when
// there is one, and this map is for when the GPU cannot be relied on.
const IN_MEMORY = {willReadFrequently: true};
const OUTLINE = rgba32(20, 20, 20, 160);

const state = {
  bridge: null,
  ready: false,
  container: null,
  canvas: null,
  ctx: null,
  width: 0, height: 0, dpr: 1,       // size in CSS pixels, and device pixels per CSS pixel
  view: {x: 0.5, y: 0.5, zoom: 0},    // center in world units (0..1), zoom as deck.gl counts it
  bounds: null,                       // world [west, north, east, south] of the parcels
  tiles: new Map(),                   // "level/x/y" -> {ids, canvas, ...}
  basemapUrls: [],                    // tile URL templates from meta (empty = no basemap)
  basemapMaxLevel: 0,                 // deepest level the basemap has; stretched beyond that
  basemapDesaturate: 0,               // how much color to take out of its tiles (0 to 1)
  viewChanged: 0,                     // when the view last moved (performance.now())
  settleTimer: 0,
  basemap: new Map(),                // "level/x/y" -> {image, loaded}
  nParts: 0,
  partNbhd: null,                     // Uint16Array, neighborhood index per part
  focus: null,                        // Uint8Array per part (1 = focused), or null
  palette: [],
  selected: 0,
  fade: true,                         // the neighborhoods not selected drawn mostly grey
  colorVersion: 0,
  luts: null,
  sales: null,                        // {n, x, y, style, styles, shape, stamps, stampDpr}
  salesVersion: 0,
  salesLayer: null,                   // {canvas, view, version}: many sale points, drawn once per resting view
  salesTimer: 0,
  highlight: [],                      // rings of the highlighted parcel, each a flat world [x, y, ...]
  drag: null,
  flight: null,
  frame: 0,
  hover: null,
  tick: 0,
  pendingTimer: null,                 // {name, t0}: reported after the next picture
};

// --- Positions ---------------------------------------------------------------------------

const worldX = (lng) => (lng + 180) / 360;
const worldY = (lat) => 0.5 - Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360)) / (2 * Math.PI);
const lngOf = (x) => x * 360 - 180;
const latOf = (y) => Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180 / Math.PI;
const scaleOf = (zoom) => 512 * Math.pow(2, zoom);  // CSS pixels per world unit, as in deck.gl
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function project(wx, wy) {
  const scale = scaleOf(state.view.zoom);
  return [(wx - state.view.x) * scale + state.width / 2, (wy - state.view.y) * scale + state.height / 2];
}

function unproject(sx, sy) {
  const scale = scaleOf(state.view.zoom);
  return [state.view.x + (sx - state.width / 2) / scale, state.view.y + (sy - state.height / 2) / scale];
}

function fitView(west, north, east, south, padding, maxZoom) {
  const w = Math.max(state.width - 2 * padding, 50), h = Math.max(state.height - 2 * padding, 50);
  const zoom = Math.log2(Math.min(w / Math.max(east - west, 1e-12), h / Math.max(south - north, 1e-12)) / 512);
  return {x: (west + east) / 2, y: (north + south) / 2, zoom: Math.min(zoom, maxZoom)};
}

function setView(x, y, zoom) {
  state.view.zoom = clamp(zoom, 0, MAX_ZOOM);
  state.view.x = clamp(x, 0, 1);
  state.view.y = clamp(y, 0, 1);
  // Basemap tiles wait until the view has been still a moment (see drawBasemap); draw again then.
  state.viewChanged = performance.now();
  clearTimeout(state.settleTimer);
  state.settleTimer = setTimeout(requestDraw, BASEMAP_SETTLE_MS + 10);
  requestDraw();
}

// --- Parcel tiles ------------------------------------------------------------------------

const tileKey = (level, x, y) => `${level}/${x}/${y}`;
const NO_PARCELS = new Uint32Array(TILE_PIXELS);  // stands for a tile that could not be had

function tileLevel() {
  // The level whose pixels come closest to the screen's.
  return clamp(Math.round(state.view.zoom + 1 + Math.log2(state.dpr)), 0, MAX_LEVEL);
}

function visibleTiles(level) {
  const n = Math.pow(2, level);
  const [west, north] = unproject(0, 0);
  const [east, south] = unproject(state.width, state.height);
  const x0 = clamp(Math.floor(west * n), 0, n - 1), x1 = clamp(Math.floor(east * n), 0, n - 1);
  const y0 = clamp(Math.floor(north * n), 0, n - 1), y1 = clamp(Math.floor(south * n), 0, n - 1);
  const tiles = [];
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) tiles.push({level, x, y});
  return tiles;
}

function hasParcels(level, x, y) {
  const n = Math.pow(2, level);
  const [west, north, east, south] = state.bounds;
  return (x + 1) / n >= west && x / n <= east && (y + 1) / n >= north && y / n <= south;
}

// Where a tile (or a part of one) lands on the canvas, in device pixels. Edges are rounded
// so that neighboring tiles meet exactly.
function tileRect(level, x, y) {
  const n = Math.pow(2, level);
  const [l, t] = project(x / n, y / n);
  const [r, b] = project((x + 1) / n, (y + 1) / n);
  const left = Math.round(l * state.dpr), top = Math.round(t * state.dpr);
  return [left, top, Math.round(r * state.dpr) - left, Math.round(b * state.dpr) - top];
}

function requestTile(level, x, y) {
  const key = tileKey(level, x, y);
  if (state.tiles.has(key)) return;
  const tile = {key, level, x, y, ids: null, canvas: null, ctx: null, colorVersion: -1, outlined: false,
                abort: new AbortController(), used: state.tick};
  state.tiles.set(key, tile);
  fetchArray(`tile/${key}`, Uint32Array, {signal: tile.abort.signal}).then((ids) => {
    tile.ids = ids.length === TILE_PIXELS ? ids : NO_PARCELS;
  }, (error) => {
    if (error && error.name === 'AbortError') return;  // dropped below; asked again if wanted
    state.bridge.log(`tile ${key}: ${error}`);
    tile.ids = NO_PARCELS;  // do not ask again and again
  }).then(() => { tile.abort = null; requestDraw(); });
}

function buildLuts() {
  const n = state.palette.length;
  const luts = {plain: new Uint32Array(n), focused: new Uint32Array(n), unfocused: new Uint32Array(n)};
  const plain = LP.neighborhoodColors(state.palette, state.selected, state.fade);
  state.palette.forEach((nbhd, i) => {
    const [r, g, b] = nbhd.color;
    luts.plain[i] = rgba32(plain[i * 4], plain[i * 4 + 1], plain[i * 4 + 2], plain[i * 4 + 3]);
    luts.focused[i] = rgba32(r, g, b, ALPHA_FOCUS);
    luts.unfocused[i] = rgba32(r, g, b, ALPHA_UNFOCUSED);
  });
  state.luts = luts;
}

function recolor() {
  buildLuts();
  state.colorVersion++;  // tiles are repainted as they are next drawn
  requestDraw();
}

const paintImage = new ImageData(TILE, TILE);
const paintPixels = new Uint32Array(paintImage.data.buffer);

// The tile's picture for the colors as they are now. Parcel outlines (close in) are the
// pixels where the part number changes.
function painted(tile, outline) {
  if (tile.canvas && tile.colorVersion === state.colorVersion && tile.outlined === outline) return tile.canvas;
  if (!tile.canvas) {
    tile.canvas = document.createElement('canvas');
    tile.canvas.width = tile.canvas.height = TILE;
    tile.ctx = tile.canvas.getContext('2d', IN_MEMORY);
  }
  const ids = tile.ids, nbhd = state.partNbhd, focus = state.focus, nParts = nbhd.length;
  const {plain, focused, unfocused} = state.luts;
  const lastRow = TILE_PIXELS - TILE;
  for (let i = 0; i < TILE_PIXELS; i++) {
    const id = ids[i];
    let color = 0;
    if (id && id <= nParts) {
      const part = id - 1, n = nbhd[part];
      color = (focus ? (focus[part] ? focused[n] : unfocused[n]) : plain[n]) || 0;
    }
    if (outline && (((i & 255) !== 255 && ids[i + 1] !== id) || (i < lastRow && ids[i + TILE] !== id))) {
      color = OUTLINE;
    }
    paintPixels[i] = color;
  }
  tile.ctx.putImageData(paintImage, 0, 0);
  tile.colorVersion = state.colorVersion;
  tile.outlined = outline;
  return tile.canvas;
}

// Until a tile arrives, show the part of a loaded tile further out that covers it.
function drawStandIn(level, x, y, outline) {
  for (let up = 1; up <= STAND_IN_LEVELS && up <= level; up++) {
    const parent = state.tiles.get(tileKey(level - up, x >> up, y >> up));
    if (!parent || !parent.ids) continue;
    parent.used = state.tick;
    const size = TILE / Math.pow(2, up);
    const sx = (x - ((x >> up) << up)) * size, sy = (y - ((y >> up) << up)) * size;
    const [left, top, w, h] = tileRect(level, x, y);
    state.ctx.drawImage(painted(parent, outline), sx, sy, size, size, left, top, w, h);
    return;
  }
}

function drawParcels(outline) {
  const level = tileLevel();
  const wanted = new Set();
  const missing = [];
  for (const {x, y} of visibleTiles(level)) {
    if (!hasParcels(level, x, y)) continue;
    const key = tileKey(level, x, y);
    wanted.add(key);
    const tile = state.tiles.get(key);
    if (tile && tile.ids) {
      tile.used = state.tick;
      const [left, top, w, h] = tileRect(level, x, y);
      state.ctx.drawImage(painted(tile, outline), left, top, w, h);
    } else {
      missing.push({x, y});
      drawStandIn(level, x, y, outline);
    }
  }
  // Tiles asked for but scrolled past are dropped, so Python does not draw them for nothing.
  for (const tile of state.tiles.values()) {
    if (tile.abort && !wanted.has(tile.key)) {
      tile.abort.abort();
      state.tiles.delete(tile.key);
    }
  }
  if (!state.flight) {  // mid-flight tiles would be out of view before they arrived
    // Python draws the newest request first: ask for the middle of the view last.
    const n = Math.pow(2, level);
    const far = (t) => Math.hypot((t.x + 0.5) / n - state.view.x, (t.y + 0.5) / n - state.view.y);
    missing.sort((a, b) => far(b) - far(a));
    for (const {x, y} of missing) requestTile(level, x, y);
  }
  if (state.tiles.size > KEPT_TILES) {
    const old = [...state.tiles.values()].filter((t) => t.ids).sort((a, b) => a.used - b.used);
    for (const tile of old.slice(0, state.tiles.size - KEPT_TILES)) state.tiles.delete(tile.key);
  }
  return missing.length;
}

// --- Basemap -----------------------------------------------------------------------------

function basemapTile(level, x, y, load) {
  const key = tileKey(level, x, y);
  let tile = state.basemap.get(key);
  if (!tile && load) {
    const url = state.basemapUrls[(x + y) % state.basemapUrls.length]
      .replace('{z}', level).replace('{x}', x).replace('{y}', y);
    tile = {key, image: new Image(), loaded: false, used: state.tick};
    tile.image.onload = () => {
      // Take some color out, as map.js does, so the street map stays behind the parcel colors.
      // Done once per tile here rather than on every frame: this map is for slow machines.
      if (state.basemapDesaturate > 0) {
        const canvas = document.createElement('canvas');
        canvas.width = tile.image.naturalWidth;
        canvas.height = tile.image.naturalHeight;
        const ctx = canvas.getContext('2d');
        ctx.filter = `saturate(${1 - state.basemapDesaturate})`;
        ctx.drawImage(tile.image, 0, 0);
        tile.image.onload = tile.image.onerror = null;
        tile.image = canvas;  // drawn like the image; the eviction below clears it harmlessly
      }
      tile.loaded = true;
      requestDraw();
    };
    tile.image.onerror = () => state.bridge.log(`tile error: ${level}/${x}/${y}`);
    tile.image.src = url;
    state.basemap.set(key, tile);
  }
  return tile;
}

function drawBasemap() {
  if (!state.basemapUrls.length) return;
  // The level map.js's basemap uses (deck.gl ignores the screen scale): on a high-DPI screen the
  // parcel tile level would mean half-size labels and four times the tiles from the server.
  const level = clamp(Math.min(Math.round(state.view.zoom + 1), state.basemapMaxLevel), 0, MAX_LEVEL);
  // Only fetch once the view has settled: scrolling through zoom levels or flying somewhere
  // would otherwise ask for tiles at every level passed, a burst that tile servers
  // (OpenStreetMap's) treat as abuse. Loaded tiles from nearby levels stand in meanwhile.
  const load = !state.flight && performance.now() - state.viewChanged >= BASEMAP_SETTLE_MS;
  for (const {x, y} of visibleTiles(level)) {
    const tile = basemapTile(level, x, y, load);
    const [left, top, w, h] = tileRect(level, x, y);
    if (tile && tile.loaded) {
      tile.used = state.tick;
      state.ctx.drawImage(tile.image, left, top, w, h);
      continue;
    }
    for (let up = 1; up <= STAND_IN_LEVELS && up <= level; up++) {
      const parent = basemapTile(level - up, x >> up, y >> up, false);
      if (!parent || !parent.loaded) continue;
      parent.used = state.tick;
      const size = TILE / Math.pow(2, up);
      state.ctx.drawImage(parent.image, (x - ((x >> up) << up)) * size, (y - ((y >> up) << up)) * size,
                          size, size, left, top, w, h);
      break;
    }
  }
  if (state.basemap.size > KEPT_BASEMAP) {
    const old = [...state.basemap.values()].sort((a, b) => a.used - b.used);
    for (const tile of old.slice(0, state.basemap.size - KEPT_BASEMAP)) {
      tile.image.onload = tile.image.onerror = null;
      tile.image.src = '';
      state.basemap.delete(tile.key);
    }
  }
}

// --- Sale points and the highlighted parcel ----------------------------------------------

function visibleSales(view, width, height) {
  const sales = state.sales, scale = scaleOf(view.zoom);
  const halfW = (width / 2 + SALE_RADIUS + 2) / scale, halfH = (height / 2 + SALE_RADIUS + 2) / scale;
  const shown = [];
  for (let i = 0; i < sales.n; i++) {
    if (Math.abs(sales.x[i] - view.x) <= halfW && Math.abs(sales.y[i] - view.y) <= halfH) shown.push(i);
  }
  return shown;
}

// A sale marker (LP.saleShapePath) in one colour, drawn once into a small canvas at the
// screen's resolution and then stamped for every sale like it: far cheaper than building
// and filling a path per sale. There are few colours (ratio colours come in steps), so
// few stamps.
function saleStamp(style, shape) {
  const sales = state.sales, dpr = state.dpr;
  if (sales.stampDpr !== dpr) { sales.stamps.clear(); sales.stampDpr = dpr; }
  const key = style * LP.SALE_SHAPES.length + shape;
  let stamp = sales.stamps.get(key);
  if (!stamp) {
    const size = LP.SALE_MARKER;
    stamp = document.createElement('canvas');
    stamp.width = stamp.height = Math.ceil(size * dpr);
    const ctx = stamp.getContext('2d', IN_MEMORY);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.beginPath();
    LP.saleShapePath(ctx, shape, size / 2, size / 2);
    ctx.fillStyle = sales.styles[style];
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(20, 20, 20, 0.86)';
    ctx.stroke();
    sales.stamps.set(key, stamp);
  }
  return stamp;
}

// Paint sale points for ``view`` in CSS pixels (the context is scaled by the screen's dpr).
function paintSales(ctx, view, shown) {
  const sales = state.sales, scale = scaleOf(view.zoom), dpr = state.dpr;
  const cx = state.width / 2, cy = state.height / 2, half = LP.SALE_MARKER / 2;
  for (const i of shown) {
    const stamp = saleStamp(sales.style[i], sales.shape[i]);
    // Whole device pixels, so the stamps are copied rather than resampled (and blurred).
    const x = Math.round(((sales.x[i] - view.x) * scale + cx - half) * dpr) / dpr;
    const y = Math.round(((sales.y[i] - view.y) * scale + cy - half) * dpr) / dpr;
    ctx.drawImage(stamp, x, y, stamp.width / dpr, stamp.height / dpr);
  }
}

function drawSales() {
  if (!state.sales || !state.sales.n) return;
  const {ctx, view, dpr} = state;
  const shown = visibleSales(view, state.width, state.height);
  if (shown.length <= MANY_SALES) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paintSales(ctx, view, shown);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return;
  }
  // Too many to redraw on every frame of a pan: they are painted once the map rests, and
  // that picture is moved and stretched with the map in the meantime.
  const layer = state.salesLayer;
  const current = layer && layer.version === state.salesVersion
    && layer.canvas.width === state.canvas.width && layer.canvas.height === state.canvas.height;
  if (current && layer.view.x === view.x && layer.view.y === view.y && layer.view.zoom === view.zoom) {
    ctx.drawImage(layer.canvas, 0, 0);
    return;
  }
  if (current) {
    const k = scaleOf(view.zoom) / scaleOf(layer.view.zoom), scale = scaleOf(view.zoom);
    const left = ((layer.view.x - view.x) * scale + state.width / 2 * (1 - k)) * dpr;
    const top = ((layer.view.y - view.y) * scale + state.height / 2 * (1 - k)) * dpr;
    ctx.drawImage(layer.canvas, left, top, layer.canvas.width * k, layer.canvas.height * k);
  }
  clearTimeout(state.salesTimer);
  state.salesTimer = setTimeout(() => {
    const canvas = (layer && layer.canvas) || document.createElement('canvas');
    canvas.width = state.canvas.width;
    canvas.height = state.canvas.height;
    const layerCtx = canvas.getContext('2d', IN_MEMORY);
    layerCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    const at = {...state.view};
    paintSales(layerCtx, at, visibleSales(at, state.width, state.height));
    state.salesLayer = {canvas, view: at, version: state.salesVersion};
    requestDraw();
  }, 120);
}

function drawHighlight() {
  if (!state.highlight.length) return;
  const {ctx, dpr} = state;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.strokeStyle = 'rgb(255, 220, 60)';
  ctx.lineWidth = 3;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (const ring of state.highlight) {
    for (let i = 0; i < ring.length; i += 2) {
      const [x, y] = project(ring[i], ring[i + 1]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

// --- Drawing -----------------------------------------------------------------------------

function requestDraw() {
  if (!state.frame && state.ready) state.frame = requestAnimationFrame(draw);
}

function draw() {
  state.frame = 0;
  state.tick++;
  const {ctx, canvas} = state;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = BACKGROUND;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = true;
  drawBasemap();
  ctx.imageSmoothingEnabled = false;  // parcel edges stay crisp when a tile is stretched
  const missing = drawParcels(state.view.zoom >= OUTLINE_MIN_ZOOM);
  drawHighlight();
  drawSales();

  const timer = state.pendingTimer;
  // The first picture counts once every parcel tile in view has arrived.
  if (!timer || (timer.name === 'first_render' && missing)) return;
  state.pendingTimer = null;
  requestAnimationFrame(() => {
    if (timer.name === 'first_render') LP.rendered = true;
    state.bridge.reportTiming(timer.name, performance.now() - timer.t0);
  });
}

function startTimer(name, t0 = performance.now()) {
  state.pendingTimer = {name, t0};
}

function resize() {
  const {container, canvas} = state;
  state.width = container.clientWidth;
  state.height = container.clientHeight;
  state.dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(state.width * state.dpr));
  canvas.height = Math.max(1, Math.round(state.height * state.dpr));
  requestDraw();
}

// --- What is under the cursor -------------------------------------------------------------

// The part number at a screen point (0 = none), read from the best tile that is loaded.
function partAt(sx, sy) {
  const [wx, wy] = unproject(sx, sy);
  if (wx < 0 || wx >= 1 || wy < 0 || wy >= 1) return 0;
  const top = tileLevel();
  for (let level = top; level >= 0 && level >= top - STAND_IN_LEVELS; level--) {
    const n = Math.pow(2, level);
    const x = Math.floor(wx * n), y = Math.floor(wy * n);
    const tile = state.tiles.get(tileKey(level, x, y));
    if (!tile || !tile.ids) continue;
    const col = Math.min(TILE - 1, Math.floor((wx * n - x) * TILE));
    const row = Math.min(TILE - 1, Math.floor((wy * n - y) * TILE));
    const id = tile.ids[row * TILE + col];
    return id <= state.nParts ? id : 0;
  }
  return 0;
}

// Index of the sale point at a screen point, or -1.
function saleAt(sx, sy) {
  const sales = state.sales;
  if (!sales || !sales.n) return -1;
  const [wx, wy] = unproject(sx, sy);
  const reach = (SALE_RADIUS + 2) / scaleOf(state.view.zoom);
  let best = -1, bestDistance = reach * reach;
  for (let i = sales.n - 1; i >= 0; i--) {  // later points are drawn on top
    const dx = sales.x[i] - wx, dy = sales.y[i] - wy;
    const distance = dx * dx + dy * dy;
    if (distance < bestDistance) { best = i; bestDistance = distance; }
  }
  return best;
}

// --- Mouse -------------------------------------------------------------------------------

function setupInput() {
  const canvas = state.canvas;
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    state.flight = null;
    state.drag = {id: e.pointerId, sx: e.offsetX, sy: e.offsetY, x: state.view.x, y: state.view.y, moved: false};
    try { canvas.setPointerCapture(e.pointerId); } catch (error) { /* a drag still works inside the map */ }
  });
  canvas.addEventListener('pointermove', (e) => {
    const drag = state.drag;
    if (!drag) {
      // Hover: one look per frame is plenty.
      if (!state.hover) {
        requestAnimationFrame(() => {
          const {x, y} = state.hover;
          state.hover = null;
          if (!state.drag) canvas.style.cursor = (saleAt(x, y) >= 0 || partAt(x, y)) ? 'pointer' : 'grab';
        });
      }
      state.hover = {x: e.offsetX, y: e.offsetY};
      return;
    }
    const dx = e.offsetX - drag.sx, dy = e.offsetY - drag.sy;
    if (!drag.moved && Math.hypot(dx, dy) < CLICK_SLOP) return;
    drag.moved = true;
    canvas.style.cursor = 'grabbing';
    const scale = scaleOf(state.view.zoom);
    setView(drag.x - dx / scale, drag.y - dy / scale, state.view.zoom);
  });
  canvas.addEventListener('pointerup', (e) => {
    const drag = state.drag;
    state.drag = null;
    canvas.style.cursor = 'grab';
    if (!drag || drag.moved) return;
    const sale = saleAt(e.offsetX, e.offsetY);
    if (sale >= 0) { state.bridge.clickSale(sale); return; }
    const id = partAt(e.offsetX, e.offsetY);
    if (id) state.bridge.clickPart(id - 1);
  });
  canvas.addEventListener('pointercancel', () => { state.drag = null; canvas.style.cursor = 'grab'; });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.flight = null;
    const delta = e.deltaMode === 1 ? e.deltaY * 40 : e.deltaY;  // lines -> pixels
    const zoom = clamp(state.view.zoom + clamp(-delta * 0.008, -1, 1), 0, MAX_ZOOM);
    // Keep the place under the cursor where it is.
    const [wx, wy] = unproject(e.offsetX, e.offsetY);
    const scale = scaleOf(zoom);
    setView(wx - (e.offsetX - state.width / 2) / scale, wy - (e.offsetY - state.height / 2) / scale, zoom);
  }, {passive: false});
}

// --- Camera moves asked for by Python ----------------------------------------------------

function flyTo(target) {
  target.zoom = clamp(target.zoom, 0, MAX_ZOOM);
  const from = {...state.view};
  const scale = scaleOf(Math.min(from.zoom, target.zoom));
  const distance = Math.hypot((target.x - from.x) * scale, (target.y - from.y) * scale);
  // A long way off, there is nothing drawn in between to fly over: go straight there.
  if (distance > 3 * Math.max(state.width, state.height)) {
    state.flight = null;
    setView(target.x, target.y, target.zoom);
    return;
  }
  const flight = state.flight = {t0: performance.now(), duration: 400};
  const step = () => {
    if (state.flight !== flight) return;  // overtaken by the user or another move
    const t = Math.min(1, (performance.now() - flight.t0) / flight.duration);
    const k = t * t * (3 - 2 * t);
    if (t >= 1) state.flight = null;  // tiles are fetched once it lands
    setView(from.x + (target.x - from.x) * k, from.y + (target.y - from.y) * k,
            from.zoom + (target.zoom - from.zoom) * k);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function onFlyTo(longitude, latitude, zoom) {
  if (state.ready) flyTo({x: worldX(longitude), y: worldY(latitude), zoom});
}

function onFitBounds(minLng, minLat, maxLng, maxLat) {
  if (!state.ready) return;
  const pad = 0.0005;  // a single parcel (or a tiny area) still gets a little room around it
  flyTo(fitView(worldX(minLng - pad), worldY(maxLat + pad), worldX(maxLng + pad), worldY(minLat - pad),
                40, FIT_MAX_ZOOM));
}

// --- Updates from Python -----------------------------------------------------------------

async function onAssignmentChanged(version, paletteJson) {
  if (!state.ready) return;  // still loading: the first fetch gets the current assignment
  const t0 = performance.now();
  state.palette = JSON.parse(paletteJson);
  state.partNbhd = await fetchArray(`assignment?v=${version}`, Uint16Array);
  if (!state.pendingTimer) startTimer('recolor', t0);
  recolor();
}

function onSelectionChanged(index) {
  state.selected = index;
  if (!state.ready) return;
  startTimer('select');
  recolor();
}

function onFadeChanged(on) {
  state.fade = on;
  if (state.ready) recolor();
}

async function onFocusChanged(version) {
  if (!state.ready) return;
  const mask = await fetchArray(`focus?v=${version}`, Uint8Array);
  state.focus = mask.length ? mask : null;
  recolor();
}

async function onSalesChanged(version) {
  if (!state.ready) return;
  const [points, colors, shapes] = await Promise.all([
    fetchArray(`sale_points?v=${version}`, Float64Array),
    fetchArray(`sale_colors?v=${version}`, Uint8Array),
    fetchArray(`sale_shapes?v=${version}`, Uint8Array),
  ]);
  const n = Math.min(points.length / 3, colors.length / 4, shapes.length);
  const sales = {n, x: new Float64Array(n), y: new Float64Array(n), style: new Uint32Array(n), styles: [],
                 shape: shapes.subarray(0, n).map((s) => (s < LP.SALE_SHAPES.length ? s : 0)),
                 stamps: new Map(), stampDpr: 0};
  const known = new Map();
  for (let i = 0; i < n; i++) {
    sales.x[i] = worldX(points[i * 3]);
    sales.y[i] = worldY(points[i * 3 + 1]);
    const r = colors[i * 4], g = colors[i * 4 + 1], b = colors[i * 4 + 2], a = colors[i * 4 + 3];
    const key = rgba32(r, g, b, a);
    let style = known.get(key);
    if (style === undefined) {
      style = sales.styles.length;
      known.set(key, style);
      sales.styles.push(`rgba(${r}, ${g}, ${b}, ${a / 255})`);
    }
    sales.style[i] = style;
  }
  state.sales = sales;
  state.salesVersion++;
  requestDraw();
}

async function onHighlightChanged() {
  if (!state.ready) return;
  // The rings come as coordinates: this map holds no parcel geometry to cut them from.
  const rings = await (await fetch(`${DATA_URL}highlight?v=${Date.now()}`)).json();
  state.highlight = rings.map((ring) => {
    const world = new Float64Array(ring.length);
    for (let i = 0; i < ring.length; i += 2) {
      world[i] = worldX(ring[i]);
      world[i + 1] = worldY(ring[i + 1]);
    }
    return world;
  });
  requestDraw();
}

// --- Startup -----------------------------------------------------------------------------

window.startMap = async function () {
  LP.state = state;  // for looking at from outside (tests, the developer console)
  const bridge = state.bridge = LP.bridge;
  bridge.assignmentChanged.connect(onAssignmentChanged);
  bridge.selectionChanged.connect(onSelectionChanged);
  bridge.fadeChanged.connect(onFadeChanged);
  bridge.salesChanged.connect(onSalesChanged);
  bridge.highlightRings.connect(onHighlightChanged);
  bridge.flyTo.connect(onFlyTo);
  bridge.focusChanged.connect(onFocusChanged);
  bridge.fitBounds.connect(onFitBounds);

  const t0 = performance.now();
  const meta = await (await fetch(DATA_URL + 'meta')).json();
  const [partNbhd, focus] = await Promise.all([
    fetchArray('assignment?v=0', Uint16Array),
    // What the map was showing, when this page replaces an earlier one (see map_controller.py).
    meta.focus ? fetchArray(`focus?v=${meta.focus}`, Uint8Array) : null,
  ]);
  bridge.reportTiming('fetch', performance.now() - t0);
  const basemap = LP.basemap(meta);
  state.basemapUrls = basemap ? basemap.urls : [];
  state.basemapMaxLevel = basemap ? basemap.maxZoom : 0;
  state.basemapDesaturate = basemap ? basemap.desaturate || 0 : 0;
  state.palette = meta.palette;
  state.selected = state.selected || meta.selected || 0;
  state.fade = meta.fade !== false;
  state.nParts = partNbhd.length;
  state.partNbhd = partNbhd;
  state.focus = focus && focus.length ? focus : null;
  const [minLng, minLat, maxLng, maxLat] = meta.bounds;
  state.bounds = [worldX(minLng), worldY(maxLat), worldX(maxLng), worldY(minLat)];
  buildLuts();

  const container = state.container = document.getElementById('map');
  const canvas = state.canvas = document.createElement('canvas');
  canvas.id = 'map2d';
  container.appendChild(canvas);
  state.ctx = canvas.getContext('2d', IN_MEMORY);
  if (!state.ctx) throw new Error('this page cannot draw at all (no 2D canvas)');
  // Should the browser drop the picture all the same, paint everything afresh when it is back.
  canvas.addEventListener('contextrestored', () => { state.colorVersion++; state.salesLayer = null; requestDraw(); });
  state.ready = true;
  resize();
  new ResizeObserver(resize).observe(container);
  Object.assign(state.view, fitView(...state.bounds, 20, MAX_ZOOM));
  setupInput();
  setupLasso(container,
    ([sx, sy]) => { const [wx, wy] = unproject(sx, sy); return [lngOf(wx), latOf(wy)]; },
    (lngLat, mode) => { startTimer('lasso'); bridge.lasso(JSON.stringify(lngLat), mode); },
    () => bridge.clearSelection());

  startTimer('first_render', t0);
  requestDraw();
  onSalesChanged(0);
  if (meta.highlight && meta.highlight.length) onHighlightChanged();
  setStatus(`${meta.n_parcels.toLocaleString()} parcels · compatibility map (no GPU) · click: open neighborhood · `
            + `shift+drag: new sub-neighborhood · ctrl+shift+drag: move parcels into the selected neighborhood · `
            + `right-click: cancel drag · Esc: cancel drag, or clear selection`);
};
})();
