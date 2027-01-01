'use strict';
// The GPU map (deck.gl over WebGL 2). boot.js loads this when the GPU can draw the map,
// and map2d.js when it cannot.
// Rendering and input layer only: all computation happens in Python.
// Geometry is fetched once from app://data; afterwards only the per-part
// neighborhood array (Uint16) is re-fetched when assignments change.

const {Deck, MapView, SolidPolygonLayer, PathLayer, IconLayer, TileLayer, BitmapLayer,
       WebMercatorViewport, FlyToInterpolator} = deck;

const OUTLINE_MIN_ZOOM = 15;
// How translucent the parcels are, and the fading of neighborhoods not selected: LP.neighborhoodColors.
// Focus (parcels linked from a Compare bar): focused parcels stand out, the rest fade.
const ALPHA_FOCUS = 230;
const ALPHA_UNFOCUSED = 18;
const FIT_MAX_ZOOM = 18;

// The basemap (tile URL templates, deepest zoom, credit line) comes from Python via
// meta.basemap; see map/basemap.py. Null means no basemap is drawn.
const BASEMAP_DEBOUNCE_MS = 200;

const state = {
  bridge: null,
  deck: null,
  starts: null,       // Uint32Array, nParts + 1
  fillData: null,     // binary data object for the fill layer (identity kept stable)
  outlineData: null,
  positions: null,    // Float64Array of all vertices (kept for highlight outlines)
  salesData: null,    // binary data for sale points, or null
  salesRingData: null, // the same points without colours, for the markers' dark rings
  salesShapes: null,  // Uint8Array, marker per sale (LP.SALE_SHAPES)
  salesVersion: 0,
  basemap: null,      // {urls, maxZoom, attribution} from meta, or null for no basemap
  highlight: [],      // [{path}] outlines of the highlighted parcel
  partNbhd: null,     // Uint16Array, neighborhood index per part
  focus: null,        // Uint8Array per part (1 = focused), or null when nothing is focused
  palette: [],        // [{name, parent, color}]
  selected: 0,
  fade: true,         // the neighborhoods not selected drawn mostly grey
  colorVersion: 0,
  zoom: 0,
  pendingTimer: null, // {name, t0}: reported after the next render
};

const {DATA_URL, fetchArray, setStatus} = LP;

function buildColors() {
  const {starts, partNbhd, palette, selected, focus} = state;
  const lut = LP.neighborhoodColors(palette, selected, state.fade);
  const nParts = partNbhd.length;
  const colors = new Uint8Array(starts[nParts] * 4);
  for (let p = 0; p < nParts; p++) {
    const o = partNbhd[p] * 4;
    const r = lut[o], g = lut[o + 1], b = lut[o + 2];
    // While a focus is shown it decides the alpha; otherwise the selection does.
    const a = focus ? (focus[p] ? ALPHA_FOCUS : ALPHA_UNFOCUSED) : lut[o + 3];
    for (let v = starts[p] * 4, end = starts[p + 1] * 4; v < end; v += 4) {
      colors[v] = r; colors[v + 1] = g; colors[v + 2] = b; colors[v + 3] = a;
    }
  }
  return colors;
}

function recolor() {
  // Swap only the color buffer; the data object's identity is unchanged so
  // deck.gl does not re-tessellate the polygons.
  state.fillData.attributes.getFillColor = {value: buildColors(), size: 4, normalized: true};
  state.colorVersion++;
  render();
}

function render() {
  const layers = [];
  // Basemap first so it sits beneath the parcels. Not pickable, so clicks and
  // the hover cursor still resolve to parcels and sales above it. Omitted
  // entirely when there is no basemap. Past maxZoom the deepest tiles are enlarged.
  if (state.basemap) {
    layers.push(new TileLayer({
      id: 'basemap',
      data: state.basemap.urls,
      minZoom: 0,
      maxZoom: state.basemap.maxZoom,
      // Fetch only once the view has settled: a fly-to otherwise asks for tiles at every zoom
      // level it passes through, a burst that tile servers (OpenStreetMap's) treat as abuse.
      debounceTime: BASEMAP_DEBOUNCE_MS,
      tileSize: 256,
      onTileError: (err) => state.bridge.log(`tile error: ${(err && err.message) || err}`),
      renderSubLayers: (props) => {
        const {boundingBox} = props.tile;
        return new BitmapLayer(props, {
          data: null,
          image: props.data,
          desaturate: state.basemap.desaturate || 0,  // keeps the street map behind the parcel colors
          bounds: [boundingBox[0][0], boundingBox[0][1], boundingBox[1][0], boundingBox[1][1]],
        });
      },
    }));
  }
  layers.push(
    new SolidPolygonLayer({
      id: 'parcels',
      data: state.fillData,
      _normalize: false,
      _windingOrder: 'CCW',
      pickable: true,
      updateTriggers: {getFillColor: state.colorVersion},
    }),
    new PathLayer({
      id: 'outlines',
      data: state.outlineData,
      _pathType: 'open',
      getColor: [20, 20, 20, 160],
      getWidth: 1,
      widthUnits: 'pixels',
      visible: state.zoom >= OUTLINE_MIN_ZOOM,
    }),
    new PathLayer({
      id: 'highlight',
      data: state.highlight,
      positionFormat: 'XY',
      getPath: (d) => d.path,
      getColor: [255, 220, 60, 255],
      getWidth: 3,
      widthUnits: 'pixels',
    }),
  );
  if (state.salesData) {
    // Each marker is two icons from one atlas: a dark ring, and the sale's colour inside it.
    const shapes = state.salesShapes;
    const common = {
      pickable: true,
      iconAtlas: saleAtlas().canvas,
      iconMapping: saleAtlas().mapping,
      sizeUnits: 'pixels',
      getSize: LP.SALE_MARKER,
      updateTriggers: {getIcon: state.salesVersion},
    };
    layers.push(
      // The ring's data has positions only, so its colour comes from SALE_RING.
      new IconLayer({...common, id: 'sales-ring', data: state.salesRingData, getColor: SALE_RING,
                     getIcon: (_, {index}) => `${LP.SALE_SHAPES[shapes[index]] || 'circle'}-ring`}),
      new IconLayer({...common, id: 'sales', data: state.salesData,
                     getIcon: (_, {index}) => LP.SALE_SHAPES[shapes[index]] || 'circle'}),
    );
  }
  state.deck.setProps({layers});
}

function startTimer(name, t0 = performance.now()) {
  state.pendingTimer = {name, t0};
}

function onAfterRender() {
  const timer = state.pendingTimer;
  if (!timer) return;
  state.pendingTimer = null;
  // Wait one more frame so the GPU has actually presented the result.
  requestAnimationFrame(() => {
    if (timer.name === 'first_render') LP.rendered = true;
    state.bridge.reportTiming(timer.name, performance.now() - timer.t0);
    if (timer.name === 'first_render' && state.afterFirstRender) {
      const next = state.afterFirstRender;
      state.afterFirstRender = null;
      next();
    }
  });
}

async function onAssignmentChanged(version, paletteJson) {
  if (!state.deck) return;  // still loading: the first fetch gets the current assignment
  const t0 = performance.now();
  state.palette = JSON.parse(paletteJson);
  state.partNbhd = await fetchArray(`assignment?v=${version}`, Uint16Array);
  if (!state.pendingTimer) startTimer('recolor', t0);
  recolor();
}

async function onSalesChanged(version) {
  const [points, colors, shapes] = await Promise.all([
    fetchArray(`sale_points?v=${version}`, Float64Array),
    fetchArray(`sale_colors?v=${version}`, Uint8Array),
    fetchArray(`sale_shapes?v=${version}`, Uint8Array),
  ]);
  const length = Math.min(points.length / 3, colors.length / 4, shapes.length);
  state.salesShapes = shapes;
  state.salesVersion++;
  const position = {value: points, size: 3};
  state.salesData = length ? {
    length,
    attributes: {getPosition: position, getColor: {value: colors, size: 4, normalized: true}},
  } : null;
  state.salesRingData = length ? {length, attributes: {getPosition: position}} : null;
  render();
}

// The sale-marker icon atlas, drawn once: for each shape, its fill (white; the layer tints
// it with the sale's colour) and a ring 1 px wide just outside it.
const SALE_RING = [20, 20, 20, 220];
const ATLAS_SCALE = 4;  // atlas pixels per CSS pixel, so markers stay crisp on any screen
let atlas = null;

function saleAtlas() {
  if (atlas) return atlas;
  const cell = LP.SALE_MARKER * ATLAS_SCALE, half = LP.SALE_MARKER / 2;
  const canvas = document.createElement('canvas');
  canvas.width = cell * LP.SALE_SHAPES.length * 2;
  canvas.height = cell;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = ctx.strokeStyle = '#fff';
  ctx.lineJoin = 'round';
  const mapping = {};
  LP.SALE_SHAPES.forEach((name, shape) => {
    for (const ring of [false, true]) {
      const x = cell * (shape * 2 + (ring ? 1 : 0));
      ctx.setTransform(ATLAS_SCALE, 0, 0, ATLAS_SCALE, x, 0);
      ctx.beginPath();
      LP.saleShapePath(ctx, shape, half, half);
      if (ring) {
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.globalCompositeOperation = 'destination-out';  // keep only the outer half
        ctx.fill();
        ctx.globalCompositeOperation = 'source-over';
      } else {
        ctx.fill();
      }
      mapping[ring ? `${name}-ring` : name] = {x, y: 0, width: cell, height: cell,
                                               anchorX: cell / 2, anchorY: cell / 2, mask: true};
    }
  });
  atlas = {canvas, mapping};
  return atlas;
}

function onHighlightRings(rangesJson) {
  if (!state.deck) return;
  state.highlight = JSON.parse(rangesJson).map(([s, e]) => ({path: state.positions.subarray(s * 2, e * 2)}));
  render();
}

function onFlyTo(longitude, latitude, zoom) {
  if (!state.deck) return;
  state.deck.setProps({initialViewState: {
    longitude, latitude, zoom, pitch: 0, bearing: 0,
    transitionDuration: 700, transitionInterpolator: new FlyToInterpolator(),
  }});
}

async function onFocusChanged(version) {
  const mask = await fetchArray(`focus?v=${version}`, Uint8Array);
  state.focus = mask.length ? mask : null;
  recolor();
}

function onFitBounds(minLng, minLat, maxLng, maxLat) {
  const canvas = state.deck.getCanvas();
  const viewport = new WebMercatorViewport({width: canvas.clientWidth, height: canvas.clientHeight});
  // A single parcel (or a tiny area) still gets a little room around it
  const pad = 0.0005;
  const {longitude, latitude, zoom} = viewport.fitBounds(
    [[minLng - pad, minLat - pad], [maxLng + pad, maxLat + pad]], {padding: 40});
  onFlyTo(longitude, latitude, Math.min(zoom, FIT_MAX_ZOOM));
}

function onSelectionChanged(index) {
  state.selected = index;
  if (!state.deck) return;
  startTimer('select');
  recolor();
}

function onFadeChanged(on) {
  state.fade = on;
  if (state.deck) recolor();
}

// --- Startup -----------------------------------------------------------------

async function loadData() {
  const t0 = performance.now();
  const meta = await (await fetch(DATA_URL + 'meta')).json();
  state.basemap = LP.basemap(meta);
  const [positions, starts, ringStarts, indices, partNbhd, focus] = await Promise.all([
    fetchArray('positions', Float64Array),
    fetchArray('starts', Uint32Array),
    fetchArray('rings', Uint32Array),
    fetchArray('indices', Uint32Array),
    fetchArray('assignment?v=0', Uint16Array),
    // What the map was showing, when this page replaces an earlier one (see map_controller.py).
    meta.focus ? fetchArray(`focus?v=${meta.focus}`, Uint8Array) : null,
  ]);
  state.bridge.reportTiming('fetch', performance.now() - t0);

  const nParts = partNbhd.length;
  const startIndices = starts.subarray(0, nParts);
  state.starts = starts;
  state.positions = positions;
  state.partNbhd = partNbhd;
  state.palette = meta.palette;
  state.selected = state.selected || meta.selected || 0;  // a selection made while loading wins
  state.fade = meta.fade !== false;
  state.focus = focus && focus.length ? focus : null;
  state.highlight = (meta.highlight || []).map(([s, e]) => ({path: positions.subarray(s * 2, e * 2)}));
  // Triangles come precomputed (holes included), so deck.gl skips tessellation.
  state.fillData = {
    length: nParts,
    startIndices,
    attributes: {getPolygon: {value: positions, size: 2}, indices},
  };
  // One path per ring, so hole outlines are not joined to their exterior.
  const nRings = ringStarts.length - 1;
  state.outlineData = {
    length: nRings,
    startIndices: ringStarts.subarray(0, nRings),
    attributes: {getPath: {value: positions, size: 2}},
  };

  const container = document.getElementById('map');
  const [minX, minY, maxX, maxY] = meta.bounds;
  const fitted = new WebMercatorViewport({width: container.clientWidth, height: container.clientHeight})
    .fitBounds([[minX, minY], [maxX, maxY]], {padding: 20});
  state.zoom = fitted.zoom;

  state.deck = new Deck({
    parent: container,
    views: new MapView({repeat: false}),
    initialViewState: {longitude: fitted.longitude, latitude: fitted.latitude, zoom: fitted.zoom},
    controller: {dragRotate: false, touchRotate: false, doubleClickZoom: false, keyboard: false},
    getCursor: ({isHovering}) => (isHovering ? 'pointer' : 'grab'),
    onClick: (info) => {
      if (!info.layer || info.index < 0) return;
      if (info.layer.id === 'sales' || info.layer.id === 'sales-ring') state.bridge.clickSale(info.index);
      else if (info.layer.id === 'parcels') state.bridge.clickPart(info.index);
    },
    onViewStateChange: ({viewState}) => {
      const crossed = (viewState.zoom >= OUTLINE_MIN_ZOOM) !== (state.zoom >= OUTLINE_MIN_ZOOM);
      state.zoom = viewState.zoom;
      if (crossed) render();
    },
    onAfterRender,
    onError: (error) => {
      state.bridge.log(`deck error: ${error}`);
      // Before anything has been drawn, an error means the GPU cannot draw this map.
      if (!LP.rendered) LP.fail((error && error.message) || String(error));
    },
  });
  // The GPU can be taken away later too (a remote desktop session connecting does it).
  // deck.gl does not recover from that, so Python restarts the map on tiles.
  container.addEventListener('webglcontextlost', () => LP.fail('the GPU stopped drawing (WebGL context lost)'), true);
  setupLasso(container,
    (point) => state.deck.getViewports()[0].unproject(point),
    (lngLat, mode) => { startTimer('lasso'); state.bridge.lasso(JSON.stringify(lngLat), mode); },
    () => state.bridge.clearSelection());

  startTimer('first_render', t0);
  recolor();
  state.afterFirstRender = () => onSalesChanged(0);  // sale points once parcels are on screen
  setStatus(`${meta.n_parcels.toLocaleString()} parcels · click: open neighborhood · `
            + `shift+drag: new sub-neighborhood · ctrl+shift+drag: move parcels into the selected neighborhood · `
            + `right-click: cancel drag · Esc: cancel drag, or clear selection`);
}

window.startMap = async function () {
  state.bridge = LP.bridge;
  state.bridge.assignmentChanged.connect(onAssignmentChanged);
  state.bridge.selectionChanged.connect(onSelectionChanged);
  state.bridge.fadeChanged.connect(onFadeChanged);
  state.bridge.salesChanged.connect((v) => { if (state.deck) onSalesChanged(v); });
  state.bridge.highlightRings.connect(onHighlightRings);
  state.bridge.flyTo.connect(onFlyTo);
  state.bridge.focusChanged.connect((v) => { if (state.deck) onFocusChanged(v); });
  state.bridge.fitBounds.connect((a, b, c, d) => { if (state.deck) onFitBounds(a, b, c, d); });
  await loadData();
};
