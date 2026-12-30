'use strict';
// Decides how the map is drawn, then loads that renderer.
//
// The GPU map (map.js, deck.gl) needs WebGL 2. Where there is none, which is most virtual
// machines, the page would otherwise sit blank with no error; so this looks first, and loads
// the tile map (map2d.js) instead, which needs only a 2D canvas. Python can also ask for
// either one outright (?renderer=gpu|tiles; the default, auto, decides here).
//
// Whatever is chosen is reported to Python (bridge.rendererStarted), and a renderer that
// then cannot draw says so (LP.fail -> bridge.mapFailed) so Python can restart with tiles.

const LP = (() => {
  const params = new URLSearchParams(location.search);
  const statusEl = document.getElementById('status');
  const lp = {
    bridge: null,
    renderer: '',
    rendered: false,  // set by the renderer once its first picture is on screen
    failed: false,
    // Data URLs are per map view (several windows can be open at once); see map/scheme.py.
    DATA_URL: `app://data/${params.get('view')}/`,
    setStatus(text) { statusEl.textContent = text; },
    // The basemap from meta ({urls, maxZoom, attribution} or null); shows its credit line.
    // The attribution is HTML built in Python (map/basemap.py), where custom text is escaped.
    basemap(meta) {
      const basemap = meta.basemap && meta.basemap.urls && meta.basemap.urls.length ? meta.basemap : null;
      document.getElementById('attribution').innerHTML = basemap ? basemap.attribution || '' : '';
      return basemap;
    },
    async fetchArray(name, Type, options) {
      const response = await fetch(lp.DATA_URL + name, options);
      if (!response.ok) throw new Error(`fetch ${name}: ${response.status}`);
      return new Type(await response.arrayBuffer());
    },
    fail(reason) {
      if (lp.failed) return;
      lp.failed = true;
      lp.setStatus(`The map could not be drawn: ${reason}`);
      if (lp.bridge) lp.bridge.mapFailed(String(reason));
    },
  };
  return lp;
})();

// WebGL that runs on the CPU: it draws, but far too slowly for a county of parcels.
const SOFTWARE_WEBGL = /swiftshader|llvmpipe|softpipe|software|basic render/i;

function probeWebGL() {
  const found = {webgl2: false, software: false, renderer: '', dpr: window.devicePixelRatio || 1};
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (gl) {
      found.webgl2 = true;
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      found.renderer = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
      const strict = document.createElement('canvas').getContext('webgl2', {failIfMajorPerformanceCaveat: true});
      found.software = !strict || SOFTWARE_WEBGL.test(found.renderer);
      for (const context of [gl, strict]) {
        const lose = context && context.getExtension('WEBGL_lose_context');
        if (lose) lose.loseContext();  // the probes are not needed again
      }
    }
  } catch (error) {
    found.error = String(error);
  }
  return found;
}

function chooseRenderer(asked, why, found) {
  if (asked === 'tiles') return ['tiles', why || ''];
  if (!found.webgl2) return ['tiles', 'this computer gives the map no GPU to draw with (WebGL 2 is not available)'];
  if (asked !== 'gpu' && found.software) {
    return ['tiles', `the only graphics available here are drawn in software (${found.renderer})`];
  }
  return ['gpu', ''];
}

const RENDERER_SCRIPTS = {
  gpu: ['vendor/deck.gl.min.js', 'lasso.js', 'map.js'],
  tiles: ['lasso.js', 'map2d.js'],
};

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`could not load ${src}`));
    document.body.appendChild(script);
  });
}

new QWebChannel(qt.webChannelTransport, async (channel) => {
  LP.bridge = channel.objects.bridge;
  window.addEventListener('error', (e) => LP.bridge.log(`js error: ${e.message}`));
  // A GPU map that cannot get its graphics context fails inside a promise, not with an error.
  window.addEventListener('unhandledrejection', (e) => {
    const reason = (e.reason && e.reason.message) || String(e.reason);
    LP.bridge.log(`unhandled rejection: ${reason}`);
    if (LP.renderer === 'gpu' && !LP.rendered) LP.fail(reason);
  });
  LP.bridge.jsReady();

  const params = new URLSearchParams(location.search);
  const found = probeWebGL();
  const [renderer, reason] = chooseRenderer(params.get('renderer') || 'auto', params.get('why'), found);
  LP.renderer = renderer;
  LP.bridge.rendererStarted(renderer, reason, JSON.stringify(found));
  try {
    for (const src of RENDERER_SCRIPTS[renderer]) await loadScript(src);
    await window.startMap();
  } catch (error) {
    LP.bridge.log(`load failed: ${(error && error.stack) || error}`);
    LP.fail((error && error.message) || String(error));
  }
});
