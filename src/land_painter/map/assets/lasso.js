'use strict';
// Lasso: shift + drag. Shared by both map renderers.
//
// ``unproject`` turns a screen point [x, y] into [lng, lat] for the map as it is now;
// ``onDrawn(lngLat, mode)`` gets the finished outline. Shift+drag creates a
// sub-neighborhood ("create"); ctrl+shift+drag moves parcels ("reassign").
// ``onEscape()`` is called for Escape when no drag is in progress (clearing the selection).
// Keys reach this page only while the map has the keyboard focus, so Escape pressed in a
// panel (a text box, a table, a dropdown list) never gets here.

function setupLasso(container, unproject, onDrawn, onEscape) {
  const canvas = document.getElementById('lasso');
  const ctx = canvas.getContext('2d');
  let points = null;
  let pointerId = null;
  let mode = 'create';
  const styles = {
    create: {fill: 'rgba(255, 220, 60, 0.15)', stroke: 'rgba(255, 220, 60, 0.9)'},
    reassign: {fill: 'rgba(80, 200, 255, 0.15)', stroke: 'rgba(80, 200, 255, 0.95)'},
  };

  const resize = () => { canvas.width = container.clientWidth; canvas.height = container.clientHeight; };
  window.addEventListener('resize', resize);
  resize();

  const draw = () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!points || points.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (const [x, y] of points) ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fillStyle = styles[mode].fill;
    ctx.strokeStyle = styles[mode].stroke;
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
  };

  // Abandon an in-progress drag without committing (Escape, right-click, or an
  // OS pointer interruption). Releasing capture that was already released is a
  // no-op worth guarding, so it is wrapped.
  const cancel = () => {
    if (!points) return;
    points = null;
    if (pointerId !== null) {
      try { container.releasePointerCapture(pointerId); } catch (e) { /* already released */ }
      pointerId = null;
    }
    draw();  // points is null now, so this clears the overlay
  };

  // Capture phase so the map never sees shift-drags (it would pan).
  container.addEventListener('pointerdown', (e) => {
    if (!e.shiftKey || e.button !== 0) return;
    e.stopPropagation();
    container.setPointerCapture(e.pointerId);
    pointerId = e.pointerId;
    mode = e.ctrlKey ? 'reassign' : 'create';
    points = [[e.offsetX, e.offsetY]];
  }, true);
  container.addEventListener('pointermove', (e) => {
    if (!points) return;
    e.stopPropagation();
    points.push([e.offsetX, e.offsetY]);
    draw();
  }, true);
  container.addEventListener('pointerup', (e) => {
    if (!points) return;
    e.stopPropagation();
    const screen = points;
    points = null;
    pointerId = null;  // capture is released automatically on pointerup
    draw();
    if (screen.length < 3) return;
    onDrawn(screen.map(unproject), mode);
  }, true);

  container.addEventListener('pointercancel', cancel, true);
  // Right-click during a drag cancels it instead of opening a context menu.
  container.addEventListener('contextmenu', (e) => {
    if (!points) return;
    e.preventDefault();
    e.stopPropagation();
    cancel();
  }, true);
  // Escape cancels a drag in progress, and otherwise clears the selection.
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || e.repeat) return;
    e.stopPropagation();
    if (points) cancel();
    else if (onEscape) onEscape();
  });
}
