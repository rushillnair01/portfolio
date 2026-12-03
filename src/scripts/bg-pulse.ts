// Background colour fields pulse while the cursor moves over the page, then settle back.
// Uses the individual `scale` / `translate` properties so the CSS drift animation (on `transform`) keeps running.
export function startBgPulse() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const root = document.querySelector<HTMLElement>('.bg-layers');
  if (!root) return;
  const fields = [...root.querySelectorAll<HTMLElement>('span:not(.glow)')];
  const glow = root.querySelector<HTMLElement>('.glow');

  let energy = 0, raf = 0, last = 0;
  let tx = innerWidth / 2, ty = innerHeight / 2, gx = tx, gy = ty;

  const frame = (now: number) => {
    const dt = Math.min(0.05, (now - (last || now)) / 1000);
    last = now;
    energy *= Math.pow(0.35, dt);                 // fades out over ~2-3 s once the cursor stops
    gx += (tx - gx) * Math.min(1, dt * 6);
    gy += (ty - gy) * Math.min(1, dt * 6);
    const t = now / 1000;
    const nx = gx / innerWidth - 0.5, ny = gy / innerHeight - 0.5;
    fields.forEach((el, i) => {
      const beat = Math.sin(t * Math.PI * 2 * 0.85 + i * 1.4);
      el.style.scale = String(1 + energy * (0.1 + 0.06 * beat));
      el.style.translate = `${nx * energy * (3 + i)}vmax ${ny * energy * (3 + i)}vmax`;
    });
    if (glow) {
      const beat = Math.sin(t * Math.PI * 2 * 1.1);
      glow.style.transform = `translate3d(${gx}px, ${gy}px, 0) scale(${1 + 0.16 * beat})`;
      glow.style.opacity = String(Math.min(1, energy * 1.4) * (0.75 + 0.25 * beat));
    }
    if (energy > 0.003) raf = requestAnimationFrame(frame);
    else {
      raf = 0; last = 0;
      fields.forEach((el) => { el.style.scale = ''; el.style.translate = ''; });
      if (glow) glow.style.opacity = '0';
    }
  };

  addEventListener('pointermove', (e) => {
    tx = e.clientX; ty = e.clientY;
    energy = Math.min(1, energy + 0.08);
    if (!raf) raf = requestAnimationFrame(frame);
  }, { passive: true });
}
