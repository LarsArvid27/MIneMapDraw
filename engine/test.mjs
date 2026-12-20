// Checks engine.js: node engine/test.mjs
// 1. fast biomes must equal cubiomes, for every 1.18+ version on the page
// 2. short searches must give valid results for every version, distance and size setting
// 3. the reported land/water match must agree with a map drawn at the reported place and width
import fs from 'node:fs';
const src = fs.readFileSync(new URL('../engine.js', import.meta.url), 'utf8');
const bytes = Buffer.from(src.match(/ENGINE="([^"]+)"/)[1], 'base64'), no = () => 0;
const { instance } = await WebAssembly.instantiate(bytes, { wasi_snapshot_preview1: { fd_close: no, fd_fdstat_get: no, fd_seek: no, fd_write: no, proc_exit() { throw Error('engine stopped') } } });
const e = instance.exports; e._initialize();
const VERSIONS = { '26.4': 36, '26.2': 34, '1.21.4': 28, '1.21.3': 27, '1.19.4': 24, '1.18.2': 22, '1.17.1': 21, '1.12.2': 15 };
const DRAW = { climates: (d, z) => d > .75 ? 1 : z < -.28 ? 9 : z > .3 ? 11 : 6, plain: d => d < .6 ? 4 : 1, 'no water': (d, z) => z < 0 ? 9 : 11, 'one dot': d => d < .05 ? 16 : 0, 'all land': () => 4, islands: (d, z, x) => Math.min(Math.hypot(Math.abs(x) - .45, z + .45), Math.hypot(Math.abs(x) - .4, z - .25)) < .28 ? 4 : 1, ring: (d) => d < .1 || d > .25 && d < .62 ? 4 : 1, 'loose lake': d => d < .3 ? 1 : d < .6 ? 4 : 0 };
const OCEAN = new Set([0, 10, 24, 44, 45, 46, 47, 48, 49, 50]), RIVER = new Set([7, 11]);
const Z = e.resSize() / 4; let failed = false; const bad = (...a) => { failed = true; console.log('BAD', ...a); };
for (const [name, id] of Object.entries(VERSIONS)) {
  e.setup(id); let diff = 0, gap = 0, shown = 0, found = 0; const rate = [];
  if (id > 21) for (let i = 0; i < 50; i++) diff += e.check(i * 7919 - 5e5, i * 104729);
  if (diff) bad(name, diff, 'points differ from cubiomes');
  for (const [label, f] of Object.entries(DRAW)) for (const reach of [0, 2, 12]) for (const sizes of [0, 1, 2]) for (const width of [1536, 10240, 4096]) {
    if (id !== 36 && id !== 15 && (width !== 4096 || (label !== 'climates' && sizes !== 1))) continue;
    const t = new Uint8Array(6400).map((_, i) => { const x = (i % 80) / 40 - .9875, z = (i / 80 | 0) / 40 - .9875; return f(Math.hypot(x, z), z, x); });
    new Uint8Array(e.memory.buffer, e.targetPtr(), 6400).set(t); const aim = label === 'plain' ? 1 : 2; e.setTarget(width, reach, sizes, aim); const wi = e.islands(), wl = e.lakes();
    const pieces = { plain: [1, 0], islands: [4, 0], ring: [2, 1], 'loose lake': [1, 1] }[label] ?? [-1, -1]; if (wi !== pieces[0] || wl !== pieces[1]) bad(name, label, 'pieces', wi, wl);
    let seen = 0, bar = 0, got = 0; const n = id > 21 ? 1024 : 64, t0 = performance.now();
    while (performance.now() - t0 < (label === 'ring' ? 900 : width === 4096 && label === 'climates' ? 400 : 40)) {
      const k = e.run(seen + width, reach * 3 + sizes, n, bar, seen); seen += n; got += k;
      const r = new Float32Array(e.memory.buffer, e.resPtr(), k * Z).slice(), p = new Int32Array(e.memory.buffer, e.resPtr(), k * Z).slice();
      for (let j = 0; j < k; j++) {
        const [lo, hi, cx, cz] = p.slice(j * Z), w = p[j * Z + 7], [s, shape, bio] = r.slice(j * Z + 4, j * Z + 7), far = Math.max(Math.abs(cx), Math.abs(cz)), span = [1, 2 ** .5, 2][sizes];
        if (!(s >= 0 && s <= 1.001 && shape >= 0 && shape <= 1 && (bio === -1 || bio >= 0 && bio <= 1))) bad(name, label, 'score', s, shape, bio);
        if (far > w * (reach / 10 + .05) + 2 || (!reach && far)) bad(name, label, 'too far', far, w, reach);
        if (w < width / span - 1 || w > width * span + 1) bad(name, label, 'size', w, width, sizes);
        if (p[j * Z + 8] > wi || p[j * Z + 9] > wl || p[j * Z + 8] < Math.min(wi, 0)) bad(name, label, 'counts', p[j * Z + 8], p[j * Z + 9]);
        if (j && r[(j - 1) * Z + 4] < s) bad(name, label, 'order');
        if (shown++ % 40 === 0) { // draw it and compare
          e.render(lo, hi, cx, cz, w, 160); const m = new Uint8Array(e.memory.buffer, e.imgPtr(), 25600); let ok = 0, all = 0;
          for (let i = 0; i < 25600; i++) { const a = t[((i / 160 | 0) >> 1) * 80 + ((i % 160) >> 1)]; if (!a) continue; all++; ok += RIVER.has(m[i]) || (a < 4) === OCEAN.has(m[i]); }
          const g = Math.abs(ok / all - shape); if (label !== 'one dot') gap = Math.max(gap, g);
        }
      }
    }
    found += got; if (!got && label !== 'one dot') bad(name, label, 'nothing found', reach, sizes, width);
    if (width === 4096 && label === 'climates' && !sizes) rate.push(Math.round(seen / (performance.now() - t0) * 1e3));
  }
  if (gap > .08) bad(name, 'drawn map disagrees by', gap);
  console.log(name.padEnd(7), id > 21 ? `${diff} of 80000 points differ` : 'older generator', `| ${found} results | map check within ${(gap * 100).toFixed(1)}% | seeds/s exact, close, far: ${rate.join(', ')}`);
}
console.log(failed ? 'FAILED' : 'all good'); process.exit(failed ? 1 : 0);
