// Checks engine.js: node engine/test.mjs
// 1. fast biomes must equal cubiomes, for every 1.18+ version on the page
// 2. a short search must give valid scores for every version
import fs from 'node:fs';
const src = fs.readFileSync(new URL('../engine.js', import.meta.url), 'utf8');
const bytes = Buffer.from(src.match(/ENGINE="([^"]+)"/)[1], 'base64'), no = () => 0;
const { instance } = await WebAssembly.instantiate(bytes, { wasi_snapshot_preview1: { fd_close: no, fd_fdstat_get: no, fd_seek: no, fd_write: no, proc_exit() { throw Error('engine stopped') } } });
const e = instance.exports; e._initialize();
const VERSIONS = { '26.4': 36, '26.2': 34, '1.21.4': 28, '1.21.3': 27, '1.19.4': 24, '1.18.2': 22, '1.17.1': 21, '1.12.2': 15 };
const draw = { climates: (d, z) => d > .75 ? 1 : z < -.28 ? 9 : z > .3 ? 11 : 6, plain: d => d < .6 ? 4 : 1, 'no water': (d, z) => z < 0 ? 9 : 11, 'one dot': d => d < .05 ? 16 : 0 };
let failed = false;
for (const [name, id] of Object.entries(VERSIONS)) {
  let t; e.setup(id);
  let bad = 0; if (id > 21) for (let i = 0; i < 100; i++) bad += e.check(i * 7919 - 5e5, i * 104729);
  let rate = [];
  for (const [label, f] of Object.entries(draw)) for (const reach of [0, 2, 12]) for (const width of [1536, 4096, 10240]) {
    const g = new Uint8Array(e.memory.buffer, e.targetPtr(), 6400);
    for (let i = 0; i < 6400; i++) { const x = (i % 80) / 40 - .9875, z = (i / 80 | 0) / 40 - .9875; g[i] = f(Math.hypot(x, z), z); }
    e.setTarget(width, reach); const n = id > 21 ? 4096 : 512; t = performance.now();
    for (let i = 0; i < 2; i++) {
      const k = e.run(i * 7777 + width, reach, n), r = new Float32Array(e.memory.buffer, e.resPtr(), k * 8), p = new Int32Array(e.memory.buffer, e.resPtr(), k * 8);
      for (let j = 0; j < k; j++) { const [s, shape, bio] = r.slice(j * 8 + 4, j * 8 + 7), far = Math.max(Math.abs(p[j * 8 + 2]), Math.abs(p[j * 8 + 3]));
        const ok = s >= 0 && s <= 1.001 && shape >= 0 && shape <= 1 && (bio === -1 || bio >= 0 && bio <= 1) && far <= width * (reach / 10 + .06) + 1 && (reach || !far);
        if (!ok) { failed = true; console.log('BAD', name, label, reach, width, s, shape, bio, far); } }
    }
    if (width === 4096 && label === 'climates') rate.push(Math.round(n * 2 / (performance.now() - t) * 1e3));
  }
  if (bad) failed = true;
  console.log(name.padEnd(7), id > 21 ? `${bad} of 40000 points differ` : 'older generator', '| seeds/s exact, close, far:', rate.join(', '));
}
console.log(failed ? 'FAILED' : 'all good'); process.exit(failed ? 1 : 0);
