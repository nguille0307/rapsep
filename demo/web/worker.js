// rapsep in the browser: the app's s5 int8 model, split into small ONNX files. WebAssembly stops at 4 GB and phones
// close a tab long before that, so the big part (the mask heads, 406 of 435 MB) is loaded, run and released in 21 pieces.
// Same weights, STFT, 1 s crossfade and "mix - vocals + correction" as rapsep/motor.py. No Cleanup here.
import * as ort from "./ort/ort.wasm.min.mjs";

const SR = 44100, N = 8 * SR, HOP = 441, FFT = 2048, BINS = 1025, FR = 801, BANDS = 60, DIM = 384;
const STEP = 7 * SR, FADE = SR;
let ROWS_T = 12, ROWS_F = 80;                         // bands per run on the time axis, frames per run on the band axis
const two = i => String(i).padStart(2, "0");
const BODY = ["in", ...Array.from({ length: 12 }, (_, i) => "t" + two(i))];
const HEADS = [[0, 3], [3, 6], [6, 9], [9, 12], [12, 15], [15, 18], [18, 21], [21, 24], [24, 27], [27, 30], [30, 33], [33, 36],
  [36, 39], [39, 42], [42, 45], [45, 48], [48, 51], [51, 54], [54, 56], [56, 58], [58, 60]];      // bands in h00 … h20
const FILES = [...BODY.map(n => n + ".onnx"), ...HEADS.map((_, i) => `h${two(i)}.onnx`), "merge.bin"];
const say = (type, more) => postMessage({ type, ...more });

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
const cores = navigator.hardwareConcurrency || 4;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, Math.floor(cores / 2))) : 1;

// ---------------------------------------------------------------- weights: downloaded once, kept in the browser cache
const CACHE = "rapsep-s5-2", kept = {};                             // kept: only what the browser refused to cache
let parts = null, rows = null;
async function bytes(file, onBytes) {
  if (kept[file]) return kept[file];
  const url = new URL(`./model/${file}`, import.meta.url).href;
  const cache = await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(url);
  if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onBytes?.(b.length); return b; }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not download ${file} (HTTP ${r.status})`);
  const chunks = []; let size = 0;
  for (const rd = r.body.getReader(); ;) {
    const { done, value } = await rd.read();
    if (done) break;
    chunks.push(value); size += value.length; onBytes?.(value.length);
  }
  const b = new Uint8Array(size); let at = 0;
  for (const c of chunks) { b.set(c, at); at += c.length; }
  try { await cache.put(url, new Response(b)); } catch { kept[file] = b; }
  return b;
}
const session = b => ort.InferenceSession.create(b, { executionProviders: ["wasm"], enableMemPattern: false });
async function load() {
  if (parts) return;
  caches.delete("rapsep-s5-1").catch(() => {});                     // the first version of this page
  let got = 0, last = 0; const p = {};
  for (const f of FILES) {
    const b = await bytes(f, k => { got += k; if (performance.now() - last > 100) { last = performance.now(); say("download", { mb: got / 1e6 }); } });
    if (f === "merge.bin") {                                        // each of the 2050 output rows adds up to two band rows, × a weight
      const m = new Float32Array(b.buffer), R = 2 * BINS; rows = { to: {}, w: m.slice(2 * R) };
      for (let i = 0; i < 2 * R; i++) (rows.to[m[i]] ??= []).push(i % R);
    } else if (f[0] !== "h") p[f.slice(0, 3).replace(".", "")] = await session(b);
  }
  parts = p;
}

// ---------------------------------------------------------------- STFT / iSTFT (torch.stft: periodic Hann, centered, reflect)
const WIN = Float64Array.from({ length: FFT }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT));
const COS = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.cos(2 * Math.PI * i / FFT));
const SIN = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.sin(2 * Math.PI * i / FFT));
const REV = Uint16Array.from({ length: FFT }, (_, i) => { let r = 0; for (let b = 0; b < 11; b++) r |= ((i >> b) & 1) << (10 - b); return r; });
function fft(re, im, inv) {
  for (let i = 0; i < FFT; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= FFT; len <<= 1) {
    const h = len >> 1, st = FFT / len;
    for (let i = 0; i < FFT; i += len) for (let k = 0; k < h; k++) {
      const c = COS[k * st], s = inv ? SIN[k * st] : -SIN[k * st], a = i + k, b = a + h;
      const x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
}
function stft(ch) {                                                 // two real channels per FFT → (2050, 801, 2)
  const out = new Float32Array(2 * BINS * FR * 2), re = new Float64Array(FFT), im = new Float64Array(FFT);
  const at = i => i < 0 ? -i : i >= N ? 2 * (N - 1) - i : i;
  for (let t = 0; t < FR; t++) {
    for (let i = 0; i < FFT; i++) { const j = at(t * HOP - FFT / 2 + i); re[i] = ch[0][j] * WIN[i]; im[i] = ch[1][j] * WIN[i]; }
    fft(re, im, false);
    for (let f = 0; f < BINS; f++) {
      const g = (FFT - f) % FFT, a = (2 * f * FR + t) * 2, b = ((2 * f + 1) * FR + t) * 2;
      out[a] = (re[f] + re[g]) / 2; out[a + 1] = (im[f] - im[g]) / 2;
      out[b] = (im[f] + im[g]) / 2; out[b + 1] = (re[g] - re[f]) / 2;
    }
  }
  return out;
}
function istft(spec, mask, off) {                                   // spec × complex mask → two channels
  const L = N + FFT, y = [new Float64Array(L), new Float64Array(L)], w = new Float64Array(L), re = new Float64Array(FFT), im = new Float64Array(FFT);
  for (let t = 0; t < FR; t++) {
    re.fill(0); im.fill(0);
    for (let f = 1; f < BINS; f++) {                                // bin 0 stays at zero, as in the model
      const a = (2 * f * FR + t) * 2, b = ((2 * f + 1) * FR + t) * 2;
      const lr = spec[a] * mask[off + a] - spec[a + 1] * mask[off + a + 1]; let li = spec[a] * mask[off + a + 1] + spec[a + 1] * mask[off + a];
      const rr = spec[b] * mask[off + b] - spec[b + 1] * mask[off + b + 1]; let ri = spec[b] * mask[off + b + 1] + spec[b + 1] * mask[off + b];
      if (f === FFT / 2) { re[f] = lr; im[f] = rr; continue; }
      re[f] = lr - ri; im[f] = li + rr; re[FFT - f] = lr + ri; im[FFT - f] = rr - li;
    }
    fft(re, im, true);
    for (let i = 0, p = t * HOP; i < FFT; i++, p++) { y[0][p] += re[i] / FFT * WIN[i]; y[1][p] += im[i] / FFT * WIN[i]; w[p] += WIN[i] * WIN[i]; }
  }
  return y.map(c => Float32Array.from({ length: N }, (_, i) => c[i + FFT / 2] / Math.max(w[i + FFT / 2], 1e-11)));
}

// ---------------------------------------------------------------- the model, piece by piece
const f32 = (d, s) => new ort.Tensor("float32", d, s), posCache = {};
const pos = (n, len) => posCache[n + "x" + len] ??= new ort.Tensor("int64", BigInt64Array.from({ length: n * len }, (_, i) => BigInt(i % len)), [n, len]);
async function model(spec, tick) {
  let x = (await parts.in.run({ x: f32(spec, [1, 2 * BINS, FR, 2]) })).y.data;           // (band, frame, dim)
  for (let l = 0; l < 12; l++) {
    const s = parts[BODY[l + 1]], y = new Float32Array(x.length);
    if (l % 2 === 0) for (let i = 0; i < BANDS; i += ROWS_T) {
      const n = Math.min(ROWS_T, BANDS - i), o = FR * DIM;
      y.set((await s.run({ x: f32(x.slice(i * o, (i + n) * o), [n, FR, DIM]), pos: pos(n, FR) })).y.data, i * o);
      tick(n / BANDS);
    } else for (let i = 0; i < FR; i += ROWS_F) {
      const n = Math.min(ROWS_F, FR - i), z = new Float32Array(n * BANDS * DIM);
      for (let b = 0; b < BANDS; b++) for (let c = 0; c < n; c++) { const p = (b * FR + i + c) * DIM; z.set(x.subarray(p, p + DIM), (c * BANDS + b) * DIM); }
      const q = (await s.run({ x: f32(z, [n, BANDS, DIM]), pos: pos(n, BANDS) })).y.data;
      for (let b = 0; b < BANDS; b++) for (let c = 0; c < n; c++) { const p = (c * BANDS + b) * DIM; y.set(q.subarray(p, p + DIM), (b * FR + i + c) * DIM); }
      tick(n / FR);
    }
    x = y;
  }
  const R = 2 * BINS, mask = new Float32Array(2 * R * FR * 2); let row = 0;       // (vocals | correction, row, frame, re-im)
  for (let i = 0; i < HEADS.length; i++) {
    const [b0, b1] = HEADS[i], feed = {}, s = await session(await bytes(FILES[13 + i]));
    for (let b = b0; b < b1; b++) feed["x" + b] = f32(x.slice(b * FR * DIM, (b + 1) * FR * DIM), [1, FR, DIM]);
    const o = await s.run(feed), n = o.yv.dims[2] / 2;
    [o.yv.data, o.yc.data].forEach((d, h) => {
      for (let k = 0; k < n; k++) for (const to of rows.to[row + k] || []) {
        const w = rows.w[to], at = (h * R + to) * FR * 2;
        for (let c = 0; c < FR; c++) { const p = (c * n + k) * 2; mask[at + 2 * c] += d[p] * w; mask[at + 2 * c + 1] += d[p + 1] * w; }
      }
    });
    row += n; await s.release(); tick(2 / HEADS.length);
  }
  return mask;
}

async function separate(mix) {                                      // mix: [L, R], 8 + 7k seconds
  const T = mix[0].length, k = 1 + (T - N) / STEP, t0 = performance.now(); let done = 0;
  const voc = [new Float32Array(T), new Float32Array(T)], beat = [new Float32Array(T), new Float32Array(T)];
  const tick = u => { done += u; const p = done / (14 * k); say("progress", { p, left: (performance.now() - t0) / 1000 * (1 - p) / p }); };
  for (let q = 0; q < k; q++) {
    const a = q * STEP, x = mix.map(c => c.subarray(a, a + N)), spec = stft(x), m = await model(spec, tick);
    const v = istft(spec, m, 0), corr = istft(spec, m, m.length / 2);
    for (let c = 0; c < 2; c++) for (let i = 0; i < N; i++) {
      let g = 1;                                                    // linear 1 s crossfade where two chunks meet
      if (q > 0 && i < FADE) g = i / (FADE - 1);
      if (q < k - 1 && i >= N - FADE) g = (N - 1 - i) / (FADE - 1);
      voc[c][a + i] += v[c][i] * g; beat[c][a + i] += (x[c][i] - v[c][i] + corr[c][i]) * g;
    }
  }
  return { voc, beat, seconds: (performance.now() - t0) / 1000 };
}

let queue = Promise.resolve();
onmessage = e => { queue = queue.then(async () => {
  try {
    if (e.data.phone) { ROWS_T = 3; ROWS_F = 40; ort.env.wasm.numThreads = Math.min(4, ort.env.wasm.numThreads); }
    await load(); say("ready", { threads: ort.env.wasm.numThreads });
    const r = await separate(e.data.mix);
    postMessage({ type: "done", ...r }, [...r.voc, ...r.beat].map(c => c.buffer));
  } catch (err) { say("error", { message: String(err?.message || err) }); }
}); };
