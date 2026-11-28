// png-squeeze-01: squeeze 1280x720 screenshots into the smallest lossless PNG.
//
// Strategy (written from scratch for this contest):
//  1. Decode the stored RGBA input PNG.
//  2. Reduce the colour form: palette (<=256 colours, two orders), grey / grey+alpha,
//     RGB / RGBA, with a tRNS transparency key when the image allows it.
//  3. Per-row PNG filter search: every row tries all five filters; the row filter is
//     picked by fixed choice, minimum-sum, fewest-distinct-pairs, or a brute-force
//     zlib weighing of the row against the 32 KiB written before it.
//  4. Candidates are screened with a fast zlib pass; the winner is compressed with
//     an optimal-parsing DEFLATE encoder (hash-chain LZ77 + shortest-path parse +
//     length-limited Huffman, iterated), falling back to zlib level 9 when that wins.
//  5. The PNG holds only IHDR / PLTE / tRNS / IDAT / IEND, bit depth 8, no interlace.
//
// Determinism: every decision is a function of the input bytes only. No wall clock,
// no randomness, no environment input. The same input always yields the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------------------
// PNG container
// ---------------------------------------------------------------------------
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let k = 0; k < 4; k++) out[at + 4 + k] = type.charCodeAt(k);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// ---------------------------------------------------------------------------
// PNG decode: any bit-depth-8, non-interlaced PNG of colour types 0/2/3/4/6.
// Returns { width, height, rgba }.
// ---------------------------------------------------------------------------
function decodePng(bytes) {
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) {
    throw new Error('not a PNG');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  if (!header) throw new Error('no IHDR');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredictor(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Image analysis and colour forms
// ---------------------------------------------------------------------------
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  const u32 = new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
      });
  return { opaque, grey, colours };
}

// The one fully transparent value the image may key by tRNS: every non-opaque
// pixel is exactly that value at alpha 0, and no opaque pixel shares the value.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// Palette entries: transparent ones first (by alpha), then by `order`.
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  const u32 = new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

const chunkBytes = (form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// ---------------------------------------------------------------------------
// PNG row filters
// ---------------------------------------------------------------------------
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredictor(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Build one filtered dataset per strategy for a form, in a single pass over the
// rows: all five trial filters are computed once per row and shared.
// Strategies: fixed filter numbers, 'minsum', 'pairs', 'brute' (zlib-weighed).
const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

function buildCandidates(form, width, height) {
  const { samples, bpp } = form;
  const stride = width * bpp;
  const rowLen = stride + 1;
  const size = height * rowLen;
  const strategies = form.colourType === 3
    ? [0, 'minsum', 'brute']
    : [0, 1, 2, 4, 'minsum', 'pairs', 'brute'];
  const raws = strategies.map(() => new Uint8Array(size));
  const trial = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(rowLen);
    row[0] = t;
    return row;
  });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * rowLen;
    for (let t = 0; t < 5; t++) filterRow(t, cur, prev, bpp, trial[t].subarray(1));
    for (let s = 0; s < strategies.length; s++) {
      const choice = strategies[s];
      let type;
      if (typeof choice === 'number') type = choice;
      else if (choice === 'minsum') {
        let best = Infinity;
        type = 0;
        for (let t = 0; t < 5; t++) {
          const c = signedSum(trial[t].subarray(1));
          if (c < best) {
            best = c;
            type = t;
          }
        }
      } else if (choice === 'pairs') {
        let best = Infinity;
        type = 0;
        for (let t = 0; t < 5; t++) {
          const c = pairsOf(trial[t].subarray(1), seen, ++stamp);
          if (c < best) {
            best = c;
            type = t;
          }
        }
      } else {
        // brute: weigh each trial by zlib level 4 against the 32 KiB before it.
        const before = raws[s].subarray(Math.max(0, at - BRUTE_CONTEXT), at);
        let best = Infinity;
        type = 0;
        for (let t = 0; t < 5; t++) {
          const c = deflateSync(trial[t], before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 9 }
            : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
          if (c < best) {
            best = c;
            type = t;
          }
        }
      }
      raws[s].set(trial[type], at);
    }
  }
  return strategies.map((choice, i) => ({ choice, data: raws[i] }));
}

// ---------------------------------------------------------------------------
// Optimal-parsing DEFLATE (zopfli-style), written from scratch.
// LZ77 with hash chains, shortest-path parse under a Huffman cost model,
// length-limited Huffman codes, iterated to refine the model.
// ---------------------------------------------------------------------------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Uint16Array(259);
const LEN_EXBITS = new Uint8Array(259);
const LEN_EXVAL = new Uint16Array(259);
for (let s = 0; s < 29; s++) {
  const base = LEN_BASE[s];
  const n = s === 28 ? 1 : LEN_BASE[s + 1] - base;
  for (let k = 0; k < n; k++) {
    LEN_SYM[base + k] = 257 + s;
    LEN_EXBITS[base + k] = LEN_EXTRA[s];
    LEN_EXVAL[base + k] = k;
  }
}
const DIST_SYM = new Uint8Array(32769);
const DIST_EXBITS = new Uint8Array(32769);
const DIST_EXVAL = new Uint16Array(32769);
for (let s = 0; s < 30; s++) {
  const base = DIST_BASE[s];
  const n = s === 29 ? 32769 - base : DIST_BASE[s + 1] - base;
  for (let k = 0; k < n; k++) {
    DIST_SYM[base + k] = s;
    DIST_EXBITS[base + k] = DIST_EXTRA[s];
    DIST_EXVAL[base + k] = k;
  }
}
const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8;
for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9;
for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7;
for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8;
const FIXED_DIST_LEN = new Uint8Array(32).fill(5);
// Lengths where a length code changes (plus 258): the candidate match lengths.
const LEN_BOUNDS = [3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 258];

// Length-limited Huffman code lengths from symbol frequencies (heap tree plus
// zlib's overflow redistribution). Symbols with no frequency get length 0,
// except that a single used symbol also lends length 1 to an unused one so the
// code is complete (deflate demands it for the code-length code).
function buildLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Uint8Array(n);
  let used = 0;
  let lastSym = -1;
  for (let i = 0; i < n; i++) if (freqs[i] > 0) { used++; lastSym = i; }
  if (used === 0) return lengths;
  if (used === 1) {
    lengths[lastSym] = 1;
    for (let i = 0; i < n; i++) if (freqs[i] === 0) { lengths[i] = 1; break; }
    return lengths;
  }
  const maxNodes = 2 * n;
  const freq = new Float64Array(maxNodes);
  const parent = new Int32Array(maxNodes).fill(-1);
  const depth = new Uint8Array(maxNodes);
  for (let i = 0; i < n; i++) freq[i] = freqs[i];
  const heap = [];
  const hLess = (a, b) => freq[a] < freq[b] || (freq[a] === freq[b] && depth[a] < depth[b]);
  const hPush = (x) => {
    heap.push(x);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!hLess(heap[i], heap[p])) break;
      const tmp = heap[i]; heap[i] = heap[p]; heap[p] = tmp;
      i = p;
    }
  };
  const hPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && hLess(heap[l], heap[m])) m = l;
        if (r < heap.length && hLess(heap[r], heap[m])) m = r;
        if (m === i) break;
        const tmp = heap[i]; heap[i] = heap[m]; heap[m] = tmp;
        i = m;
      }
    }
    return top;
  };
  for (let i = 0; i < n; i++) if (freqs[i] > 0) hPush(i);
  let next = n;
  while (heap.length > 1) {
    const a = hPop();
    const b = hPop();
    freq[next] = freq[a] + freq[b];
    depth[next] = Math.max(depth[a], depth[b]) + 1;
    parent[a] = next;
    parent[b] = next;
    hPush(next++);
  }
  for (let i = 0; i < n; i++) {
    if (freqs[i] === 0) continue;
    let d = 0;
    let x = i;
    while (parent[x] !== -1) { d++; x = parent[x]; }
    lengths[i] = d;
  }
  const blCount = new Int32Array(maxBits + 1);
  let overflow = 0;
  for (let i = 0; i < n; i++) {
    if (lengths[i] === 0) continue;
    if (lengths[i] > maxBits) { overflow++; lengths[i] = maxBits; }
    blCount[lengths[i]]++;
  }
  if (overflow > 0) {
    do {
      let bits = maxBits - 1;
      while (blCount[bits] === 0) bits--;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxBits]--;
      overflow -= 2;
    } while (overflow > 0);
    const order = [];
    for (let i = 0; i < n; i++) if (freqs[i] > 0) order.push(i);
    order.sort((a, b) => freqs[b] - freqs[a]);
    let idx = 0;
    for (let bits = 1; bits <= maxBits; bits++) {
      for (let k = 0; k < blCount[bits]; k++) lengths[order[idx++]] = bits;
    }
  }
  return lengths;
}

// Canonical Huffman codes from lengths; codes are bit-reversed so they can be
// written least-significant-bit first into the deflate bit stream.
function canonicalCodes(lengths) {
  const maxBits = Math.max(0, ...lengths);
  const blCount = new Int32Array(maxBits + 1);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Int32Array(maxBits + 2);
  let code = 0;
  for (let b = 1; b <= maxBits; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (!l) continue;
    let c = nextCode[l]++;
    let r = 0;
    for (let k = 0; k < l; k++) { r = (r << 1) | (c & 1); c >>= 1; }
    codes[i] = r;
  }
  return codes;
}

class BitWriter {
  constructor(cap) {
    this.buf = new Uint8Array(cap);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  write(val, n) {
    this.bitBuf |= (val & ((1 << n) - 1)) << this.bitCnt;
    this.bitCnt += n;
    while (this.bitCnt >= 8) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  align() {
    if (this.bitCnt > 0) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
  }
  bytes() {
    return this.buf.subarray(0, this.pos);
  }
}

// Longest LZ77 match per position, from 3-byte hash chains. The chain walk is
// capped both by candidate count and by full comparisons, so the work per
// position stays bounded and the run time depends on the input size alone.
function findMatches(data, maxChain, maxFull) {
  const n = data.length;
  const buf = new Uint8Array((n + 3) & ~3);
  buf.set(data);
  const w = new Uint32Array(buf.buffer);
  const head = new Int32Array(16384).fill(-1);
  const prev = new Int32Array(n);
  const bestLen = new Uint16Array(n);
  const bestDist = new Uint16Array(n);
  const matchLen = (i, j, maxLen) => {
    let len = 0;
    if ((i & 3) === (j & 3)) {
      while (len < maxLen && ((i + len) & 3) !== 0) {
        if (buf[i + len] !== buf[j + len]) return len;
        len++;
      }
      while (len + 4 <= maxLen) {
        if (w[(i + len) >> 2] !== w[(j + len) >> 2]) break;
        len += 4;
      }
    }
    while (len < maxLen && buf[i + len] === buf[j + len]) len++;
    return len;
  };
  for (let i = 0; i < n; i++) {
    if (i + 2 < n) {
      const h = ((buf[i] << 10) ^ (buf[i + 1] << 5) ^ buf[i + 2]) & 16383;
      prev[i] = head[h];
      head[h] = i;
    }
    if (i + 3 > n) continue;
    const maxLen = Math.min(258, n - i);
    let best = 0;
    let bestD = 0;
    let j = prev[i];
    let chain = maxChain;
    let full = 0;
    const limit = i - 32768;
    while (j >= limit && j >= 0 && chain-- > 0) {
      if (best > 0 && buf[j + best] !== buf[i + best]) { j = prev[j]; continue; }
      const len = matchLen(i, j, maxLen);
      full++;
      if (len > best || (len === best && i - j < bestD)) {
        best = len;
        bestD = i - j;
        if (len >= maxLen) break;
      }
      if (full >= maxFull && best < 64) break;
      if (best >= 64) chain = Math.min(chain, 8);
      j = prev[j];
    }
    if (best >= 3) {
      bestLen[i] = best;
      bestDist[i] = bestD;
    }
  }
  return { bestLen, bestDist };
}

// Shortest-path parse of one block under a bit-cost model. lenMode 'all' tries
// every match length (best quality); 'bounds' tries only the lengths where a
// length code changes, plus the longest (much faster, nearly as good).
function parseBlock(data, start, end, bestLen, bestDist, litCost, lenCost, distCost, lenMode) {
  const m = end - start;
  const cost = new Float64Array(m + 1).fill(Infinity);
  const prevPos = new Int32Array(m + 1);
  const tokLen = new Uint16Array(m + 1);
  const tokDist = new Uint16Array(m + 1);
  cost[0] = 0;
  for (let p = 0; p < m; p++) {
    const c = cost[p];
    if (c === Infinity) continue;
    const i = start + p;
    const nc = c + litCost[data[i]];
    if (nc < cost[p + 1]) {
      cost[p + 1] = nc;
      prevPos[p + 1] = p;
      tokLen[p + 1] = 1;
      tokDist[p + 1] = 0;
    }
    const bl = bestLen[i];
    if (bl >= 3) {
      const maxL = Math.min(bl, m - p);
      if (maxL >= 3) {
        const d = bestDist[i];
        const dc = distCost[d];
        if (lenMode === 'all') {
          for (let L = 3; L <= maxL; L++) {
            const q = p + L;
            const v = c + dc + lenCost[L];
            if (v < cost[q]) {
              cost[q] = v;
              prevPos[q] = p;
              tokLen[q] = L;
              tokDist[q] = d;
            }
          }
        } else {
          for (let k = 0; k < LEN_BOUNDS.length; k++) {
            const L = LEN_BOUNDS[k];
            if (L > maxL) break;
            const q = p + L;
            const v = c + dc + lenCost[L];
            if (v < cost[q]) {
              cost[q] = v;
              prevPos[q] = p;
              tokLen[q] = L;
              tokDist[q] = d;
            }
          }
          if (maxL !== 258 && !LEN_BOUNDS.includes(maxL)) {
            const q = p + maxL;
            const v = c + dc + lenCost[maxL];
            if (v < cost[q]) {
              cost[q] = v;
              prevPos[q] = p;
              tokLen[q] = maxL;
              tokDist[q] = d;
            }
          }
        }
      }
    }
  }
  const toks = [];
  let q = m;
  while (q > 0) {
    const p = prevPos[q];
    const L = tokLen[q];
    if (L === 1) toks.push({ lit: data[start + p] });
    else toks.push({ len: L, dist: tokDist[q] });
    q = p;
  }
  toks.reverse();
  return toks;
}

function tokenFreqs(toks) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  for (const t of toks) {
    if (t.lit !== undefined) litFreq[t.lit]++;
    else {
      litFreq[LEN_SYM[t.len]]++;
      distFreq[DIST_SYM[t.dist]]++;
    }
  }
  litFreq[256]++;
  return { litFreq, distFreq };
}

// Bit costs under a pair of code lengths. Symbols with no code get a penalty
// cost instead of zero, so the parse never emits a symbol it cannot encode.
function costModelFromLengths(litLen, distLen) {
  const litCost = new Float64Array(256);
  for (let i = 0; i < 256; i++) litCost[i] = litLen[i] === 0 ? 15 : litLen[i];
  const lenCost = new Float64Array(259);
  for (let L = 3; L <= 258; L++) {
    const l = litLen[LEN_SYM[L]];
    lenCost[L] = (l === 0 ? 15 : l) + LEN_EXBITS[L];
  }
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const l = distLen[DIST_SYM[d]];
    distCost[d] = (l === 0 ? 15 : l) + DIST_EXBITS[d];
  }
  return { litCost, lenCost, distCost };
}

const CLEN_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Run-length encode the literal/length and distance code lengths (16/17/18).
function rleLengths(litLen, distLen) {
  let hlit = 29;
  while (hlit > 0 && litLen[256 + hlit] === 0) hlit--;
  let hdist = 29;
  while (hdist > 0 && distLen[hdist] === 0) hdist--;
  const nLit = 257 + hlit;
  const nDist = 1 + hdist;
  const all = new Uint8Array(nLit + nDist);
  all.set(litLen.subarray(0, nLit), 0);
  all.set(distLen.subarray(0, nDist), nLit);
  const seq = [];
  const clFreq = new Float64Array(19);
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        seq.push([18, take]);
        clFreq[18]++;
        r -= take;
      }
      if (r >= 3) {
        seq.push([17, r]);
        clFreq[17]++;
        r = 0;
      }
      while (r > 0) {
        seq.push([0, 0]);
        clFreq[0]++;
        r--;
      }
    } else {
      seq.push([v, 0]);
      clFreq[v]++;
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        seq.push([16, take]);
        clFreq[16]++;
        r -= take;
      }
      while (r > 0) {
        seq.push([v, 0]);
        clFreq[v]++;
        r--;
      }
    }
    i += run;
  }
  return { hlit, hdist, seq, clFreq };
}

function emitDynamicBlock(bw, toks, litLen, distLen, isLast) {
  bw.write(isLast ? 1 : 0, 1);
  bw.write(2, 2);
  const { hlit, hdist, seq, clFreq } = rleLengths(litLen, distLen);
  const clLen = buildLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CLEN_ORDER[hclen - 1]] === 0) hclen--;
  bw.write(hlit, 5);
  bw.write(hdist, 5);
  bw.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.write(clLen[CLEN_ORDER[k]], 3);
  for (const [sym, extra] of seq) {
    bw.write(clCodes[sym], clLen[sym]);
    if (sym === 16) bw.write(extra - 3, 2);
    else if (sym === 17) bw.write(extra - 3, 3);
    else if (sym === 18) bw.write(extra - 11, 7);
  }
  const litCodes = canonicalCodes(litLen);
  const distCodes = canonicalCodes(distLen);
  for (const t of toks) {
    if (t.lit !== undefined) bw.write(litCodes[t.lit], litLen[t.lit]);
    else {
      const ls = LEN_SYM[t.len];
      bw.write(litCodes[ls], litLen[ls]);
      if (LEN_EXBITS[t.len]) bw.write(LEN_EXVAL[t.len], LEN_EXBITS[t.len]);
      const ds = DIST_SYM[t.dist];
      bw.write(distCodes[ds], distLen[ds]);
      if (DIST_EXBITS[t.dist]) bw.write(DIST_EXVAL[t.dist], DIST_EXBITS[t.dist]);
    }
  }
  bw.write(litCodes[256], litLen[256]);
}

function emitFixedBlock(bw, toks, isLast) {
  bw.write(isLast ? 1 : 0, 1);
  bw.write(1, 2);
  const litCodes = canonicalCodes(FIXED_LIT_LEN);
  const distCodes = canonicalCodes(FIXED_DIST_LEN);
  for (const t of toks) {
    if (t.lit !== undefined) bw.write(litCodes[t.lit], FIXED_LIT_LEN[t.lit]);
    else {
      const ls = LEN_SYM[t.len];
      bw.write(litCodes[ls], FIXED_LIT_LEN[ls]);
      if (LEN_EXBITS[t.len]) bw.write(LEN_EXVAL[t.len], LEN_EXBITS[t.len]);
      const ds = DIST_SYM[t.dist];
      bw.write(distCodes[ds], 5);
      if (DIST_EXBITS[t.dist]) bw.write(DIST_EXVAL[t.dist], DIST_EXBITS[t.dist]);
    }
  }
  bw.write(litCodes[256], 7);
}

// Estimated bit cost of a dynamic block, to choose between dynamic and fixed.
function estimateDynamicBits(toks, litLen, distLen) {
  let bits = 3 + 5 + 5 + 4;
  const { seq, clFreq } = rleLengths(litLen, distLen);
  const clLen = buildLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CLEN_ORDER[hclen - 1]] === 0) hclen--;
  bits += hclen * 3;
  for (const [sym, extra] of seq) {
    bits += clLen[sym];
    if (sym === 16) bits += 2;
    else if (sym === 17) bits += 3;
    else if (sym === 18) bits += 7;
  }
  for (const t of toks) {
    if (t.lit !== undefined) bits += litLen[t.lit];
    else bits += litLen[LEN_SYM[t.len]] + LEN_EXBITS[t.len] + distLen[DIST_SYM[t.dist]] + DIST_EXBITS[t.dist];
  }
  bits += litLen[256];
  return bits;
}

// Optimal-parsing deflate of `data`. Work is bounded by the input size alone:
// fixed block size, fixed chain caps, fixed parse iterations.
function deflateOptimal(data, opts) {
  const { blockSize, maxChain, maxFull, dynPasses, lenMode } = opts;
  const { bestLen, bestDist } = findMatches(data, maxChain, maxFull);
  const bw = new BitWriter(data.length + 1024);
  for (let start = 0; start < data.length; start += blockSize) {
    const end = Math.min(data.length, start + blockSize);
    const isLast = end === data.length;
    let cm = costModelFromLengths(FIXED_LIT_LEN, FIXED_DIST_LEN);
    let toks = parseBlock(data, start, end, bestLen, bestDist, cm.litCost, cm.lenCost, cm.distCost, lenMode);
    let litLen;
    let distLen;
    for (let p = 0; p < dynPasses; p++) {
      const { litFreq, distFreq } = tokenFreqs(toks);
      litLen = buildLengths(litFreq, 15);
      distLen = buildLengths(distFreq, 15);
      cm = costModelFromLengths(litLen, distLen);
      toks = parseBlock(data, start, end, bestLen, bestDist, cm.litCost, cm.lenCost, cm.distCost, lenMode);
    }
    const { litFreq, distFreq } = tokenFreqs(toks);
    litLen = buildLengths(litFreq, 15);
    distLen = buildLengths(distFreq, 15);
    if (distFreq.filter((x) => x > 0).length === 0) distLen[0] = 1;
    let fixedBits = 3;
    for (const t of toks) {
      if (t.lit !== undefined) fixedBits += FIXED_LIT_LEN[t.lit];
      else fixedBits += FIXED_LIT_LEN[LEN_SYM[t.len]] + LEN_EXBITS[t.len] + 5 + DIST_EXBITS[t.dist];
    }
    fixedBits += 7;
    if (estimateDynamicBits(toks, litLen, distLen) <= fixedBits) {
      emitDynamicBlock(bw, toks, litLen, distLen, isLast);
    } else {
      emitFixedBlock(bw, toks, isLast);
    }
  }
  bw.align();
  return bw.bytes();
}

function zlibWrap(raw, deflated) {
  const out = new Uint8Array(2 + deflated.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflated, 2);
  const ad = adler32(raw);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

// ---------------------------------------------------------------------------
// One image: pick the best form + filter + compressor.
// ---------------------------------------------------------------------------
const OPT_SMALL = { blockSize: 262144, maxChain: 2048, maxFull: 64, dynPasses: 2, lenMode: 'all' };
const OPT_LARGE = { blockSize: 262144, maxChain: 2048, maxFull: 64, dynPasses: 2, lenMode: 'bounds' };

function compressImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Screen every form x strategy with a fast zlib pass; keep the best two.
  const screened = [];
  for (const form of forms) {
    const extra = chunkBytes(form);
    for (const cand of buildCandidates(form, width, height)) {
      const z = deflateSync(cand.data, { level: 1, memLevel: 8 });
      screened.push({ form, choice: cand.choice, data: cand.data, bytes: z.length + extra });
    }
  }
  screened.sort((a, b) => a.bytes - b.bytes);
  // Finalists: the two best by the fast screen, plus every unfiltered
  // candidate. The unfiltered form is systematically underrated by fast
  // compressors: its redundancy lives in long-range matches that only a deep
  // search finds, so a fast screen ranks it near last even when it wins under
  // the optimal-parsing compressor. Let it compete anyway.
  const finalists = screened.slice(0, 2);
  for (const c of screened) {
    if (c.choice === 0 && !finalists.includes(c)) finalists.push(c);
  }
  // Re-rank the survivors with zlib level 9, which tracks the optimal-parsing
  // compressor's ranking far better than level 1 does; the optimal compressor
  // then runs only on the level-9 winner, and the level-9 streams stay as
  // fallbacks.
  const ranked = finalists.map(({ form, choice, data }) => ({
    form,
    choice,
    data,
    z9: deflateSync(data, { level: 9, memLevel: 8 }),
  }));
  ranked.sort((a, b) => a.z9.length - b.z9.length);
  let best = null;
  const consider = (form, stream) => {
    const total = stream.length + chunkBytes(form);
    if (best === null || total < best.total) best = { form, stream, total };
  };
  for (const { form, z9 } of ranked) consider(form, z9);
  // The optimal compressor runs on the level-9 winner only: a second full
  // optimal run on a runner-up form costs seconds per image, and the 60 s wall
  // leaves no room for it. (A runner-up form can beat the winner under the
  // optimal compressor, but the level-9 fallback still answers the instance.)
  const winner = ranked[0];
  const opts = winner.data.length <= 1048576 ? OPT_SMALL : OPT_LARGE;
  consider(winner.form, zlibWrap(winner.data, deflateOptimal(winner.data, opts)));
  const { form, stream } = best;
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', stream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------------------
// Main: /input/<id>/image.png -> /output/<id>/image.png for every id.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const inPath = join(I, id, 'image.png');
  const outDir = join(O, id);
  mkdirSync(outDir, { recursive: true });
  try {
    const image = decodePng(new Uint8Array(readFileSync(inPath)));
    writeFileSync(join(outDir, 'image.png'), compressImage(image.rgba, image.width, image.height));
  } catch {
    // Never let one image fail the whole set: fall back to an exact copy.
    writeFileSync(join(outDir, 'image.png'), readFileSync(inPath));
  }
}
