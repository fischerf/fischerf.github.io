/* engine.js: the looped-transformer forward pass, a reference SHA-256 with every intermediate value, and a decoder
 * that reads the SHA-256 state back out of the residual stream.
 *
 * The forward pass follows the generic runner (external/LoopedWSP/weights/more_networks/runner/looped.py) step by step:
 *   h = sum_f E_f[T[:, f]]
 *   repeat R times, for each layer:  h += concat_heads(softmax(q k^T / sqrt(dk) + mask) v) Wo
 *                                    h += relu(h W1 + b1) W2 + b2
 *   logits = h W_out + b_out, response = alphabet[argmax] at every position
 * Weights are stored sparse; the order of summation therefore differs from numpy's BLAS. The limb networks with
 * K <= 8 do not depend on that order (paper, experiment B2/B); the result is checked against a reference anyway.
 *
 * precision "f64": every value a float64 (JavaScript numbers), like the runner's numpy backend.
 * precision "f32": every weight, product, sum, score and exp rounded to float32 with Math.fround, following the
 *                  runner's numpy32 backend (scores scaled after the product). An emulation: real float32 hardware may
 *                  sum in another order or fuse multiply-adds.
 *
 * Works in the browser (window.ShaViz) and in Node (module.exports).
 *
 * Speed: the hot loops have one branch per precision. The float32 branch calls Math.fround (as fr) directly, the
 * float64 branch calls nothing. Calling one shared function F (Math.fround or the identity) from the same call sites
 * made them polymorphic once both precisions had run, and the JIT then stopped inlining them: float64 became about
 * three times slower for the rest of the session (measured 2026-12-01). The results are the same either way.
 */
(function (root) {
  'use strict';
  const fr = Math.fround;

  // ------------------------------------------------------------------ compiling a network
  function sparse2D(a, f) {           // {shape:[r,c], idx, val} -> list of [row, col, value]
    const c = a.shape[1], out = [];
    for (let i = 0; i < a.idx.length; i++) out.push([Math.floor(a.idx[i] / c), a.idx[i] % c, f(a.val[i])]);
    return out;
  }
  function dense1D(a, n, f) {
    const v = new Float64Array(n);
    if (a) for (let i = 0; i < a.idx.length; i++) v[a.idx[i]] = f(a.val[i]);
    return v;
  }
  // x @ W with W (rows x cols): per column, the rows and values to gather
  function gatherCols(entries, cols) {
    const lists = Array.from({ length: cols }, () => [[], []]);
    for (const [r, c, v] of entries) { lists[c][0].push(r); lists[c][1].push(v); }
    return lists.map(([r, v]) => ({ rows: Int32Array.from(r), vals: Float64Array.from(v) }));
  }
  // x @ W with W (rows x cols): per row, the columns and values to scatter into
  function scatterRows(entries, rows) {
    const lists = Array.from({ length: rows }, () => [[], []]);
    for (const [r, c, v] of entries) { lists[r][0].push(c); lists[r][1].push(v); }
    return lists.map(([c, v]) => ({ cols: Int32Array.from(c), vals: Float64Array.from(v) }));
  }

  class Model {
    constructor(raw, precision) {
      this.raw = raw;
      this.precision = precision || 'f64';
      const F = this.precision === 'f32' ? Math.fround : (x) => x;
      this.F = F;
      const cfg = raw.cfg, A = raw.arrays;
      this.cfg = cfg; this.meta = raw.meta; this.d = cfg.d_model; this.npos = raw.npos; this.ws = raw.ws;
      this.alphabet = cfg.alphabet;
      this.dims = raw.meta.dims;
      this.dimNames = []; for (const [k, v] of Object.entries(this.dims)) this.dimNames[v] = k;
      const d = this.d;
      this.emb = cfg.fields.map((_, f) => {
        const a = A['emb.' + f], E = new Float64Array(a.shape[0] * d);
        for (let i = 0; i < a.idx.length; i++) E[a.idx[i]] = F(a.val[i]);
        return { rows: a.shape[0], E };
      });
      this.layers = cfg.layers.map((Lc, l) => {
        const L = { index: l, heads: [], dff: Lc.d_ff, sk: 0, sv: 0 };
        let q0 = 0, v0 = 0;
        for (const h of Lc.heads) {
          L.heads.push({ dk: h.dk, dv: h.dv, causal: h.mask === 'causal', q0, v0 });
          q0 += h.dk; v0 += h.dv;
        }
        L.sk = q0; L.sv = v0;
        if (Lc.heads.length) {
          L.Wq = gatherCols(sparse2D(A[`L${l}.Wq`], F), q0);
          L.Wk = gatherCols(sparse2D(A[`L${l}.Wk`], F), q0);
          L.Wv = gatherCols(sparse2D(A[`L${l}.Wv`], F), v0);
          L.Wo = scatterRows(sparse2D(A[`L${l}.Wo`], F), v0);
        }
        L.W1 = gatherCols(sparse2D(A[`L${l}.W1`], F), Lc.d_ff);
        L.b1 = dense1D(A[`L${l}.b1`], Lc.d_ff, F);
        L.W2 = scatterRows(sparse2D(A[`L${l}.W2`], F), Lc.d_ff);
        L.b2 = dense1D(A[`L${l}.b2`], d, F);
        return L;
      });
      const nOut = cfg.alphabet.length;
      this.Wout = gatherCols(sparse2D(A['out.W'], F), nOut);
      this.bout = dense1D(A['out.b'], nOut, F);
      this.nonzero = Object.values(A).reduce((s, a) => s + a.val.length, 0);
    }

    tokenize(text) {                    // a string (hashed as UTF-8) or the message bytes (Uint8Array, test vectors)
      const bytes = typeof text === 'string' ? new TextEncoder().encode(text) : Uint8Array.from(text);
      const L = bytes.length, ws = this.ws, n = L + ws;
      if (n > this.npos) throw new Error(`at most ${this.npos - ws} bytes (this text has ${L})`);
      const T = new Int32Array(n * 3);
      for (let i = 0; i < L; i++) { T[3 * i] = bytes[i]; T[3 * i + 1] = i; T[3 * i + 2] = 0; }
      for (let j = 0; j < ws; j++) { const r = L + j; T[3 * r] = 256; T[3 * r + 1] = r; T[3 * r + 2] = 1 + j; }
      return { bytes, L, n, T };
    }

    loops(n) {
      const r = this.cfg.loops;
      return r.const + r.lin * Math.ceil(n / r.div) + r.log2 * Math.ceil(Math.log2(Math.max(n, 2)));
    }

    embed(tok) {
      const d = this.d, n = tok.n, h = new Float64Array(n * d), f32 = this.precision === 'f32';
      for (let i = 0; i < n; i++) {
        for (let f = 0; f < this.emb.length; f++) {
          const { E } = this.emb[f], row = tok.T[3 * i + f] * d;
          if (f32) for (let k = 0; k < d; k++) h[i * d + k] = fr(h[i * d + k] + E[row + k]);
          else for (let k = 0; k < d; k++) h[i * d + k] += E[row + k];
        }
      }
      return h;
    }

    // x (n x d) @ cols -> out (n x cols.length)
    project(h, n, cols, out) {
      const d = this.d, m = cols.length, f32 = this.precision === 'f32';
      for (let i = 0; i < n; i++) {
        const base = i * d;
        for (let c = 0; c < m; c++) {
          const { rows, vals } = cols[c];
          let s = 0;
          if (f32) for (let k = 0; k < rows.length; k++) s = fr(s + fr(h[base + rows[k]] * vals[k]));
          else for (let k = 0; k < rows.length; k++) s += h[base + rows[k]] * vals[k];
          out[i * m + c] = s;
        }
      }
      return out;
    }

    /* One layer, in place on h. If cap is an object, it receives every intermediate value:
     * Q, K, V (n x sk / sv), P per head (n x n attention weights), attnOut (n x sv), attnDelta, pre, act (n x dff),
     * mlpDelta (n x d), hIn, hMid, hOut. */
    layer(h, n, l, cap) {
      const L = this.layers[l], d = this.d, f32 = this.precision === 'f32';
      if (cap) cap.hIn = h.slice();
      if (L.heads.length) {
        const sk = L.sk, sv = L.sv;
        const Q = this.project(h, n, L.Wq, new Float64Array(n * sk));
        const K = this.project(h, n, L.Wk, new Float64Array(n * sk));
        const V = this.project(h, n, L.Wv, new Float64Array(n * sv));
        const O = new Float64Array(n * sv), s = new Float64Array(n);
        if (cap) { cap.Q = Q; cap.K = K; cap.V = V; cap.P = []; }
        for (const hd of L.heads) {
          const { dk, dv, causal, q0, v0 } = hd;
          const P = cap && !cap.skipP ? new Float64Array(n * n) : null;
          const sq = Math.sqrt(dk), invF = fr(1 / Math.sqrt(dk));
          for (let i = 0; i < n; i++) {
            const nk = causal ? i + 1 : n;
            let mx = -Infinity;
            for (let j = 0; j < nk; j++) {
              let x = 0;
              if (f32) {
                for (let c = 0; c < dk; c++) x = fr(x + fr(Q[i * sk + q0 + c] * K[j * sk + q0 + c]));
                x = fr(x * invF);
              } else {
                for (let c = 0; c < dk; c++) x += (Q[i * sk + q0 + c] / sq) * K[j * sk + q0 + c];
              }
              s[j] = x; if (x > mx) mx = x;
            }
            let sum = 0;
            if (f32) {
              for (let j = 0; j < nk; j++) { const e = fr(Math.exp(fr(s[j] - mx))); s[j] = e; sum = fr(sum + e); }
              for (let j = 0; j < nk; j++) s[j] = fr(s[j] / sum);
            } else {
              for (let j = 0; j < nk; j++) { const e = Math.exp(s[j] - mx); s[j] = e; sum += e; }
              for (let j = 0; j < nk; j++) s[j] /= sum;
            }
            if (P) for (let j = 0; j < nk; j++) P[i * n + j] = s[j];
            for (let c = 0; c < dv; c++) {
              let acc = 0;
              if (f32) for (let j = 0; j < nk; j++) acc = fr(acc + fr(s[j] * V[j * sv + v0 + c]));
              else for (let j = 0; j < nk; j++) acc += s[j] * V[j * sv + v0 + c];
              O[i * sv + v0 + c] = acc;
            }
          }
          if (cap) cap.P.push(P);
        }
        const delta = new Float64Array(n * d);
        for (let i = 0; i < n; i++) {
          for (let c = 0; c < sv; c++) {
            const x = O[i * sv + c]; if (x === 0) continue;
            const { cols, vals } = L.Wo[c];
            if (f32) for (let k = 0; k < cols.length; k++) delta[i * d + cols[k]] = fr(delta[i * d + cols[k]] + fr(x * vals[k]));
            else for (let k = 0; k < cols.length; k++) delta[i * d + cols[k]] += x * vals[k];
          }
        }
        if (f32) for (let k = 0; k < n * d; k++) h[k] = fr(h[k] + delta[k]);
        else for (let k = 0; k < n * d; k++) h[k] += delta[k];
        if (cap) { cap.attnOut = O; cap.attnDelta = delta; }
      }
      if (cap) cap.hMid = h.slice();
      const dff = L.dff;
      const pre = this.project(h, n, L.W1, new Float64Array(n * dff));
      const delta = new Float64Array(n * d);
      for (let i = 0; i < n; i++) {
        for (let u = 0; u < dff; u++) {
          const p = f32 ? fr(pre[i * dff + u] + L.b1[u]) : pre[i * dff + u] + L.b1[u];
          pre[i * dff + u] = p;
          if (p <= 0) continue;
          const { cols, vals } = L.W2[u];
          if (f32) for (let k = 0; k < cols.length; k++) delta[i * d + cols[k]] = fr(delta[i * d + cols[k]] + fr(p * vals[k]));
          else for (let k = 0; k < cols.length; k++) delta[i * d + cols[k]] += p * vals[k];
        }
        if (f32) for (let k = 0; k < d; k++) delta[i * d + k] = fr(delta[i * d + k] + L.b2[k]);
        else for (let k = 0; k < d; k++) delta[i * d + k] += L.b2[k];
      }
      if (f32) for (let k = 0; k < n * d; k++) h[k] = fr(h[k] + delta[k]);
      else for (let k = 0; k < n * d; k++) h[k] += delta[k];
      if (cap) {
        cap.pre = pre;
        cap.act = pre.map((x) => (x > 0 ? x : 0));
        cap.mlpDelta = delta; cap.hOut = h.slice();
      }
      return h;
    }

    loop(h, n) {
      for (let l = 0; l < this.layers.length; l++) this.layer(h, n, l, null);
      return h;
    }

    readout(h, n) {
      const m = this.alphabet.length, f32 = this.precision === 'f32';
      const logits = this.project(h, n, this.Wout, new Float64Array(n * m));
      let text = '';
      const best = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        let bi = 0, bv = -Infinity;
        for (let c = 0; c < m; c++) {
          const v = f32 ? fr(logits[i * m + c] + this.bout[c]) : logits[i * m + c] + this.bout[c];
          logits[i * m + c] = v;
          if (v > bv) { bv = v; bi = c; }               // ties: the lowest index, as numpy's argmax
        }
        best[i] = bi; text += this.alphabet[bi];
      }
      return { logits, best, text };
    }

    /* Layout of the workspace: which token holds which role (see sha256/README.md, "Tokens"). */
    layout(L) {
      const lanes = [], carries = [];
      for (const [i, j] of Object.entries(this.meta.lanes)) lanes[+i] = L + j;
      for (const [m, j] of Object.entries(this.meta.carry_tokens)) carries[+m] = L + j;
      return { L, lanes, carries, outStart: L + 9, ws: this.ws };
    }

    tokenInfo(L, row) {
      if (row < L) return { kind: 'text', label: `byte ${row}` };
      const j = row - L, roles = [];
      if (j === 0) roles.push('pad byte 0x80');
      if (j >= 1 && j <= 8) roles.push('zero pad / length byte');
      if (j >= 9) {
        const o = j - 9, k = Math.floor(o / 8), nib = o % 8;
        roles.push(`output: H${k} hex digit ${nib}`);
      }
      for (const [i, jj] of Object.entries(this.meta.lanes)) if (jj === j) roles.unshift(`bit lane ${i}`);
      for (const [m, jj] of Object.entries(this.meta.carry_tokens)) if (jj === j) roles.unshift(`carry token of limb ${m}`);
      const kind = roles[0].startsWith('bit lane') ? 'lane' : roles[0].startsWith('carry') ? 'carry'
        : j === 0 ? 'pad' : j <= 8 ? 'len' : 'out';
      return { kind, label: `workspace ${j}`, j, roles };
    }
  }

  // ------------------------------------------------------------------ decoding the SHA-256 state from h
  const REG = 'abcdefgh';
  function decode(model, h, L) {
    const d = model.d, D = model.dims, lay = model.layout(L);
    let maxDev = 0;
    const word = (name) => {
      const k = D[name]; let w = 0;
      for (let i = 0; i < 32; i++) {
        const v = h[lay.lanes[i] * d + k], b = Math.round(v);
        maxDev = Math.max(maxDev, Math.abs(v - b));
        if (b & 1) w = (w | (1 << i)) >>> 0;
      }
      return w >>> 0;
    };
    const at = lay.lanes[0] * d;
    let ph = -1, phv = -Infinity;
    for (let t = 0; t < 64; t++) { const v = h[at + D['ph' + t]]; if (v > phv) { phv = v; ph = t; } }
    return {
      regs: Array.from(REG, (x) => word('r' + x)),
      H: Array.from({ length: 8 }, (_, k) => word('H' + k)),
      w: Array.from({ length: 15 }, (_, k) => word('w' + (k + 1))),
      pre: word('pre'),
      ph, ptr: h[at + D.ptr], done: h[at + D.done], maxDev,
    };
  }

  // ------------------------------------------------------------------ reference SHA-256 with every intermediate
  const K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
  const IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  const rotr = (x, r) => ((x >>> r) | (x << (32 - r))) >>> 0;
  const add = (...xs) => xs.reduce((s, x) => (s + x) >>> 0, 0);

  function shaTrace(bytes) {
    const L = bytes.length;
    const padLen = L + 1 + ((55 - L) % 64 + 64) % 64 + 8;
    const m = new Uint8Array(padLen);
    m.set(bytes); m[L] = 0x80;
    const bits = BigInt(L) * 8n;
    for (let i = 0; i < 8; i++) m[padLen - 1 - i] = Number((bits >> BigInt(8 * i)) & 0xffn);
    const blocks = [];
    let H = IV.slice();
    for (let b = 0; b < padLen / 64; b++) {
      const W = [], sched = [];
      for (let t = 0; t < 16; t++) {
        const o = 64 * b + 4 * t;
        W.push(((m[o] << 24) | (m[o + 1] << 16) | (m[o + 2] << 8) | m[o + 3]) >>> 0);
        sched.push(null);
      }
      for (let t = 16; t < 64; t++) {
        const s0 = (rotr(W[t - 15], 7) ^ rotr(W[t - 15], 18) ^ (W[t - 15] >>> 3)) >>> 0;
        const s1 = (rotr(W[t - 2], 17) ^ rotr(W[t - 2], 19) ^ (W[t - 2] >>> 10)) >>> 0;
        W.push(add(W[t - 16], s0, W[t - 7], s1));
        sched.push({ s0, s1 });
      }
      const Hin = H.slice(), rounds = [];
      let [a, bb, c, dd, e, f, g, hh] = H;
      for (let t = 0; t < 64; t++) {
        const before = [a, bb, c, dd, e, f, g, hh];
        const S1 = (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) >>> 0;
        const ch = ((e & f) ^ (~e & g)) >>> 0;
        const T1 = add(hh, S1, ch, K[t], W[t]);
        const S0 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) >>> 0;
        const maj = ((a & bb) ^ (a & c) ^ (bb & c)) >>> 0;
        const T2 = add(S0, maj);
        [a, bb, c, dd, e, f, g, hh] = [add(T1, T2), a, bb, c, add(dd, T1), e, f, g];
        const r = { t, before, S1, ch, T1, S0, maj, T2, K: K[t], W: W[t], after: [a, bb, c, dd, e, f, g, hh] };
        if (t === 63) {
          H = H.map((x, k) => add(x, r.after[k]));
          r.afterRaw = r.after; r.after = H.slice();         // the network adds H inside round 63 (see README)
          [a, bb, c, dd, e, f, g, hh] = H;
        }
        rounds.push(r);
      }
      blocks.push({ W, sched, Hin, Hout: H.slice(), rounds });
    }
    const hex = H.map((x) => x.toString(16).padStart(8, '0')).join('');
    return { L, padded: m, blocks, digest: hex };
  }

  // ------------------------------------------------------------------ a whole run, with snapshots
  /* Runs the network on text. Keeps h after every loop if that fits into budgetBytes, otherwise every stride-th loop
   * (the views recompute the loops in between). Calls onProgress(loop, R) and yields to the event loop now and then. */
  async function run(model, text, opts) {
    opts = opts || {};
    const tok = model.tokenize(text);
    const n = tok.n, R = model.loops(n), d = model.d;
    const budget = opts.budgetBytes || 256e6;
    const stride = Math.max(1, Math.ceil((n * d * 8 * R) / budget));
    const h = model.embed(tok);
    const h0 = h.slice();
    const snaps = new Map(), decoded = [];
    const t0 = now();
    let lastYield = t0;
    for (let r = 0; r < R; r++) {
      model.loop(h, n);
      if ((r + 1) % stride === 0 || r === R - 1) snaps.set(r, h.slice());
      decoded.push(decode(model, h, tok.L));
      if (opts.signal && opts.signal.aborted) throw new Error('stopped');
      if (now() - lastYield > 40) {
        if (opts.onProgress) opts.onProgress(r + 1, R);
        await new Promise((res) => setTimeout(res, 0));
        lastYield = now();
      }
    }
    const ms = now() - t0;
    const out = model.readout(h, n);
    return { text, tok, n, R, stride, h0, snaps, decoded, readout: out, digest: out.text, ms, precision: model.precision };
  }

  /* h before loop r (r = 0: the embedding), recomputing from the nearest snapshot. */
  function stateBefore(model, res, r) {
    if (r === 0) return res.h0.slice();
    let k = r - 1;
    while (k >= 0 && !res.snaps.has(k)) k--;
    const h = k < 0 ? res.h0.slice() : res.snaps.get(k).slice();
    for (let x = k + 1; x < r; x++) model.loop(h, res.n);
    return h;
  }

  /* Every intermediate of layer l in loop r (with the attention weights P of every head). */
  function traceLayer(model, res, r, l) {
    const h = stateBefore(model, res, r);
    for (let x = 0; x < l; x++) model.layer(h, res.n, x, null);
    const cap = {};
    model.layer(h, res.n, l, cap);
    return cap;
  }

  /* Every layer of loop r, without the attention weights (those can be large: n x n per head). */
  function traceLoop(model, res, r) {
    const h = stateBefore(model, res, r), caps = [];
    for (let l = 0; l < model.layers.length; l++) {
      const cap = { skipP: true };
      model.layer(h, res.n, l, cap);
      caps.push(cap);
    }
    return caps;
  }

  function now() { return (typeof performance !== 'undefined' ? performance : Date).now(); }
  const hex32 = (x) => (x >>> 0).toString(16).padStart(8, '0');

  const api = { Model, decode, shaTrace, run, stateBefore, traceLayer, traceLoop, K, IV, REG, hex32 };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ShaViz = api;
})(typeof window !== 'undefined' ? window : globalThis);
