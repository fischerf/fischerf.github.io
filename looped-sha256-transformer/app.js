/* app.js: the user interface. The page always fills exactly one browser window; panels scroll inside. Levels of zoom:
 *   1 Overview        the digest, the checks, the pipeline, and the bits of a..h over all loops
 *   2 Network state   the residual stream after the selected loop, and the SHA-256 state read back from it
 *   3 Inside a loop   every layer of the selected loop: attention heads, MLP units, what each changed
 *   4 Weights         every weight matrix, with named rows and columns
 */
(function () {
  'use strict';
  const V = window.ShaViz;
  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const hex = V.hex32;
  const fmt = (x) => (x === 0 ? '0' : Number.isInteger(x) ? String(x)
    : Math.abs(x) >= 1e5 || Math.abs(x) < 1e-3 ? x.toExponential(3) : String(+x.toPrecision(6)));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const REG = 'abcdefgh';

  const S = {
    nets: window.SHA_NETS || {}, models: {}, model: null, res: null, ref: null,
    view: 'overview', loop: 0, layer: 0, head: 0, role: null, unit: null, token: null, section: null,
    loopStatus: [], firstBad: -1, cache: { loop: null, caps: null, P: new Map() },
    heat: { text: false, diff: false }, weights: { key: null, zoom: 0 }, abort: null, webcrypto: null,
  };

  // ------------------------------------------------------------------ small helpers
  const tip = $('#tip');
  function showTip(e, text) {
    tip.textContent = text; tip.classList.remove('hidden');
    const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = e.clientY + 16 + tip.offsetHeight > window.innerHeight ? e.clientY - tip.offsetHeight - 10 : e.clientY + 16;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  const hideTip = () => tip.classList.add('hidden');
  const info = (html, right) => `<details class="info${right ? ' right' : ''}"><summary>ⓘ what is this?</summary><div class="pop">${html}</div></details>`;

  function colorFor(v) {                      // white at 0, blue for positive, red for negative; log beyond 1
    if (v === 0) return [255, 255, 255];
    const a = Math.abs(v);
    const t = a <= 1 ? 0.18 + 0.57 * a : Math.min(1, 0.75 + 0.25 * Math.log10(a) / 6);
    const c = v > 0 ? [47, 95, 208] : [196, 48, 43];
    return c.map((x) => Math.round(255 + (x - 255) * t));
  }
  /* A heatmap of rows x cols cells of cw x ch pixels; value(r, c), hover(r, c) -> text, click(r, c), marks(ctx). */
  function heatmap(canvas, rows, cols, cw, ch, value, hover, click, marks) {
    canvas.width = Math.max(1, cols * cw); canvas.height = Math.max(1, rows * ch);
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(canvas.width, canvas.height), D = img.data;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const col = colorFor(value(r, c));
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
        const p = ((r * ch + y) * canvas.width + c * cw + x) * 4;
        D[p] = col[0]; D[p + 1] = col[1]; D[p + 2] = col[2]; D[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    if (marks) marks(ctx);
    const pos = (e) => {
      const b = canvas.getBoundingClientRect();
      let sx = b.width / canvas.width, sy = b.height / canvas.height;
      if (canvas.style.objectFit === 'contain') sx = sy = Math.min(sx, sy);      // drawn at the top left, aspect kept
      const c = Math.floor((e.clientX - b.left) / sx / cw);
      const r = Math.floor((e.clientY - b.top) / sy / ch);
      return r >= 0 && r < rows && c >= 0 && c < cols ? [r, c] : null;
    };
    canvas.onmousemove = (e) => { const p = pos(e); if (p && hover) showTip(e, hover(p[0], p[1])); else hideTip(); };
    canvas.onmouseleave = hideTip;
    canvas.onclick = (e) => { const p = pos(e); if (p && click) click(p[0], p[1]); };
    canvas.style.cursor = click ? 'pointer' : 'crosshair';
    return canvas;
  }
  const room = (el) => ({ w: Math.max(40, el.clientWidth - 2), h: Math.max(40, el.clientHeight - 2) });
  /* Let the browser stretch a drawn heatmap to fill its box (cells stay sharp: image-rendering is pixelated). A
   * dimension that is already larger than the box keeps its size and scrolls. keepAspect: scale evenly (square cells). */
  function stretch(canvas, w, h, keepAspect) {
    const fitsW = canvas.width <= w, fitsH = canvas.height <= h;
    if (keepAspect && fitsW && fitsH) {
      Object.assign(canvas.style, { width: '100%', height: '100%', objectFit: 'contain', objectPosition: 'left top' });
      return;
    }
    canvas.style.objectFit = '';
    canvas.style.width = fitsW ? '100%' : canvas.width + 'px';
    canvas.style.height = fitsH ? '100%' : canvas.height + 'px';
  }

  // dimension groups, for the heatmaps and lists
  const GROUPS = [
    ['registers a–h', /^r[a-h]$/], ['hash H0–H7', /^H\d$/], ['schedule window W', /^(w\d+|m14|m1|pre)$/],
    ['round counter', /^ph\d+$/], ['pointer, done', /^(ptr|done|ctr\d+)$/],
    ['rotated operands', /^x[ewam]\d+$/], ['round functions', /^(S1|S0|s0|s1|ch|mj|wt|kt|gl|gh\d)$/],
    ['adder: sums, carries', /^(av|co|cin)[A-HW]$/], ['message bytes, length', /^(vb\d|fb\d|lenb\d|Lb\d+|efs)$/],
    ['round constants K', /^kc\d+$/], ['output', /^(gth\d+|nib\d|osel\d|g\d[cs])$/],
    ['position', /^(pos|pos2|pb\d+|pf\d|off\d?)$/],
    ['token type, constants', /.*/],
  ];
  function groupOf(name) { for (let g = 0; g < GROUPS.length; g++) if (GROUPS[g][1].test(name)) return g; return GROUPS.length - 1; }
  function dimOrder(model) {                   // dims sorted by group (stable inside a group)
    if (model._order) return model._order;
    const idx = model.dimNames.map((n, i) => i);
    idx.sort((a, b) => groupOf(model.dimNames[a]) - groupOf(model.dimNames[b]) || a - b);
    model._order = idx;
    return idx;
  }

  function tokLabel(row) {
    const L = S.res.tok.L;
    if (row < L) {
      const b = S.res.tok.bytes[row];
      return { top: b >= 33 && b < 127 ? String.fromCharCode(b) : b === 32 ? '␣' : b.toString(16).padStart(2, '0'), sub: String(row), kind: 'text' };
    }
    const inf = S.model.tokenInfo(L, row);
    const r0 = inf.roles[0];
    const sub = r0.startsWith('bit lane') ? 'L' + r0.split(' ')[2] : r0.startsWith('carry') ? 'C' + r0.split(' ').pop()
      : inf.j === 0 ? '80' : inf.j <= 8 ? 'pad' : 'o' + (inf.j - 9);
    return { top: String(inf.j), sub, kind: inf.kind };
  }
  function tokTitle(row) {
    const L = S.res.tok.L;
    if (row < L) return `token ${row}: text byte ${row} = 0x${S.res.tok.bytes[row].toString(16).padStart(2, '0')}`;
    const inf = S.model.tokenInfo(L, row);
    return `token ${row}: workspace token ${inf.j}\n${inf.roles.join('\n')}`;
  }
  const tokShort = (row) => tokTitle(row).split('\n').slice(0, 2).join(' · ');

  function loopPos(r) {
    const nb = S.ref.blocks.length, b = Math.floor(r / 64), t = r % 64;
    return { b, t, nb, real: b < nb };
  }
  function stateAfter(r) { return V.stateBefore(S.model, S.res, r + 1); }

  // ------------------------------------------------------------------ the run
  function getModel(name, prec) {
    const key = name + ':' + prec;
    if (!S.models[key]) S.models[key] = new V.Model(S.nets[name], prec);
    return S.models[key];
  }
  function setStatus(text, frac) {
    $('#status').textContent = text;
    $('#bar').style.width = (frac === undefined ? 0 : 100 * frac) + '%';
  }
  function computeStatus() {
    const res = S.res, ref = S.ref, nb = ref.blocks.length;
    S.loopStatus = []; S.firstBad = -1;
    for (let r = 0; r < res.R; r++) {
      const s = res.decoded[r], b = Math.floor(r / 64), t = r % 64;
      let ok;
      if (b < nb) {
        const rr = ref.blocks[b].rounds[t];
        ok = s.regs.every((x, k) => x === rr.after[k]) && s.ph === (t + 1) % 64;
      } else ok = s.H.every((x, k) => x === ref.blocks[nb - 1].Hout[k]) && Math.round(s.done) === 1;
      S.loopStatus.push(ok);
      if (!ok && S.firstBad < 0) S.firstBad = r;
    }
  }
  async function runNow() {
    const text = $('#text').value, name = $('#net').value, prec = $('#precision').value;
    const bytes = new TextEncoder().encode(text);
    if (bytes.length > 1975) { setStatus('at most 1,975 bytes'); return; }
    if (bytes.length > 400
      && !confirm(`${bytes.length} bytes: the CPU run in the browser grows as n³ and may take minutes. Continue?`)) return;
    $('#runBtn').disabled = true; $('#stopBtn').disabled = false;
    S.abort = { aborted: false };
    try {
      S.ref = V.shaTrace(bytes);
      S.webcrypto = null;
      if (crypto && crypto.subtle) {
        crypto.subtle.digest('SHA-256', bytes).then((buf) => {
          S.webcrypto = Array.from(new Uint8Array(buf), (x) => x.toString(16).padStart(2, '0')).join('');
          if (S.view === 'overview') renderOverview();
        }).catch(() => {});
      }
      setStatus('loading the network …', 0);
      await new Promise((r) => setTimeout(r, 0));
      S.model = getModel(name, prec);
      S.res = await V.run(S.model, text, {
        onProgress: (r, R) => setStatus(`loop ${r} / ${R}`, r / R), signal: S.abort });
      computeStatus();
      S.cache = { loop: null, caps: null, P: new Map() };
      S.loop = 0; S.layer = 0; S.head = 0; S.role = null; S.unit = null; S.section = null;
      S.token = S.model.layout(S.res.tok.L).lanes[0];
      setStatus(`done in ${(S.res.ms / 1000).toFixed(2)} s`, 1);
    } catch (e) {
      setStatus(e.message === 'stopped' ? 'stopped' : 'error: ' + e.message, 0);
      if (e.message !== 'stopped') console.error(e);
    } finally {
      $('#runBtn').disabled = false; $('#stopBtn').disabled = true;
      setupLoopNav(); render();
    }
  }

  // ------------------------------------------------------------------ navigation
  function setView(v) {
    S.view = v;
    $$('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.view === v));
    $$('.view').forEach((s) => s.classList.toggle('on', s.id === 'view-' + v));
    setupLoopNav(); render();
  }
  function setupLoopNav() {
    const show = S.res && ['state', 'loop'].includes(S.view);
    $('#loopnav').classList.toggle('hidden', !show);
    if (!S.res) return;
    const sl = $('#loopSlider');
    sl.max = S.res.R - 1; sl.value = S.loop;
    const p = loopPos(S.loop), ok = S.loopStatus[S.loop];
    $('#loopLabel').innerHTML = `<b>Loop ${S.loop + 1}</b> <span class="k">of ${S.res.R}</span> · `
      + (p.real ? `block ${p.b + 1} of ${p.nb}, <b>round ${p.t}</b>` : `spare block (the network has set “done”)`)
      + ` · <span class="badge ${ok ? 'ok' : 'bad'}">${ok ? 'state = reference' : 'differs from reference'}</span>`;
    renderResultBar(p);
  }
  /* The output the network gives after the selected loop (its output layer rewrites the 64 hex digits from H in every
   * loop), next to the reference digest. Nothing from later loops is shown: the slider replays a finished run. */
  function renderResultBar(p) {
    const res = S.res, want = S.ref.digest;
    const now = S.model.readout(stateAfter(S.loop), res.n).text;
    const digits = (got) => Array.from({ length: 64 }, (_, i) => {
      const c = got[i] || '·';
      return `<span class="${c === want[i] ? 'same' : 'other'}">${c}</span>`;
    }).join('');
    const b = p.b, t = p.t;
    let what;
    if (!p.real) what = `H after the last block; “done” keeps it fixed until loop ${res.R}`;
    else if (t === 63) what = `H after block ${b + 1} of ${p.nb}${b === p.nb - 1 ? ': the final hash' : ''}`;
    else what = b === 0 ? `the initial value H = IV; H first changes in round 63 (loop ${64})`
      : `H after block ${b} of ${p.nb}; it changes again in round 63 of this block (loop ${64 * b + 64})`;
    const last = S.loop === res.R - 1;
    const badge = now === want ? ' <span class="badge ok">= reference</span>'
      : last ? ' <span class="badge bad">≠ reference</span>' : '';
    $('#resultbar').innerHTML = `
      <span><span class="src net">transformer</span> ${last ? `final output (after all ${res.R} loops)` : `output after loop ${S.loop + 1}`}</span>
      <span><span class="digest net-hl">${digits(now)}</span>${badge}<span class="why">${what}</span></span>
      <span><span class="src ref">reference</span> conventional SHA-256</span>
      <span><span class="digest ref-hl">${want}</span><span class="why">computed the ordinary way, in plain JavaScript, for comparison</span></span>`;
  }
  function setLoop(r) {
    if (!S.res) return;
    S.loop = clamp(r, 0, S.res.R - 1);
    setupLoopNav(); render();
  }
  function render() {
    hideTip();
    ({ overview: renderOverview, state: renderState, loop: renderLoop, weights: renderWeights,
      about: renderAbout })[S.view]();
  }
  function needRun(el) {
    if (!S.res) { el.innerHTML = '<div class="panel"><p class="empty">Press <b>Run</b> first.</p></div>'; return true; }
    return false;
  }

  // ------------------------------------------------------------------ 1 overview
  function digestHTML(got, want) {
    let s = '';
    for (let i = 0; i < 64; i++) {
      const c = got[i] || '·';
      s += want && c !== want[i] ? `<span class="bad">${c}</span>` : c;
    }
    return s;
  }
  function renderOverview() {
    const el = $('#view-overview');
    if (!S.res) {
      el.innerHTML = `<div class="explain"><b>Start here.</b> Type a text above and press <b>Run</b>. The page tokenises
        the text, runs the transformer loop by loop, reads the 64 hex digits off its output tokens, and compares them with
        an ordinary SHA-256. Afterwards the tabs let you zoom in: <b>2</b> shows where the transformer keeps the SHA-256 state,
        <b>3</b> how each layer computes it, <b>4</b> the weights themselves.</div>`;
      return;
    }
    const model = S.model, n = S.res.n, R = S.res.R;
    const digest = S.res.digest, want = S.ref.digest, ok = digest === want;
    const nL = model.layers.length, K = model.meta.bits;
    const nb = S.ref.blocks.length;
    const prec = S.res.precision;
    const precName = { f64: 'float64', f32: 'float32 (emulated)' }[prec];
    const expectedFail = !ok && prec === 'f32' && K >= 16;        // these networks need float64 (paper, the limb dial)
    el.innerHTML = `
      <div class="panel">
        <div class="legend" style="margin-bottom:8px"><span><span class="src net">transformer</span> what the network computed (this work)</span>
          <span><span class="src ref">reference</span> conventional SHA-256, for comparison</span></div>
        <div class="kv">
          <span><span class="src net">transformer</span> output</span><span class="digest net-hl">${digestHTML(digest, want)}</span>
          <span><span class="src ref">reference</span> SHA-256 in plain JavaScript</span><span class="digest ref-hl">${want}</span>
          <span><span class="src ref">reference</span> the browser's WebCrypto</span>${S.webcrypto ? `<span class="digest ref-hl">${S.webcrypto}</span>` : '<span class="note">not available (needs a secure context)</span>'}
        </div>
        <p style="margin-top:8px">${ok ? '<span class="badge ok">bit-exact: the transformer computed SHA-256</span>'
          : '<span class="badge bad">wrong digest</span>'
            + (expectedFail ? ' <span class="badge neutral">expected: this network needs float64</span>' : '')}
          ${(S.firstBad < 0 ? ` <span class="badge ok">the state matches the reference after all ${R} loops</span>`
            : ` <span class="badge bad">first wrong state after loop ${S.firstBad + 1} (block ${Math.floor(S.firstBad / 64) + 1}, round ${S.firstBad % 64})</span>`)}
          <span class="note">network ${esc(model.raw.name)} (K = ${K}), ${precName}</span></p>
        ${expectedFail ? `<p><b>This wrong digest is the expected result, not a fault of the page.</b> ${K === 32
          ? `The K = 32 network adds up to eight 32-bit words in one step, so it must tell apart sums of up to about
          2<sup>35</sup> at a resolution of 1, and float32 holds only 24 significant bits.`
          : `The K = ${K} network adds 32-bit words in steps of ${K} bits, and the units that extract the sum bits then
          need more significant bits than the 24 that float32 holds.`} Every bit is still exactly 0 or 1, so the error
          is silent. This is the precision limit the paper measures. Choose the network <b>k8</b> to see the fix
          (additions in steps of 8 bits), or float64 to see this network compute correctly.</p>`
          : !ok && prec !== 'f64' ? `<p class="note">This combination was not expected to fail. From K = 8 on the limb
          networks are exact in float32 on the short texts tested here (up to 130 bytes); long messages in emulated
          float32 are untested. One limit is measured elsewhere: with fused GPU attention, K = 8 is correct up to
          1,665 bytes and wrong from 1,666 bytes on.</p>` : ''}
      </div>
      <div class="cards">
        <div class="card"><div class="v">${S.ref.L}</div><div class="k">bytes of text (UTF-8)</div></div>
        <div class="card"><div class="v">${n}</div><div class="k">tokens = bytes + 73 workspace</div></div>
        <div class="card"><div class="v">${nb}</div><div class="k">SHA-256 blocks of 64 bytes</div></div>
        <div class="card"><div class="v">${R}</div><div class="k">loops = 64 · (blocks + 1)</div></div>
        <div class="card"><div class="v">${nL}</div><div class="k">layers in the shared block</div></div>
        <div class="card"><div class="v">${(R * nL).toLocaleString('en')}</div><div class="k">layer applications</div></div>
        <div class="card"><div class="v">${model.nonzero.toLocaleString('en')}</div><div class="k">nonzero weights, all written by formula</div></div>
        <div class="card"><div class="v">${(S.res.ms / 1000).toFixed(2)} s</div><div class="k">run time in this browser</div></div>
      </div>
      <h2>The pipeline <span class="note">(click a step)</span></h2>
      <div class="pipeline">
        <div class="st" data-go="state"><b>Text → bytes</b><span>UTF-8, ${S.ref.L} bytes; SHA-256 pads them to ${nb} block${nb > 1 ? 's' : ''}</span></div>
        <div class="arrow">→</div>
        <div class="st" data-go="state"><b>Tokens</b><span>one per byte, then 73 workspace tokens: padding, carry tokens, 32 bit lanes, 64 output slots</span></div>
        <div class="arrow">→</div>
        <div class="st" data-go="weights"><b>Embedding</b><span>3 lookup tables (byte, position, slot) give each token its ${model.d} numbers</span></div>
        <div class="arrow">→</div>
        <div class="st loopbox" data-go="loop"><b>Loop × ${R}</b><span>the same ${nL} layers each time; one loop = one SHA-256 round (64 per block, then one spare block)</span></div>
        <div class="arrow">→</div>
        <div class="st" data-go="state"><b>Readout</b><span>each output slot writes the hex digit with the largest logit; all other tokens write nothing</span></div>
      </div>
      <h2>The registers a–h after every loop</h2>
      <p class="note">One row per loop (top: loop 1), 8 × 32 columns: the bits of a … h (bit 31 left) as the network holds
        them in its 32 bit lanes. The strip on the left is green where the state equals the reference SHA-256, red where it
        does not, grey in the spare block. In the spare block the round machinery keeps running on the padding, but
        “done” is set, so H no longer changes and the output stays fixed. Click a row to open that loop.</p>
      <div class="heat-wrap" style="display:inline-block"><canvas id="ovBits"></canvas></div>`;
    $$('[data-go]', el).forEach((b) => (b.onclick = () => setView(b.dataset.go)));
    drawOverviewBits();
  }
  function drawOverviewBits() {
    const res = S.res, R = res.R, cv = $('#ovBits');
    const rowH = Math.max(1, Math.min(4, Math.floor(640 / R))), cw = 3, gap = 6, stripW = 10;
    const W = stripW + gap + 8 * (32 * cw + gap);
    cv.width = W; cv.height = R * rowH;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, cv.height);
    for (let r = 0; r < R; r++) {
      const p = loopPos(r);
      ctx.fillStyle = !p.real ? '#c9ccd2' : S.loopStatus[r] ? '#1d8a4e' : '#c4302b';
      ctx.fillRect(0, r * rowH, stripW, rowH);
      const regs = res.decoded[r].regs;
      for (let k = 0; k < 8; k++) {
        const x0 = stripW + gap + k * (32 * cw + gap);
        for (let i = 31; i >= 0; i--) {
          ctx.fillStyle = (regs[k] >>> i) & 1 ? '#2b2f38' : '#e9ebef';
          ctx.fillRect(x0 + (31 - i) * cw, r * rowH, cw, rowH);
        }
      }
    }
    const at = (e) => {
      const b = cv.getBoundingClientRect();
      const x = (e.clientX - b.left) * cv.width / b.width, r = Math.floor((e.clientY - b.top) * cv.height / b.height / rowH);
      const k = Math.floor((x - stripW - gap) / (32 * cw + gap)), i = 31 - Math.floor((x - stripW - gap - k * (32 * cw + gap)) / cw);
      return { r, k, i };
    };
    cv.style.cursor = 'pointer';
    cv.onmousemove = (e) => {
      const { r, k, i } = at(e);
      if (r < 0 || r >= R) return hideTip();
      const p = loopPos(r);
      let s = `loop ${r + 1}: ` + (p.real ? `block ${p.b + 1}, round ${p.t}` : 'spare block');
      if (k >= 0 && k < 8 && i >= 0 && i < 32) s += `\n${REG[k]} = ${hex(res.decoded[r].regs[k])}, bit ${i} = ${(res.decoded[r].regs[k] >>> i) & 1}`;
      showTip(e, s);
    };
    cv.onmouseleave = hideTip;
    cv.onclick = (e) => { const { r } = at(e); if (r >= 0 && r < R) { S.loop = r; setView('state'); } };
  }

  // ------------------------------------------------------------------ 2 network state
  function renderState() {
    const el = $('#view-state');
    if (needRun(el)) return;
    const model = S.model, res = S.res, d = model.d, L = res.tok.L, n = res.n, lay = model.layout(L);
    const h = stateAfter(S.loop), hb = V.stateBefore(model, res, S.loop);
    const dec = res.decoded[S.loop], p = loopPos(S.loop);
    const rd = p.real ? S.ref.blocks[p.b].rounds[p.t] : null, blk = p.real ? S.ref.blocks[p.b] : S.ref.blocks[p.nb - 1];
    const ro = model.readout(h, n);
    let toks = '';
    for (let i = 0; i < n; i++) {
      const t = tokLabel(i), dg = i >= L + 9 ? model.alphabet[ro.best[i]] : null;
      const sub = dg !== null ? `${t.sub}:${dg || '∅'}` : t.sub;
      const ttl = tokTitle(i) + (dg !== null ? `\nwrites “${dg}” after this loop` : '');
      toks += `<div class="tok ${t.kind}${S.token === i ? ' sel' : ''}" data-tok="${i}" title="${esc(ttl)}">${esc(t.top)}<small>${esc(sub)}</small></div>`;
    }
    const laneRow = (name) => {
      let s = '<span class="bits">';
      for (let i = 31; i >= 0; i--) {
        const v = h[lay.lanes[i] * d + model.dims[name]];
        s += `<i class="${v === 1 ? 'b1' : v === 0 ? '' : 'diff'}${i % 4 === 3 && i !== 31 ? ' g' : ''}" title="lane ${i}, dim ${name}: ${v}"></i>`;
      }
      return s + '</span>';
    };
    const cmp = (x, y) => (y === null || y === undefined ? '<td class="note">–</td><td></td>'
      : `<td class="mono refcell">${hex(y)}</td><td>${x === y ? '<span class="ok">✓</span>' : '<span class="bad">✗</span>'}</td>`);
    let rows = '';
    for (let k = 0; k < 8; k++) {
      rows += `<tr><td><b>${REG[k]}</b></td><td>${laneRow('r' + REG[k])}</td><td class="mono netcell">${hex(dec.regs[k])}</td>${cmp(dec.regs[k], rd ? rd.after[k] : null)}</tr>`;
    }
    for (let k = 0; k < 8; k++) {
      const want = p.real ? (p.t === 63 ? blk.Hout[k] : blk.Hin[k]) : blk.Hout[k];
      rows += `<tr><td><b>H${k}</b></td><td>${laneRow('H' + k)}</td><td class="mono netcell">${hex(dec.H[k])}</td>${cmp(dec.H[k], want)}</tr>`;
    }
    for (let k = 1; k <= 15; k++) {
      const idx = p.real ? p.t - k + 1 : -1;
      rows += `<tr><td><b>w${k}</b> <span class="note">${idx >= 0 ? 'W[' + idx + ']' : ''}</span></td><td>${laneRow('w' + k)}</td><td class="mono netcell">${hex(dec.w[k - 1])}</td>${cmp(dec.w[k - 1], idx >= 0 ? blk.W[idx] : null)}</tr>`;
    }
    const preIdx = p.real && p.t + 1 >= 16 && p.t + 1 < 64 ? p.t + 1 : -1;
    rows += `<tr><td><b>pre</b> <span class="note">${preIdx >= 0 ? 'W[' + preIdx + ']' : ''}</span></td><td>${laneRow('pre')}</td><td class="mono netcell">${hex(dec.pre)}</td>${cmp(dec.pre, preIdx >= 0 ? blk.W[preIdx] : null)}</tr>`;
    let gb = '', lastG = -1;
    const order = dimOrder(model);
    order.forEach((k) => { const g = groupOf(model.dimNames[k]); if (g !== lastG) { gb += `<span style="--sw:hsl(${g * 29},55%,62%)">${GROUPS[g][0]}</span>`; lastG = g; } });
    el.innerHTML = `
      <div class="panel st-tokens">
        <div class="phead"><h3>Tokens</h3>
          <div class="legend"><span style="--sw:#e6f2dc">text byte</span><span style="--sw:#f8d9e3">pad 0x80</span>
            <span style="--sw:#ece4f7">zero pad / length</span><span style="--sw:#dff0f2">output slot</span>
            <span style="--sw:#fbe9d2">carry token</span><span style="--sw:#e1e9fb">bit lane (also an output slot)</span></div>
          <span class="note">click to inspect · after the colon: the hex digit an output slot writes after this loop</span>
          ${info(`The transformer's whole state is the <b>residual stream</b>: ${n} tokens × ${d} numbers. Each layer reads
            it and adds to it. Every dimension has a name (from <code>dims.json</code>, written by the builder). The 32-bit
            words of SHA-256 are stored <b>bit-sliced</b>: workspace token “lane i” holds bit i of every word (a … h,
            H0 … H7, the schedule window), like 32 SIMD lanes. On the left, the words are read back from the lanes after the
            selected loop and compared with the reference; a lane bit that is not exactly 0 or 1 would show in red.`, true)}</div>
        <div class="tokens">${toks}</div>
      </div>
      <div class="panel flex st-words">
        <div class="phead"><h3>SHA-256 state in the bit lanes, after loop ${S.loop + 1}</h3></div>
        <p class="note">${p.real ? `= after round ${p.t} of block ${p.b + 1}` : 'spare block'} · round counter ph = ${dec.ph}
          · byte pointer ptr = ${fmt(dec.ptr)} · done = ${fmt(dec.done)} · largest |bit − round(bit)| = ${dec.maxDev}</p>
        <div class="grow"><table class="t"><tr><th>word</th><th><span class="src net">transformer</span> lanes 31 … 0</th><th><span class="src net">transformer</span></th><th><span class="src ref">reference</span></th><th></th></tr>${rows}</table></div>
      </div>
      <div class="panel flex st-heat">
        <div class="phead"><h3>Residual stream after loop ${S.loop + 1}</h3>
          <label class="note"><input type="checkbox" id="hText" ${S.heat.text ? 'checked' : ''}> text tokens too</label>
          <label class="note"><input type="checkbox" id="hDiff" ${S.heat.diff ? 'checked' : ''}> only what this loop changed</label>
          <span class="note"><span class="scale"></span> − · 0 · + (log above 1)</span></div>
        <div class="legend nowrap">${gb}</div>
        <div class="heat-fit" id="resWrap" style="margin-top:3px"><canvas id="resHeat"></canvas></div>
      </div>
      <div class="panel st-tok" id="tokPanel"></div>`;
    $$('[data-tok]', el).forEach((x) => (x.onclick = () => { S.token = +x.dataset.tok; renderState(); }));
    $('#hText').onchange = (e) => { S.heat.text = e.target.checked; renderState(); };
    $('#hDiff').onchange = (e) => { S.heat.diff = e.target.checked; renderState(); };
    tokenPanel($('#tokPanel'), h, hb);
    const rowsIdx = [];
    for (let i = S.heat.text ? 0 : L; i < n; i++) rowsIdx.push(i);
    const rm = room($('#resWrap'));
    const cw = Math.max(1, Math.floor(rm.w / d)), ch = Math.max(2, Math.floor(rm.h / rowsIdx.length));
    heatmap($('#resHeat'), rowsIdx.length, d, cw, ch,
      (r, c) => { const i = rowsIdx[r], k = order[c]; return S.heat.diff ? h[i * d + k] - hb[i * d + k] : h[i * d + k]; },
      (r, c) => {
        const i = rowsIdx[r], k = order[c];
        return `${tokTitle(i)}\ndim ${k}: ${model.dimNames[k]} (${GROUPS[groupOf(model.dimNames[k])][0]})\nvalue ${fmt(h[i * d + k])}`
          + (h[i * d + k] !== hb[i * d + k] ? `\nbefore this loop ${fmt(hb[i * d + k])}` : '');
      },
      (r) => { S.token = rowsIdx[r]; renderState(); },
      (ctx) => {
        let lg = -1;
        order.forEach((k, c) => { const g = groupOf(model.dimNames[k]); if (g !== lg) { ctx.fillStyle = `hsl(${g * 29},55%,62%)`; ctx.fillRect(c * cw, 0, 1, rowsIdx.length * ch); lg = g; } });
        const sr = rowsIdx.indexOf(S.token);
        if (sr >= 0) { ctx.strokeStyle = '#000'; ctx.lineWidth = 1; ctx.strokeRect(0.5, sr * ch + 0.5, d * cw - 1, ch - 1); }
      });
    stretch($('#resHeat'), rm.w, rm.h);
  }
  function tokenPanel(el, h, hb) {
    const model = S.model, d = model.d, i = S.token;
    if (i === null || i === undefined) { el.innerHTML = '<p class="note">Select a token.</p>'; return; }
    const groups = {};
    for (let k = 0; k < d; k++) {
      if (h[i * d + k] === 0 && hb[i * d + k] === 0) continue;
      const g = groupOf(model.dimNames[k]);
      (groups[g] = groups[g] || []).push(k);
    }
    let s = `<div class="phead"><h3>Token ${i}</h3><span class="note">${esc(tokTitle(i).split('\n').slice(1).join(' · ') || 'text byte')}</span>
      <span class="note">· its nonzero dimensions after loop ${S.loop + 1}; changed in this loop in <b>bold</b></span></div><div class="dimlist">`;
    Object.keys(groups).sort((a, b) => a - b).forEach((g) => {
      s += `<div class="g"><b>${GROUPS[g][0]}</b>`;
      for (const k of groups[g]) {
        const v = h[i * d + k], ch = v !== hb[i * d + k];
        s += `<div class="it${ch ? ' ch' : ''}"><span>${model.dimNames[k]}</span><span>${fmt(v)}${ch ? ` <span class="was">(was ${fmt(hb[i * d + k])})</span>` : ''}</span></div>`;
      }
      s += '</div>';
    });
    el.innerHTML = s + '</div>';
  }

  // ------------------------------------------------------------------ 3 inside one loop
  function layerInfo(l) {
    const M = S.model.meta.limbs, nL = S.model.layers.length;
    if (l === 0) return ['Operands', 'Gathers everything the round needs. 12 heads rotate words across the lanes (for Σ1, Σ0, σ0, σ1); one head fetches the message byte at the pointer, one checks for the end of the message, one reads the length. The MLP computes the parities (the XORs of Σ, σ), Ch, Maj, selects W[t] and K[t], advances the round counter and the pointer, sets “done”, and writes the length bytes.'];
    if (l === nL - 2) return ['H update', 'In round 63 of a real block: H ← a … h (which already hold H + the round’s result). No attention.'];
    if (l === nL - 1) return ['Output', 'Each of the 64 output slots gathers the 4 bits of its hex digit from 4 lanes (4 heads, one per bit), and the MLP selects its word H_k. The linear readout turns the 4 bits into one of 16 hex digits.'];
    if (l === 2 * M - 1) return [M > 1 ? `Sum pass ${M}/${M} + commit` : 'Sums + commit', `The causal sum head hands every lane the weighted sum of the operand bits below it in its ${S.model.meta.bits}-bit limb (plus the carry coming in). Pairs of ReLU steps turn it into bit i of each of the nine sums (a′, e′, b′ … h′, W[t+1]). The MLP then commits the round: the registers, the schedule window and the next word.`];
    if (l % 2 === 1) return [`Sum pass ${(l + 1) / 2}/${M}`, 'The causal sum head gives every lane its weighted partial sum inside its limb; at each limb’s top lane, ReLU steps compute the carry-out (0 … 7) of all nine sums.'];
    return ['Carry copy', 'One head moves each limb’s carry-out to the carry token in front of the next limb; the MLP clears the carry-outs.'];
  }
  function loopCaps() {
    if (S.cache.loop !== S.loop) {
      S.cache.loop = S.loop; S.cache.caps = V.traceLoop(S.model, S.res, S.loop); S.cache.P = new Map();
    }
    return S.cache.caps;
  }
  function layerP(l) {
    if (!S.cache.P.has(l)) S.cache.P.set(l, V.traceLayer(S.model, S.res, S.loop, l).P);
    return S.cache.P.get(l);
  }
  function termList(rows, vals, hrow) {        // "re + rf + 16·isl" (with the values on a token if hrow is given)
    const model = S.model;
    return Array.from(rows, (r, k) => {
      const w = vals[k], name = model.dimNames[r];
      const wv = w === 1 ? '' : w === -1 ? '−' : `${fmt(w)}·`;
      return `<span class="w">${wv}</span><span class="dim">${name}</span>` + (hrow !== undefined ? `<span class="val">[${fmt(hrow[r])}]</span>` : '');
    }).join(' + ').replace(/\+ <span class="w">−/g, '− <span class="w">').replace(/\+ <span class="w">-/g, '− <span class="w">') || '0';
  }
  function renderLoop() {
    const el = $('#view-loop');
    if (needRun(el)) return;
    const model = S.model, res = S.res, n = res.n, d = model.d, caps = loopCaps(), p = loopPos(S.loop);
    S.layer = clamp(S.layer, 0, model.layers.length - 1);
    let strip = '';
    caps.forEach((cap, l) => {
      const L = model.layers[l], dff = L.dff;
      let act = 0, changed = 0;
      for (let u = 0; u < dff; u++) for (let i = 0; i < n; i++) if (cap.pre[i * dff + u] > 0) { act++; break; }
      for (let k = 0; k < n * d; k++) if (cap.hOut[k] !== cap.hIn[k]) changed++;
      strip += `<div class="layer${l === S.layer ? ' on' : ''}${changed ? '' : ' idle'}" data-layer="${l}" title="${esc(layerInfo(l)[1])}">
        <b>L${l} · ${esc(layerInfo(l)[0])}</b><span>${L.heads.length} head${L.heads.length === 1 ? '' : 's'} · ${act}/${dff} units active · ${changed} changed</span></div>`;
    });
    const l = S.layer, L = model.layers[l], cap = caps[l], [lname, ldesc] = layerInfo(l);
    if (!S.section || (S.section === 'attn' && !L.heads.length)) S.section = L.heads.length ? 'attn' : 'mlp';
    const sec = S.section;
    el.innerHTML = `
      <div class="layers">${strip}</div>
      <div class="lhead"><b style="white-space:nowrap">Layer ${l}: ${esc(lname)}</b><span class="desc" title="${esc(ldesc)}">${esc(ldesc)}</span>
        <div class="seg"><button data-sec="attn" ${L.heads.length ? '' : 'disabled'} class="${sec === 'attn' ? 'on' : ''}">Attention (${L.heads.length} head${L.heads.length === 1 ? '' : 's'})</button><button data-sec="mlp" class="${sec === 'mlp' ? 'on' : ''}">MLP (${L.dff} units)</button><button data-sec="delta" class="${sec === 'delta' ? 'on' : ''}">What changed</button></div>
        ${info(`One loop applies the same ${model.layers.length} layers, always in this order. Each layer is attention
          (heads that move information between tokens) followed by an MLP (ReLU units that compute on each token
          separately); both add their result to the residual stream. Pick a layer above, then attention, MLP or what
          changed. Every number is the actual value in loop ${S.loop + 1} ${p.real ? `(round ${p.t} of block ${p.b + 1})` : '(spare block)'}.`, true)}</div>
      <div class="sub2" id="loopBody"></div>`;
    $$('[data-layer]', el).forEach((x) => (x.onclick = () => { S.layer = +x.dataset.layer; S.head = 0; S.role = null; S.unit = null; S.section = null; renderLoop(); }));
    $$('[data-sec]', el).forEach((x) => (x.onclick = () => { S.section = x.dataset.sec; renderLoop(); }));
    const body = $('#loopBody');
    if (sec === 'attn') renderHeads(body, l, L, cap);
    else if (sec === 'mlp') renderUnits(body, l, L, cap);
    else renderDelta(body, cap);
    const on = $('.layer.on', el); if (on) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function headSummary(L, hi) {
    const model = S.model, hd = L.heads[hi], set = (cols, a, b) => {
      const s = new Set(); for (let c = a; c < b; c++) for (const r of cols[c].rows) s.add(model.dimNames[r]); return [...s];
    };
    const writes = new Set();
    for (let c = hd.v0; c < hd.v0 + hd.dv; c++) for (const k of L.Wo[c].cols) writes.add(model.dimNames[k]);
    return { q: set(L.Wq, hd.q0, hd.q0 + hd.dk), k: set(L.Wk, hd.q0, hd.q0 + hd.dk), v: set(L.Wv, hd.v0, hd.v0 + hd.dv), o: [...writes] };
  }
  function renderHeads(body, l, L, cap) {
    const model = S.model, roles = model.raw.roles.heads[l], n = S.res.n, Ltext = S.res.tok.L;
    S.head = clamp(S.head, 0, L.heads.length - 1);
    const hi = S.head, hd = L.heads[hi], sm = headSummary(L, hi), P = layerP(l);
    const rows = [];
    for (let i = S.heat.text ? 0 : Ltext; i < n; i++) rows.push(i);
    const qi = S.token !== null ? S.token : rows[0];
    const top = [];
    for (let j = 0; j < n; j++) { const w = P[hi][qi * n + j]; if (w > 1e-6) top.push([j, w]); }
    top.sort((a, b) => b[1] - a[1]);
    const out = [];
    for (let c = 0; c < hd.dv; c++) {
      const tgt = Array.from(L.Wo[hd.v0 + c].cols, (k) => model.dimNames[k]).join(', ');
      out.push(`<tr><td class="mono">${tgt}</td><td class="mono">${fmt(cap.attnOut[qi * L.sv + hd.v0 + c])}</td></tr>`);
    }
    body.style.gridTemplateColumns = 'minmax(0, 1fr) minmax(300px, 0.55fr)';
    body.innerHTML = `
      <div class="panel flex">
        <div class="chips">${L.heads.map((h, i) => `<span class="chip${i === hi ? ' on' : ''}" data-head="${i}">${l}.${i} ${esc(roles[i])}</span>`).join('')}</div>
        <div class="kv" style="flex:none"><span>head ${l}.${hi}</span><span><b>${esc(roles[hi])}</b> · d<sub>k</sub> = ${hd.dk}, d<sub>v</sub> = ${hd.dv}, ${hd.causal ? 'causal mask (a token sees only earlier tokens)' : 'no mask'}</span>
          <span>query · key read</span><span class="mono">${sm.q.join(', ')} · ${sm.k.join(', ')}</span>
          <span>value reads → writes</span><span class="mono">${sm.v.join(', ')} → ${sm.o.join(', ')}</span></div>
        <div class="heat-tools"><label><input type="checkbox" id="aText" ${S.heat.text ? 'checked' : ''}> text tokens too</label>
          <span>rows: who reads (query) · columns: who is read (key) · click a row to select that token</span>
          ${info(`Attention weights of this head in this loop. Tokens whose query is zero (most non-lane tokens for a
            rotation head) spread their attention evenly; what they receive is never used, because every unit that reads
            it is gated to the tokens that matter.`)}</div>
        <div class="heat-fit" id="attnWrap"><canvas id="attnHeat"></canvas></div>
      </div>
      <div class="panel">
        <h3>Token ${qi} reads</h3><p class="note">${esc(tokShort(qi))}</p>
        <table class="t"><tr><th>from token</th><th>weight</th></tr>${top.slice(0, 10).map(([j, w]) => `<tr class="click" data-tok="${j}"><td>${esc(tokShort(j))}</td><td class="mono">${fmt(w)}</td></tr>`).join('')}
        ${top.length > 10 ? `<tr><td colspan="2" class="note">… ${top.length - 10} more tokens with weight > 10⁻⁶</td></tr>` : ''}</table>
        <h3 style="margin-top:8px">and adds</h3><table class="t"><tr><th>to dimension</th><th>value</th></tr>${out.join('')}</table>
      </div>`;
    $$('[data-head]', body).forEach((x) => (x.onclick = () => { S.head = +x.dataset.head; renderLoop(); }));
    $('#aText').onchange = (e) => { S.heat.text = e.target.checked; renderLoop(); };
    $$('[data-tok]', body).forEach((x) => (x.onclick = () => { S.token = +x.dataset.tok; renderLoop(); }));
    const rm = room($('#attnWrap'));
    const cell = Math.max(1, Math.floor(Math.min(rm.w, rm.h) / rows.length));
    heatmap($('#attnHeat'), rows.length, rows.length, cell, cell, (r, c) => P[hi][rows[r] * n + rows[c]],
      (r, c) => `query ${tokShort(rows[r])}\nkey ${tokShort(rows[c])}\nweight ${fmt(P[hi][rows[r] * n + rows[c]])}`,
      (r) => { S.token = rows[r]; renderLoop(); },
      (ctx) => { const sr = rows.indexOf(qi); if (sr >= 0) { ctx.strokeStyle = '#000'; ctx.strokeRect(0.5, sr * cell + 0.5, rows.length * cell - 1, cell - 1); } });
    stretch($('#attnHeat'), rm.w, rm.h, true);
  }
  function roleGroup(role) {
    if (role.startsWith('replace or clear ')) return 'clear or move (one unit per value)';
    return role.replace(/ of sum [A-HW]$/, '');
  }
  function renderUnits(body, l, L, cap) {
    const model = S.model, roles = model.raw.roles.units[l], n = S.res.n, dff = L.dff;
    const activeOn = (u) => { const t = []; for (let i = 0; i < n; i++) if (cap.pre[i * dff + u] > 0) t.push(i); return t; };
    const byRole = new Map();
    for (let u = 0; u < dff; u++) {
      const r = roleGroup(roles[u]), e = byRole.get(r) || { units: [], active: 0 };
      e.units.push(u); if (activeOn(u).length) e.active++; byRole.set(r, e);
    }
    if (!S.role || !byRole.has(S.role)) S.role = [...byRole.keys()][0];
    const list = byRole.get(S.role).units;
    if (S.unit === null || !list.includes(S.unit)) S.unit = list.find((u) => activeOn(u).length) ?? list[0];
    let tbl = '<table class="t"><tr><th>unit</th><th>role</th><th>reads (w · dim)</th><th>bias</th><th>writes</th><th>active on</th></tr>';
    for (const u of list) {
      const a = activeOn(u), W2 = L.W2[u];
      tbl += `<tr class="click${u === S.unit ? ' sel' : ''}" data-unit="${u}"><td class="mono">${l}.${u}</td><td>${esc(roles[u])}</td>
        <td class="formula">${termList(L.W1[u].rows, L.W1[u].vals)}</td><td class="mono">${fmt(L.b1[u])}</td>
        <td class="formula">${termList(W2.cols, W2.vals)}</td>
        <td>${a.length ? a.length + ' token' + (a.length > 1 ? 's' : '') : '<span class="note">none</span>'}</td></tr>`;
    }
    tbl += '</table>';
    const u = S.unit, act = activeOn(u);
    const ti = S.token !== null && S.token !== undefined ? S.token : act[0] ?? model.layout(S.res.tok.L).lanes[0];
    const hrow = cap.hMid.subarray(ti * model.d, (ti + 1) * model.d);
    const pre = cap.pre[ti * dff + u], W1 = L.W1[u], W2 = L.W2[u];
    const outs = Array.from(W2.cols, (k, j) => `<span class="dim">${model.dimNames[k]}</span> += ${fmt(W2.vals[j])} · ${fmt(Math.max(pre, 0))} = <span class="val">${fmt(W2.vals[j] * Math.max(pre, 0))}</span>`).join('<br>');
    body.style.gridTemplateColumns = 'minmax(0, 1.5fr) minmax(320px, 1fr)';
    body.innerHTML = `
      <div class="panel flex">
        <div class="chips">${[...byRole].map(([r, e]) => `<span class="chip${r === S.role ? ' on' : ''}" data-role="${esc(r)}">${esc(r)}<span class="n">${e.active}/${e.units.length} active</span></span>`).join('')}</div>
        <div class="grow">${tbl}</div>
      </div>
      <div class="panel">
        <div class="phead"><h3>Unit ${l}.${u} on token ${ti}</h3>${info(`[x] is the value of that dimension on this token, after this
          layer's attention. A unit that adds a large number <i>g</i> to an indicator like <code>isl</code> (“is a lane”)
          and subtracts it in the bias is <b>gated</b>: it can only fire on tokens where the indicator is 1.`, true)}</div>
        <p class="note">${esc(tokShort(ti))}</p>
        <p class="note">active on: ${act.length ? act.slice(0, 40).map((i) => `<a href="#" data-tok="${i}">${i}</a>`).join(', ') + (act.length > 40 ? ' …' : '') : 'no token in this loop'}</p>
        <div class="formula">relu( ${termList(W1.rows, W1.vals, hrow)} ${L.b1[u] < 0 ? '− ' + fmt(-L.b1[u]) : '+ ' + fmt(L.b1[u])} )<br>
          = relu(${fmt(pre)}) = <b>${fmt(Math.max(pre, 0))}</b><br><br>${outs}</div>
      </div>`;
    $$('[data-role]', body).forEach((x) => (x.onclick = () => { S.role = x.dataset.role; S.unit = null; renderLoop(); }));
    $$('[data-unit]', body).forEach((x) => (x.onclick = () => { S.unit = +x.dataset.unit; renderLoop(); }));
    $$('[data-tok]', body).forEach((x) => (x.onclick = (e) => { e.preventDefault(); S.token = +x.dataset.tok; renderLoop(); }));
    const sel = $('tr.sel', body); if (sel) sel.scrollIntoView({ block: 'nearest' });
  }
  function renderDelta(body, cap) {
    const model = S.model, n = S.res.n, d = model.d;
    const dims = [], toks = [];
    for (let k = 0; k < d; k++) { for (let i = 0; i < n; i++) if (cap.hOut[i * d + k] !== cap.hIn[i * d + k]) { dims.push(k); break; } }
    for (let i = 0; i < n; i++) { for (const k of dims) if (cap.hOut[i * d + k] !== cap.hIn[i * d + k]) { toks.push(i); break; } }
    body.style.gridTemplateColumns = 'minmax(0, 1fr)';
    if (!dims.length) { body.innerHTML = '<div class="panel"><p class="note">Nothing: in this loop the layer left the residual stream unchanged.</p></div>'; return; }
    dims.sort((a, b) => groupOf(model.dimNames[a]) - groupOf(model.dimNames[b]) || a - b);
    body.innerHTML = `<div class="panel flex"><p class="note">${dims.length} dimensions on ${toks.length} tokens changed (new − old).
      Rows: tokens; columns: only the changed dimensions. Hover for names, click to select a token.</p>
      <div class="heat-fit" id="deltaWrap"><canvas id="deltaHeat"></canvas></div></div>`;
    const rm = room($('#deltaWrap'));
    const cw = Math.max(2, Math.floor(rm.w / dims.length)), ch = Math.max(2, Math.floor(rm.h / toks.length));
    heatmap($('#deltaHeat'), toks.length, dims.length, cw, ch,
      (r, c) => cap.hOut[toks[r] * d + dims[c]] - cap.hIn[toks[r] * d + dims[c]],
      (r, c) => `${tokShort(toks[r])}\n${model.dimNames[dims[c]]}: ${fmt(cap.hIn[toks[r] * d + dims[c]])} → ${fmt(cap.hOut[toks[r] * d + dims[c]])}`,
      (r) => { S.token = toks[r]; renderLoop(); });
    stretch($('#deltaHeat'), rm.w, rm.h);
  }

  // ------------------------------------------------------------------ 4 weights
  function renderWeights() {
    const el = $('#view-weights');
    const name = (S.model && S.model.raw.name) || $('#net').value;
    const raw = S.nets[name], A = raw.arrays, cfg = raw.cfg;
    const keys = Object.keys(A).sort((a, b) => {
      const o = (k) => (k.startsWith('emb') ? [0, k] : k.startsWith('out') ? [999, k] : [+k.slice(1).split('.')[0] + 1, k]);
      const [x, y] = [o(a), o(b)]; return x[0] - y[0] || (x[1] < y[1] ? -1 : 1);
    });
    if (!S.weights.key || !A[S.weights.key]) S.weights.key = 'L0.W1';
    const a = A[S.weights.key], [rows, cols] = a.shape.length === 2 ? a.shape : [1, a.shape[0]];
    const dimNames = []; for (const [k, v] of Object.entries(raw.meta.dims)) dimNames[v] = k;
    const vals = new Map(); a.val.forEach((v) => vals.set(v, (vals.get(v) || 0) + 1));
    const key = S.weights.key, m = key.match(/^L(\d+)\.(\w+)$/);
    const roleU = m ? raw.roles.units[+m[1]] : null;
    const rowName = (r) => {
      if (key === 'emb.0') return `byte ${r}${r === 256 ? ' (blank workspace token)' : ''}`;
      if (key === 'emb.1') return `position ${r}`;
      if (key === 'emb.2') return r === 0 ? 'slot 0 (text)' : `slot ${r} = workspace token ${r - 1}`;
      if (m && m[2] === 'W2') return `unit ${m[1]}.${r}: ${roleU[r]}`;
      if (m && m[2] === 'Wo') return `head output column ${r}`;
      if (a.shape.length === 1) return '';
      return `dim ${r}: ${dimNames[r]}`;
    };
    const colName = (c) => {
      if (key.startsWith('emb') || (m && ['W2', 'Wo', 'b2'].includes(m[2]))) return `dim ${c}: ${dimNames[c]}`;
      if (m && ['W1', 'b1'].includes(m[2])) return `unit ${m[1]}.${c}: ${roleU[c]}`;
      if (key === 'out.W' || key === 'out.b') return `output “${cfg.alphabet[c] || '(nothing)'}”`;
      if (m && ['Wq', 'Wk', 'Wv'].includes(m[2])) {
        const Lh = cfg.layers[+m[1]].heads; let o = 0;
        for (let h = 0; h < Lh.length; h++) { const w = m[2] === 'Wv' ? Lh[h].dv : Lh[h].dk; if (c < o + w) return `head ${m[1]}.${h} (${raw.roles.heads[+m[1]][h]}), column ${c - o}`; o += w; }
      }
      return `column ${c}`;
    };
    const dense = new Map(); a.idx.forEach((ix, j) => dense.set(ix, a.val[j]));
    el.innerHTML = `
      <div class="panel w-tools"><div class="phead"><h3>Weights of network ${esc(name)}</h3>
        <label class="note">matrix <select id="wKey">${keys.map((k) => `<option ${k === key ? 'selected' : ''}>${k}</option>`).join('')}</select></label>
        <label class="note">cell size <select id="wZoom">${[0, 1, 2, 3, 4, 6, 8, 12].map((z) => `<option value="${z}" ${z === S.weights.zoom ? 'selected' : ''}>${z ? z + ' px' : 'fit'}</option>`).join('')}</select></label>
        <span class="note">shape ${a.shape.join(' × ')} · ${a.val.length.toLocaleString('en')} nonzero (${(100 * a.val.length / (rows * cols)).toFixed(2)} %) · ${vals.size} distinct nonzero values</span>
        ${info(`<b>Written, not trained.</b> Every weight comes from a formula in <code>sha256/limbs/build_limbs.py</code>:
          rotations are queries rotated by 2πr/32 against keys (cos θ, sin θ) of the lanes, XOR is a parity of ReLU units, a
          sum is a head with weights 2<sup>r</sup>, and so on. So almost all weights are 0, and the nonzero ones take few
          distinct values. Network ${esc(name)}: ${cfg.layers.length} layers, d_model ${cfg.d_model}, weights.npz sha256
          <code>${raw.weights_sha256.slice(0, 16)}…</code>. Hover a cell for its row and column.`, true)}</div></div>
      <div class="panel flex"><div class="heat-fit" id="wWrap"><canvas id="wHeat"></canvas></div></div>
      <div class="panel"><h3>Most frequent values</h3><table class="t"><tr><th>value</th><th>count</th></tr>
        ${[...vals].sort((x, y) => y[1] - x[1]).slice(0, 24).map(([v, c]) => `<tr><td class="mono">${fmt(v)}</td><td>${c}</td></tr>`).join('')}</table></div>`;
    $('#wKey').onchange = (e) => { S.weights.key = e.target.value; renderWeights(); };
    $('#wZoom').onchange = (e) => { S.weights.zoom = +e.target.value; renderWeights(); };
    const rm = room($('#wWrap'));
    const z = S.weights.zoom || 1;
    heatmap($('#wHeat'), rows, cols, z, z, (r, c) => dense.get(r * cols + c) || 0,
      (r, c) => `${rowName(r)}\n${colName(c)}\nweight ${fmt(dense.get(r * cols + c) || 0)}`);
    if (!S.weights.zoom) stretch($('#wHeat'), rm.w, rm.h);
  }

  // ------------------------------------------------------------------ about
  function renderAbout() {
    $('#view-about').innerHTML = `<div class="panel">
      <h2>What this is</h2>
      <p>A looped transformer: one block of layers, applied R times with the same weights. Its weights are written by
      formula (<code>sha256/limbs/build_limbs.py</code>), with no training, in the network format of <i>Looped
      Weight-Space Programming</i> (LoopedWSP, MBZUAI 2026). One loop computes one SHA-256 round. The networks here split
      every 32-bit addition into limbs of K bits; K = 8 is exact in float32, K = 32 needs float64 (paper, Section on the
      limb dial). The reason: K = 32 adds up to eight 32-bit words in one step, so its sums reach about 2<sup>35</sup>
      and must be right to the last bit, and float32 has only 24 significant bits (whole numbers are exact only up to
      2<sup>24</sup>, about 16.7 million). So a wrong digest for K = 32 in float32 is the expected result on this
      page; K = 8 adds 8 bits at a time and keeps its values small. One limit was measured for K = 8 in float32: with fused GPU attention it is correct up to 1,665 bytes
      and wrong from 1,666 bytes on; a variant with a binary position lookup (<code>k8_bp</code>, not on this page) was
      correct on every longer message tested. To our knowledge this is the first looped (weight-shared) transformer that has been built and run to
      compute SHA-256 bit-exactly; an earlier SHA-256 transformer (Draguns et al., NeurIPS 2024) is unrolled and works on
      one pre-padded block.</p>
      <h2 style="margin-top:12px">What this page computes, and what it does not show</h2>
      <ul>
        <li><b>The forward pass is a re-implementation in JavaScript</b> of the runner's generic forward pass
          (<code>engine.js</code>), with sparse weights. It is not the runner used for the paper's measurements. It is
          checked here against a conventional SHA-256 on every run, and by <code>test_engine.js</code> in Node.</li>
        <li><b>float32, emulated</b>: every operation is rounded to float32 with <code>Math.fround</code>, following the
          runner's <code>numpy32</code> backend. Real float32 hardware may sum in another order or fuse operations.</li>
        <li>The page runs all loops first and keeps the state after each; the loop slider replays that run.</li>
        <li>Texts up to 1,975 bytes (the position table has 2,048 entries). The cost grows as n³, so long texts are slow
          on the CPU.</li>
      </ul>
      <h2 style="margin-top:12px">Colours</h2>
      <p><span class="src net">transformer</span> what the network computed (this work) ·
        <span class="src ref">reference</span> conventional SHA-256, for comparison.</p>
      <h2 style="margin-top:12px">Sources</h2>
      <p>Code, networks, data and paper: <a href="https://github.com/fischerf/looped-sha256-transformer">github.com/fischerf/looped-sha256-transformer</a>.
        In that repository: paper <code>paper/main.tex</code> · network: <code>sha256/limbs/</code> · runner:
        <code>external/LoopedWSP</code> (submodule) · this page: <code>docs/html/</code> (weights exported by
        <code>export_net.py</code>).</p>
      <h2 style="margin-top:12px">Keyboard</h2><p>← / → previous / next loop, PgUp / PgDn ± 64 loops (one block), Home / End.</p></div>`;
  }

  // ------------------------------------------------------------------ wiring
  function init() {
    const names = Object.keys(S.nets);
    const label = (n) => { const r = S.nets[n]; return `${n}: K = ${r.meta.bits}, ${r.cfg.layers.length} layers${n === 'k8' ? ' (robust, recommended)' : r.meta.bits >= 16 ? ' (needs float64)' : ''}`; };
    $('#net').innerHTML = names.sort((a, b) => S.nets[b].meta.bits - S.nets[a].meta.bits).map((n) => `<option value="${n}" ${n === 'k8' ? 'selected' : ''}>${label(n)}</option>`).join('');
    $('#controls').onsubmit = (e) => { e.preventDefault(); runNow(); };
    $('#stopBtn').onclick = () => { if (S.abort) S.abort.aborted = true; };
    $$('#examples button').forEach((b) => (b.onclick = () => { $('#text').value = b.dataset.t; runNow(); }));
    $('#text').onkeydown = (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); runNow(); } };
    $$('#tabs button').forEach((b) => (b.onclick = () => setView(b.dataset.view)));
    $('#loopSlider').oninput = (e) => setLoop(+e.target.value);
    $$('#loopnav [data-step]').forEach((b) => (b.onclick = () => {
      const s = b.dataset.step;
      setLoop(s === 'first' ? 0 : s === 'last' ? S.res.R - 1 : S.loop + +s);
    }));
    document.addEventListener('keydown', (e) => {
      if (!S.res || /TEXTAREA|INPUT|SELECT/.test(document.activeElement.tagName)) return;
      const step = { ArrowLeft: -1, ArrowRight: 1, PageUp: -64, PageDown: 64 }[e.key];
      if (step) { e.preventDefault(); setLoop(S.loop + step); }
      if (e.key === 'Home') setLoop(0);
      if (e.key === 'End') setLoop(S.res.R - 1);
    });
    document.addEventListener('click', (e) => {   // close an open info popup when clicking elsewhere
      $$('details.info[open]').forEach((d) => { if (!d.contains(e.target)) d.open = false; });
    });
    let rt = null;
    window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(render, 150); });
    // deep links: #text=abc&net=k8&precision=f64&view=loop&loop=5&layer=1&head=0&token=40&section=mlp
    const q = new URLSearchParams(location.hash.slice(1));
    if (q.has('text')) $('#text').value = q.get('text');
    if (q.has('net') && S.nets[q.get('net')]) $('#net').value = q.get('net');
    if (q.has('precision')) $('#precision').value = q.get('precision');
    render();
    runNow().then(() => {
      if (q.has('loop')) S.loop = clamp(+q.get('loop') - 1, 0, (S.res ? S.res.R : 1) - 1);
      if (q.has('layer')) S.layer = +q.get('layer');
      if (q.has('head')) S.head = +q.get('head');
      if (q.has('token')) S.token = +q.get('token');
      if (q.has('section')) S.section = q.get('section');
      if (q.has('weights')) S.weights.key = q.get('weights');
      const v = q.get('view');
      setView(['overview', 'state', 'loop', 'weights', 'about'].includes(v) ? v : 'overview');
    });
  }
  init();
})();
