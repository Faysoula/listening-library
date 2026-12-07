// Listening gallery. Records and audio paths come from records.js (made in Colab by cell 7.1).
// Spectrograms are computed here in the browser from the same MP3s, so nothing extra has to be exported.
const VERSIONS = [
  { key: 'original', name: 'Original', hint: 'as found',
    about: 'The unrestored 30-second excerpt of the record.' },
  { key: 'aalto', name: 'Aalto', hint: 'existing model',
    about: 'The published restoration model for historical recordings (Moliner and Välimäki, 2022), trained on Western classical music. The strongest existing method.' },
  { key: 'm1', name: 'Model 1', hint: 'U-Net',
    about: 'Our U-Net, trained from scratch on Arabic music with real record noise. It can only turn sound down, so it cannot move a note.' },
  { key: 'm2', name: 'Model 2', hint: 'phase-aware',
    about: 'Model 1 extended to also correct the phase of the sound, trained with a loss that compares spectrograms at several resolutions.' },
  { key: 'm3', name: 'Model 3', hint: 'Aalto + Arabic',
    about: "Aalto's model fine-tuned on our Arabic music and real record noise." },
  { key: 'm4', name: 'Model 4', hint: '+ real 78s',
    about: "Model 2 fine-tuned on real damaged Arabic 78s, using the noise in the records' run-in grooves as extra noise to learn from (Noisier2Noise)." },
  { key: 'm5', name: 'Model 5', hint: '+ more noise',
    about: "Model 4's recipe with about 21 times more real record noise, found automatically in quiet moments throughout the records. Trained after the listening test, so it has only been compared by measurement." },
];
const DAMAGE = { light: 'Light damage', medium: 'Medium damage', heavy: 'Heavy damage' };

/* ---------------- spectrogram engine ---------------- */
const SPEC = { N: 1024, COLS: 720, ROWS: 150, FMIN: 60, FMAX: 16000, RANGE: 72 };
const REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function makeFFT(N) {
  const levels = Math.log2(N), rev = new Uint32Array(N), cos = new Float32Array(N / 2), sin = new Float32Array(N / 2);
  for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b); rev[i] = r; }
  for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N); sin[i] = -Math.sin(2 * Math.PI * i / N); }
  return (re, im) => {   // in-place radix-2 FFT
    for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= N; size *= 2) {
      const half = size / 2, step = N / size;
      for (let i = 0; i < N; i += size) for (let j = i, k = 0; j < i + half; j++, k += step) {
        const l = j + half, tre = re[l] * cos[k] - im[l] * sin[k], tim = re[l] * sin[k] + im[l] * cos[k];
        re[l] = re[j] - tre; im[l] = im[j] - tim; re[j] += tre; im[j] += tim;
      }
    }
  };
}
const fft = makeFFT(SPEC.N);
const hann = Float32Array.from({ length: SPEC.N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / SPEC.N));
const mel = f => 2595 * Math.log10(1 + f / 700), imel = m => 700 * (10 ** (m / 2595) - 1);

function spectrogram(x, sr) {
  const { N, COLS, ROWS, FMIN, FMAX } = SPEC, out = new Float32Array(ROWS * COLS);
  const re = new Float32Array(N), im = new Float32Array(N), pow = new Float32Array(N / 2);
  const lo = new Uint16Array(ROWS), hi = new Uint16Array(ROWS);      // FFT bins feeding each row (row 0 = highest pitch)
  for (let r = 0; r < ROWS; r++) {
    const a = imel(mel(FMIN) + (mel(FMAX) - mel(FMIN)) * (ROWS - 1 - r) / ROWS), b = imel(mel(FMIN) + (mel(FMAX) - mel(FMIN)) * (ROWS - r) / ROWS);
    lo[r] = Math.min(N / 2 - 1, Math.floor(a / sr * N)); hi[r] = Math.max(lo[r] + 1, Math.min(N / 2, Math.ceil(b / sr * N)));
  }
  const span = Math.max(1, x.length - N);
  for (let c = 0; c < COLS; c++) {
    const s = Math.round(c * span / (COLS - 1));
    for (let i = 0; i < N; i++) { re[i] = (x[s + i] || 0) * hann[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < N / 2; k++) pow[k] = re[k] * re[k] + im[k] * im[k];
    for (let r = 0; r < ROWS; r++) {
      let sum = 0; for (let k = lo[r]; k < hi[r]; k++) sum += pow[k];
      out[r * COLS + c] = 10 * Math.log10(sum / (hi[r] - lo[r]) + 1e-12);
    }
  }
  return out;
}

function ramp(stops) {   // 256-entry colour table from [position, '#rrggbb'] stops
  const lut = new Uint8ClampedArray(256 * 3), hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  for (let i = 0; i < 256; i++) {
    const t = i / 255; let k = 0; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1], u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0))), a = hex(c0), b = hex(c1);
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = a[j] + (b[j] - a[j]) * u;
  }
  return lut;
}
const SOUND = ramp([[0, '#17183d'], [0.32, '#432a66'], [0.58, '#b44a5e'], [0.8, '#e8b547'], [1, '#fff4d0']]);
const GONE = ramp([[0, '#17183d'], [0.45, '#7a3a63'], [0.75, '#e8b547'], [1, '#fff4d0']]);

function paint(values, lut, base) {   // values in 0..1 -> ImageData; optional dim base layer
  const { COLS, ROWS } = SPEC, img = new ImageData(COLS, ROWS), d = img.data;
  for (let i = 0; i < COLS * ROWS; i++) {
    const v = Math.max(0, Math.min(255, Math.round(values[i] * 255)));
    let r = lut[v * 3], g = lut[v * 3 + 1], b = lut[v * 3 + 2];
    if (base) { const w = Math.min(1, values[i] * 1.6), bv = Math.round(base[i] * 255) * 3;
      r = r * w + SOUND[bv] * 0.35 * (1 - w); g = g * w + SOUND[bv + 1] * 0.35 * (1 - w); b = b * w + SOUND[bv + 2] * 0.35 * (1 - w); }
    d[i * 4] = r; d[i * 4 + 1] = g; d[i * 4 + 2] = b; d[i * 4 + 3] = 255;
  }
  return img;
}
const level = (db, top) => { const out = new Float32Array(db.length);
  for (let i = 0; i < db.length; i++) out[i] = Math.max(0, Math.min(1, (db[i] - (top - SPEC.RANGE)) / SPEC.RANGE)) ** 0.85; return out; };

function blur(a) {   // 3x3 average, so the removed-noise picture shows shapes rather than speckle
  const { COLS, ROWS } = SPEC, out = new Float32Array(a.length);
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    let s = 0, n = 0;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      const rr = r + dr, cc = c + dc; if (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLS) { s += a[rr * COLS + cc]; n++; }
    }
    out[r * COLS + c] = s / n;
  }
  return out;
}

let decoder = null;
async function decode(url) {
  if (!decoder) decoder = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 44100, 44100);
  const buf = await (await fetch(url)).arrayBuffer();
  const audio = await new Promise((ok, fail) => { const p = decoder.decodeAudioData(buf, ok, fail); if (p && p.then) p.then(ok, fail); });
  return { x: audio.getChannelData(0), sr: audio.sampleRate };
}

/* ---------------- one record ---------------- */
const fmt = s => { s = Math.max(0, Math.floor(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const MINI = `<svg viewBox="0 0 52 52" aria-hidden="true">
  <g class="mini-disc"><circle cx="26" cy="26" r="25" fill="#22202e"/><circle cx="26" cy="26" r="20" fill="none" stroke="#3b3952" stroke-width="1"/>
  <circle cx="26" cy="26" r="15" fill="none" stroke="#3b3952" stroke-width="1"/><circle cx="26" cy="26" r="11" fill="#e8b547"/>
  <path d="M26 15 A11 11 0 0 1 37 26" fill="none" stroke="#b44a5e" stroke-width="2"/></g>
  <path class="icon-play" d="M22.5 20.5 L31.5 26 L22.5 31.5 Z" fill="#1f2050"/>
  <g class="icon-pause" fill="#1f2050"><rect x="21.5" y="20.5" width="3.2" height="11" rx="1"/><rect x="27.3" y="20.5" width="3.2" height="11" rx="1"/></g></svg>`;

let current = null;
const setHeroSpin = () => document.body.classList.toggle('is-spinning', !!(current && current.playing));

class RecordCard {
  constructor(rec) {
    this.rec = rec;
    this.versions = VERSIONS.filter(v => rec.audio && rec.audio[v.key]);
    this.key = this.versions[0].key;
    this.view = 'sound';
    this.audios = null; this.playing = false; this.duration = rec.seconds || 30;
    this.specs = {}; this.pending = {}; this.top = null; this.front = 0; this.failed = false;
    this.root = this.render();
  }

  render() {
    const r = this.rec, card = document.createElement('article');
    card.className = 'record'; card.dataset.damage = r.damage;
    const sub = [r.title, r.year].filter(Boolean).map(t => `<span>${esc(t)}</span>`).join('');
    const link = r.archive ? `<a href="${esc(r.archive)}" target="_blank" rel="noopener">Full side on the Internet Archive</a>` : '';
    card.innerHTML = `
      <div class="record-head">
        <div><h3>${esc(r.artist || r.id)}</h3><p class="record-sub">${sub}${link}</p></div>
        <span class="badge"><span class="dot ${esc(r.damage)}"></span>${DAMAGE[r.damage] || esc(r.damage)}</span>
      </div>
      <div class="spec" tabindex="0" role="slider" aria-label="Position in the recording" aria-valuemin="0" aria-valuemax="${Math.round(this.duration)}" aria-valuenow="0">
        <canvas class="fade on" width="${SPEC.COLS}" height="${SPEC.ROWS}"></canvas>
        <canvas class="fade" width="${SPEC.COLS}" height="${SPEC.ROWS}"></canvas>
        <span class="spec-axis top">high</span><span class="spec-axis bottom">low</span>
        <span class="spec-tag"></span>
        <div class="playhead"></div>
        <div class="spec-msg">Drawing the picture…</div>
      </div>
      <div class="controls">
        <button type="button" class="play" aria-label="Play">${MINI}</button>
        <span class="time">0:00 / ${fmt(this.duration)}</span>
        <div class="view" role="group" aria-label="Picture shows">
          <button type="button" data-view="sound" aria-pressed="true">The sound</button>
          <button type="button" data-view="removed" aria-pressed="false">What it removed</button>
        </div>
      </div>
      <div class="versions" role="radiogroup" aria-label="Version"></div>`;
    const box = card.querySelector('.versions');
    for (const v of this.versions) {
      const n = r.noise_db && r.noise_db[v.key];
      const db = n != null ? `${n > 0 ? '+' : '−'}${Math.abs(n).toFixed(1)} dB` : 'n/a';
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'v'; b.dataset.key = v.key; b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', String(v.key === this.key));
      b.innerHTML = `<span class="v-name">${v.name}</span><span class="v-hint">${v.hint}</span><span class="v-db">${db}</span>`;
      b.addEventListener('click', () => this.select(v.key));
      box.appendChild(b);
    }
    this.canvases = [...card.querySelectorAll('canvas')];
    this.specEl = card.querySelector('.spec'); this.msg = card.querySelector('.spec-msg'); this.tag = card.querySelector('.spec-tag');
    this.head = card.querySelector('.playhead'); this.time = card.querySelector('.time'); this.playBtn = card.querySelector('.play');
    this.playBtn.addEventListener('click', () => this.toggle());
    card.querySelectorAll('.view button').forEach(b => b.addEventListener('click', () => this.setView(b.dataset.view)));
    this.specEl.addEventListener('click', e => { const box = this.specEl.getBoundingClientRect(); this.seekTo((e.clientX - box.left) / box.width * this.duration); });
    this.specEl.addEventListener('keydown', e => {
      const now = this.audio ? this.audio.currentTime : 0;
      if (e.key === 'ArrowRight') { this.seekTo(Math.min(this.duration, now + 2)); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { this.seekTo(Math.max(0, now - 2)); e.preventDefault(); }
      if (e.key === ' ' || e.key === 'Enter') { this.toggle(); e.preventDefault(); }
    });
    this.updateTag();
    return card;
  }

  /* pictures */
  async spec(key) {
    if (this.specs[key]) return this.specs[key];
    if (!this.pending[key]) this.pending[key] = decode(this.rec.audio[key]).then(({ x, sr }) => (this.specs[key] = spectrogram(x, sr)));
    return this.pending[key];
  }
  async showPicture() {
    const key = this.key, view = this.view;
    try {
      const orig = await this.spec('original');
      if (this.top == null) { let m = -Infinity; for (const v of orig) if (v > m) m = v; this.top = m; }
      if (view === 'removed' && key === 'original') { this.msg.textContent = 'Pick a model below to see what it took out.'; this.draw(null); return; }
      const cur = key === 'original' ? orig : await this.spec(key);
      if (key !== this.key || view !== this.view) return;          // the user moved on while this was loading
      let img;
      if (view === 'sound') img = paint(level(cur, this.top), SOUND);
      else {
        const o = blur(orig), c = blur(cur), gone = new Float32Array(cur.length), floor = this.top - SPEC.RANGE;
        for (let i = 0; i < cur.length; i++) gone[i] = o[i] < floor ? 0 : Math.max(0, Math.min(1, (o[i] - c[i] - 1.5) / 15));
        img = paint(gone, GONE, level(orig, this.top));
      }
      this.msg.textContent = ''; this.draw(img);
    } catch (e) {
      this.failed = true;
      this.msg.textContent = location.protocol === 'file:' ? 'The pictures appear when this page is opened from its web address.' : 'This picture could not be drawn.';
    }
  }
  draw(img) {
    const next = this.canvases[1 - this.front], cur = this.canvases[this.front];
    if (img) next.getContext('2d').putImageData(img, 0, 0); else next.getContext('2d').clearRect(0, 0, SPEC.COLS, SPEC.ROWS);
    next.classList.add('on'); cur.classList.remove('on'); this.front = 1 - this.front;
  }
  warmUp() { for (const v of this.versions) this.spec(v.key).catch(() => {}); }     // decode every version so switching is instant
  updateTag() {
    const v = VERSIONS.find(x => x.key === this.key);
    this.tag.textContent = this.view === 'removed' ? (this.key === 'original' ? 'What it removed' : `Removed by ${v.name}`) : v.name;
  }
  setView(view) {
    if (view === this.view) return;
    this.view = view;
    this.root.querySelectorAll('.view button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    this.updateTag(); this.showPicture();
  }

  /* sound */
  load() {
    if (this.audios) return;
    this.audios = {};
    for (const v of this.versions) {
      const a = new Audio(); a.preload = 'auto'; a.src = this.rec.audio[v.key];
      a.addEventListener('timeupdate', () => { if (v.key === this.key) this.showTime(); });
      a.addEventListener('loadedmetadata', () => { if (v.key === this.key && a.duration) { this.duration = a.duration; this.showTime(); } });
      a.addEventListener('ended', () => { if (v.key === this.key) { this.setPlaying(false); this.seekTo(0); } });
      this.audios[v.key] = a;
    }
    this.warmUp();
  }
  get audio() { return this.audios && this.audios[this.key]; }
  setTime(a, t) {
    if (a.readyState >= 1) { try { a.currentTime = t; } catch (e) {} }
    else a.addEventListener('loadedmetadata', () => { try { a.currentTime = t; } catch (e) {} }, { once: true });
  }
  toggle() { this.playing ? this.pause() : this.play(); }
  play() {
    this.load();
    if (current && current !== this) current.pause();
    current = this; this.root.classList.add('is-started');
    const p = this.audio.play(); if (p && p.catch) p.catch(() => this.setPlaying(false));
    this.setPlaying(true);
  }
  pause() { if (this.audio) this.audio.pause(); this.setPlaying(false); }
  select(key) {
    if (key === this.key) return;
    const t = this.audio ? this.audio.currentTime : 0, wasPlaying = this.playing;
    if (this.audio) this.audio.pause();
    this.key = key;
    this.root.querySelectorAll('.v').forEach(b => b.setAttribute('aria-checked', String(b.dataset.key === key)));
    this.load(); this.setTime(this.audio, t);
    if (wasPlaying) this.play();
    this.updateTag(); this.showPicture();
  }
  seekTo(t) {
    this.load(); this.root.classList.add('is-started');
    this.setTime(this.audio, t); this.showTime(t);
  }
  showTime(t) {
    const now = t != null ? t : (this.audio ? this.audio.currentTime : 0);
    this.head.style.left = `${Math.min(100, 100 * now / (this.duration || 1))}%`;
    this.time.textContent = `${fmt(now)} / ${fmt(this.duration)}`;
    this.specEl.setAttribute('aria-valuenow', String(Math.round(now)));
  }
  setPlaying(on) {
    this.playing = on;
    this.root.classList.toggle('is-playing', on);
    this.playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    setHeroSpin();
  }
}

/* ---------------- page ---------------- */
function init() {
  const legend = document.getElementById('legend');
  for (const v of VERSIONS) legend.insertAdjacentHTML('beforeend', `<dt>${v.name}, ${v.hint}</dt><dd>${v.about}</dd>`);

  const box = document.getElementById('records'), data = window.GALLERY;
  if (!data || !Array.isArray(data.records) || !data.records.length) {
    box.innerHTML = '<p class="empty">No records yet. Put <code>records.js</code> and the <code>audio1</code> to <code>audio4</code> folders next to this page.</p>';
    return;
  }
  const cards = data.records.map(r => new RecordCard(r));
  cards.forEach(c => box.appendChild(c.root));

  // draw each record's picture when it comes into view (one at a time, so the page stays responsive)
  const queue = []; let busy = false;
  const pump = async () => { if (busy) return; busy = true; while (queue.length) { const c = queue.shift(); if (!c.root.hidden) await c.showPicture(); } busy = false; };
  const seen = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) { seen.unobserve(e.target); queue.push(cards.find(c => c.root === e.target)); pump(); }
  }), { rootMargin: '300px 0px' });
  cards.forEach(c => seen.observe(c.root));

  const count = document.getElementById('count'), filters = document.querySelectorAll('.filter');
  const apply = f => {
    let n = 0;
    for (const c of cards) { const show = f === 'all' || c.rec.damage === f; c.root.hidden = !show; if (show) n++; else if (c.playing) c.pause(); }
    count.textContent = `${n} record${n === 1 ? '' : 's'}`;
    filters.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === f)));
  };
  filters.forEach(b => b.addEventListener('click', () => apply(b.dataset.filter)));
  apply('all');

  const toggle = document.getElementById('show-db'), help = document.getElementById('db-help');
  toggle.addEventListener('change', () => { document.body.classList.toggle('show-db', toggle.checked); help.hidden = !toggle.checked; });
}

init();
