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
  { key: 'gen', name: 'Generative restoration', hint: 'Model 5 + BABE-2 · first 12 s',
    about: "A pilot on the 16 heavily damaged records only. Model 5's output is passed through BABE-2 (Moliner et al., 2024), a diffusion model pretrained on Western singing voice that rebuilds the high frequencies 78s lost. Unlike the models above it adds sound instead of only removing it, so the result is a reconstruction, not the original performance. Only the first 12 seconds were restored, because it is slow (about 100 GPU-seconds per second of audio). It was not part of the listening test." },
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
const ADDED = ramp([[0, '#17183d'], [0.45, '#1f5f6b'], [0.75, '#5fd3c4'], [1, '#e9fff9']]);   // sound the generative version added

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

const padTo = (x, n) => { if (x.length >= n) return x; const y = new Float32Array(n); y.set(x); return y; };   // silence after a shorter clip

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
    this.specs = {}; this.waves = {}; this.pending = {}; this.top = null; this.front = 0; this.failed = false;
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
        <button type="button" class="how" hidden><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M6.4 5 L11 8 L6.4 11 Z" fill="currentColor"/></svg><span class="how-text"></span></button>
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
      b.type = 'button'; b.className = v.key === 'gen' ? 'v gen' : 'v'; b.dataset.key = v.key; b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', String(v.key === this.key));
      b.innerHTML = `<span class="v-name">${v.name}</span><span class="v-hint">${v.hint}</span><span class="v-db">${db}</span>`;
      b.addEventListener('click', () => this.select(v.key));
      box.appendChild(b);
    }
    this.canvases = [...card.querySelectorAll('canvas')];
    this.specEl = card.querySelector('.spec'); this.msg = card.querySelector('.spec-msg'); this.tag = card.querySelector('.spec-tag');
    this.head = card.querySelector('.playhead'); this.time = card.querySelector('.time'); this.playBtn = card.querySelector('.play');
    this.playBtn.addEventListener('click', () => this.toggle());
    this.howBtn = card.querySelector('.how');
    this.howBtn.addEventListener('click', () => Walk.open(this, this.howBtn));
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
    if (!this.pending[key]) this.pending[key] = decode(this.rec.audio[key]).then(({ x, sr }) => { x = padTo(x, key === 'gen' ? Math.round((this.rec.seconds || 30) * sr) : 0); this.waves[key] = x; return (this.specs[key] = spectrogram(x, sr)); });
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
      else if (key === 'gen') {          // what it added: louder than Model 5 (whose output it started from)
        const base = await this.spec('m5');
        if (key !== this.key || view !== this.view) return;
        const m = blur(base), c = blur(cur), added = new Float32Array(cur.length), floor = this.top - SPEC.RANGE;
        for (let i = 0; i < cur.length; i++) added[i] = c[i] < floor ? 0 : Math.max(0, Math.min(1, (c[i] - m[i] - 1.5) / 15));
        img = paint(added, ADDED, level(base, this.top));
      } else {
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
    this.howBtn.hidden = this.key === 'original' || this.key === 'gen';
    this.howBtn.querySelector('.how-text').textContent = `See ${v.name} at work`;
    this.tag.textContent = this.view === 'removed' ? (this.key === 'original' ? 'What it removed' : this.key === 'gen' ? 'Added by BABE-2' : `Removed by ${v.name}`) : v.name;
    this.specEl.closest('.record').querySelector('[data-view="removed"]').textContent = this.key === 'gen' ? 'What it added' : 'What it removed';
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
      a.addEventListener('loadedmetadata', () => { if (v.key === this.key && a.duration && v.key !== 'gen') { this.duration = a.duration; this.showTime(); } });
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
    this.load(); this.setTime(this.audio, key === 'gen' && t >= (this.rec.gen_seconds || 12) ? 0 : t);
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

/* ---------------- "See it at work": six animated steps on this record's real data ---------------- */
const MASKLUT = ramp([[0, '#121334'], [0.55, '#6d5a8e'], [1, '#fff4d0']]);
const OURS = { m1: 'U-Net', m2: 'U-Net', m4: 'U-Net', m5: 'U-Net', aalto: 'Aalto', m3: 'Aalto' };
const STEPS = [   // secs = how long the animation takes; nothing moves on until you press Next
  { title: 'The record', sub: 'sound wave', secs: 6 },
  { title: 'A picture', sub: 'spectrogram', secs: 9 },
  { title: 'The network', sub: 'looks at it', secs: 8 },
  { title: 'A mask', sub: 'keep or turn down', secs: 6 },
  { title: 'Apply it', sub: 'mask × picture', secs: 9 },
  { title: 'Back to sound', sub: 'cleaned record', secs: 3 },
];
const SCRUB = { 1: 'Drag to compare the wave and the picture', 4: 'Drag to compare original and cleaned' };
function captions(name, kind) {
  const net = kind === 'Aalto'
    ? `${name} runs two U-Nets in a row: the first does most of the cleaning, the second polishes the result. Each one squeezes the picture down to work out what is music and what is noise, then builds it back up to full size.`
    : `${name}'s U-Net squeezes the picture down to work out what is music and what is noise, then builds it back up to full size. The dashed links carry fine detail across, so nothing gets blurred.`;
  return [
    'This is the record as found: 30 seconds of sound wave, with the hiss and crackle mixed right into the music.',
    'The wave is cut into thousands of short slices. Each slice becomes a column of colour, low pitches at the bottom and high ones at the top. The hiss is the haze along the top.',
    net,
    `This is ${name}'s mask for this record, worked out from the sound before and after. Bright means keep, dark means turn down. Look for the bright lines of the music and the darker haze where the hiss was.`,
    'Multiplying the picture by the mask: as it passes, the haze of hiss fades and the music stays.',
    `The clean picture is turned back into a sound wave, and the music has switched to ${name}'s version from the same moment. Use the switch to flip back to the original and compare.`,
  ];
}

function toCanvas(img) { const c = document.createElement('canvas'); c.width = img.width; c.height = img.height; c.getContext('2d').putImageData(img, 0, 0); return c; }
function effectiveMask(o, v, top) {   // how much of each spot the model kept, read off from before and after
  const ob = blur(o), vb = blur(v), n = ob.length, ratio = new Float32Array(n), loud = [];
  for (let i = 0; i < n; i++) { ratio[i] = 10 ** ((vb[i] - ob[i]) / 20); if (ob[i] > top - 12) loud.push(ratio[i]); }
  loud.sort((a, b) => a - b);
  const g = loud.length ? loud[Math.floor(loud.length / 2)] : 1;    // the music level, so loud music reads as "keep"
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = ob[i] < top - SPEC.RANGE ? 0 : Math.max(0, Math.min(1, ratio[i] / g));
  return out;
}
const Walk = {
  el: null, card: null, key: null, step: 0, t0: 0, raf: 0, data: null, audio: null, trigger: null,

  setup() {
    this.el = document.getElementById('walk');
    if (!this.el) return;
    this.canvas = document.getElementById('walk-canvas'); this.ctx = this.canvas.getContext('2d');
    this.wait = document.getElementById('walk-wait'); this.cap = document.getElementById('walk-caption');
    this.replayBtn = document.getElementById('walk-play'); this.nextBtn = document.getElementById('walk-next');
    this.ab = document.getElementById('walk-ab');
    const list = document.getElementById('walk-steps');
    STEPS.forEach((s, i) => {
      const li = document.createElement('li');
      li.innerHTML = `<button type="button" class="walk-step"><b>${s.title}</b><span>${s.sub}</span></button>`;
      li.firstChild.addEventListener('click', () => this.go(i));
      list.appendChild(li);
    });
    this.stepEls = [...list.querySelectorAll('.walk-step')];
    document.getElementById('walk-close').addEventListener('click', () => this.close());
    document.getElementById('walk-back').addEventListener('click', () => this.go(Math.max(0, this.step - 1)));
    this.nextBtn.addEventListener('click', () => this.go(Math.min(STEPS.length - 1, this.step + 1)));
    this.replayBtn.addEventListener('click', () => this.go(this.step));
    this.ab.querySelectorAll('button').forEach(b => b.addEventListener('click', () => this.hear(b.dataset.ab)));
    this.scrub = document.getElementById('walk-scrub'); this.slider = document.getElementById('walk-slider');
    this.slider.addEventListener('input', () => { this.manual = this.slider.value / 1000; });
    const box = this.canvas.parentElement; let dragging = false;
    const at = e => { const r = box.getBoundingClientRect(), pad = 18; return Math.max(0, Math.min(1, (e.clientX - r.left - pad) / (r.width - 2 * pad))); };
    box.addEventListener('pointerdown', e => { if (this.scrub.hidden) return; dragging = true; box.setPointerCapture(e.pointerId); this.setManual(at(e)); });
    box.addEventListener('pointermove', e => { if (dragging) this.setManual(at(e)); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
    this.el.addEventListener('click', e => { if (e.target === this.el) this.close(); });
    document.addEventListener('keydown', e => {
      if (this.el.hidden) return;
      if (e.key === 'Escape') this.close();
      else if (e.target === this.slider) return;                     // arrows move the slider when it has focus
      else if (e.key === 'ArrowRight') this.go(Math.min(STEPS.length - 1, this.step + 1));
      else if (e.key === 'ArrowLeft') this.go(Math.max(0, this.step - 1));
    });
    window.addEventListener('resize', () => { if (!this.el.hidden) this.fit(); });
  },

  async open(card, trigger) {
    if (current) current.pause();
    this.card = card; this.key = card.key; this.trigger = trigger;
    const v = VERSIONS.find(x => x.key === this.key), kind = OURS[this.key] || 'U-Net';
    this.caps = captions(v.name, kind); this.kind = kind; this.name = v.name;
    document.getElementById('walk-title').textContent = `How ${v.name} cleans this record`;
    document.getElementById('walk-record').textContent = [card.rec.artist, card.rec.title].filter(Boolean).join(', ');
    document.getElementById('walk-ab-rest').textContent = v.name;
    this.el.hidden = false; document.body.classList.add('walk-open');
    document.getElementById('walk-close').focus();
    this.stopAudio();
    this.orig = new Audio(card.rec.audio.original); this.rest = new Audio(card.rec.audio[this.key]);
    this.orig.preload = this.rest.preload = 'auto'; this.orig.loop = this.rest.loop = true;   // loops, so it never runs out
    this.audio = this.orig; this.orig.play().catch(() => {});                                    // start the music inside the click
    this.data = null; this.wait.hidden = false; this.wait.textContent = 'Getting the record ready…';
    this.step = 0; this.markSteps(); this.cap.textContent = this.caps[0]; this.ab.hidden = true;
    this.fit();
    try {
      const [so, sv] = await Promise.all([card.spec('original'), card.spec(this.key)]);
      if (card.top == null) { let m = -Infinity; for (const x of so) if (x > m) m = x; card.top = m; }
      const top = card.top, wo = card.waves.original, wv = card.waves[this.key];
      this.data = {
        wo, wv, so: toCanvas(paint(level(so, top), SOUND)), sv: toCanvas(paint(level(sv, top), SOUND)),
        mask: toCanvas(paint(effectiveMask(so, sv, top), MASKLUT)), env: {},
      };
      this.wait.hidden = true;
      if (!this.el.hidden) this.go(0);
    } catch (e) {
      this.wait.textContent = location.protocol === 'file:' ? 'This works when the page is opened from its web address.' : 'This record could not be loaded.';
    }
  },

  close() {
    cancelAnimationFrame(this.raf); this.stopAudio();
    this.el.hidden = true; document.body.classList.remove('walk-open');
    if (this.trigger) this.trigger.focus();
  },
  stopAudio() { for (const a of [this.orig, this.rest]) if (a) a.pause(); this.audio = null; },

  playFrom(a, t) {   // play one version from time t
    for (const x of [this.orig, this.rest]) if (x !== a) x.pause();
    this.audio = a;
    const go = () => { try { a.currentTime = t; } catch (e) {} a.play().catch(() => {}); };
    if (a.readyState >= 1) go(); else a.addEventListener('loadedmetadata', go, { once: true });
  },
  hear(which) {   // last step: switch between the original and the cleaned version at the same moment
    const a = which === 'orig' ? this.orig : this.rest, other = which === 'orig' ? this.rest : this.orig;
    const t = this.audio ? this.audio.currentTime : 0;
    this.ab.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.ab === which)));
    other.pause(); this.playFrom(a, t);
  },

  setManual(v) { this.manual = v; this.slider.value = Math.round(v * 1000); },

  go(i) {
    if (!this.data) return;
    this.step = i; this.t0 = performance.now(); this.done = false; this.manual = null;
    this.scrub.hidden = true; this.canvas.parentElement.classList.remove('draggable');
    this.markSteps(); this.cap.textContent = this.caps[i];
    this.nextBtn.classList.remove('main'); this.nextBtn.disabled = i === STEPS.length - 1;
    this.ab.hidden = i !== STEPS.length - 1;
    if (i === STEPS.length - 1) this.hear('rest');            // the music turns into the cleaned version at the end
    else if (this.audio !== this.orig || this.orig.paused) this.hear('orig');   // otherwise the original keeps playing
    this.loop();
  },

  markSteps() { this.stepEls.forEach((b, k) => { b.classList.toggle('done', k < this.step); b.classList.toggle('on', k === this.step);
    b.setAttribute('aria-current', k === this.step ? 'step' : 'false'); }); },

  fit() {
    const r = this.canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(r.width * d); this.canvas.height = Math.round(r.height * d);
    this.W = r.width; this.H = r.height; this.ctx.setTransform(d, 0, 0, d, 0, 0);
    if (this.data) this.data.env = {};
    this.draw();
  },

  loop() {
    cancelAnimationFrame(this.raf);
    const tick = () => {
      if (this.el.hidden) return;
      this.draw();
      if (!this.done && this.progress() >= 1) {
        this.done = true;
        if (this.step < STEPS.length - 1) this.nextBtn.classList.add('main');                // ready for the next step
        if (SCRUB[this.step]) {                                                               // now you can drag back and forth
          document.getElementById('walk-scrub-label').textContent = SCRUB[this.step];
          this.slider.value = 1000; this.scrub.hidden = false; this.canvas.parentElement.classList.add('draggable');
        }
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  },

  progress() { return REDUCED ? 1 : Math.min(1, (performance.now() - this.t0) / 1000 / STEPS[this.step].secs); },
  ease(p) { return p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2; },

  envelope(x, w) {   // min and max of the wave for each pixel column
    const key = (x === this.data.wo ? 'o' : 'v') + w;
    if (this.data.env[key]) return this.data.env[key];
    const lo = new Float32Array(w), hi = new Float32Array(w), per = x.length / w;
    for (let i = 0; i < w; i++) { let a = 1, b = -1; for (let k = Math.floor(i * per), e = Math.floor((i + 1) * per); k < e; k++) { const s = x[k]; if (s < a) a = s; if (s > b) b = s; } lo[i] = a; hi[i] = b; }
    return (this.data.env[key] = { lo, hi });
  },
  wave(x, rx, ry, rw, rh, color, upTo = 1, alpha = 1) {
    const c = this.ctx, n = Math.max(1, Math.floor(rw)), { lo, hi } = this.envelope(x, n);
    let peak = 1e-6; for (let i = 0; i < n; i++) peak = Math.max(peak, -lo[i], hi[i]);
    c.save(); c.globalAlpha = alpha; c.fillStyle = color;
    const mid = ry + rh / 2, k = rh / 2 / peak;
    for (let i = 0; i < Math.floor(n * upTo); i++) c.fillRect(rx + i, mid - hi[i] * k, 1, Math.max(1, (hi[i] - lo[i]) * k));
    c.restore();
  },
  image(img, rx, ry, rw, rh, clipW = rw, alpha = 1) {
    const c = this.ctx; c.save(); c.globalAlpha = alpha; c.beginPath(); c.rect(rx, ry, clipW, rh); c.clip();
    c.imageSmoothingEnabled = true; c.drawImage(img, rx, ry, rw, rh); c.restore();
  },
  label(text, x, y, align = 'left', color = '#a9a6d2', pill = false) {
    const c = this.ctx; c.save(); c.font = '500 12px Rubik, system-ui, sans-serif'; c.textAlign = align;
    if (pill) {   // dark backing so the label stays readable on top of a picture or wave
      const w = c.measureText(text).width + 12, left = align === 'center' ? x - w / 2 : align === 'right' ? x - w + 6 : x - 6;
      c.fillStyle = 'rgba(23, 24, 61, 0.82)'; c.beginPath(); c.roundRect ? c.roundRect(left, y - 13, w, 18, 6) : c.rect(left, y - 13, w, 18); c.fill();
    }
    c.fillStyle = color; c.fillText(text, x, y); c.restore();
  },
  line(x, y0, y1, color = '#fff4d0', w = 2) { const c = this.ctx; c.save(); c.strokeStyle = color; c.lineWidth = w; c.beginPath(); c.moveTo(x, y0); c.lineTo(x, y1); c.stroke(); c.restore(); },
  playhead(x0, w, y0, h) {   // where the music is
    if (!this.audio) return;
    const dur = this.audio.duration || (this.data.wo.length / 44100) || 30;
    this.line(x0 + w * (this.audio.currentTime % dur) / dur, y0, y0 + h, '#fff4d0', 1.5);
  },

  draw() {
    const c = this.ctx, W = this.W, H = this.H;
    if (!W) return;
    c.clearRect(0, 0, W, H);
    if (!this.data) return;
    const d = this.data, pad = 18, x0 = pad, w = W - 2 * pad, y0 = 16, h = H - 40;
    const p = this.manual != null ? this.manual : this.ease(this.progress());
    switch (this.step) {
      case 0: {   // the record: the wave draws itself
        this.wave(d.wo, x0, y0, w, h, '#e8b547', p);
        this.playhead(x0, w, y0, h);
        this.label('the original record', x0, H - 10);
        break;
      }
      case 1: {   // a picture: slices sweep into the spectrogram
        const cut = x0 + w * p;
        this.image(d.so, x0, y0, w, h, cut - x0);
        c.save(); c.beginPath(); c.rect(cut, y0, x0 + w - cut, h); c.clip(); this.wave(d.wo, x0, y0, w, h, '#e8b547', 1, 0.85); c.restore();
        if (p < 1 || this.manual != null) this.line(cut, y0, y0 + h, '#fff4d0', 2);
        this.label('high', x0 + 10, y0 + 18, 'left', '#e6e3fa', true); this.label('low', x0 + 10, y0 + h - 8, 'left', '#e6e3fa', true);
        this.label('slices of sound become columns of colour', x0, H - 10);
        break;
      }
      case 2: {   // the network: picture in, U-Net, mask out
        const thumbW = Math.max(70, w * 0.17), ih = h * 0.82, iy = y0 + (h - ih) / 2;
        this.image(d.so, x0, iy, thumbW, ih);
        const mx = x0 + w - thumbW;
        this.image(d.mask, mx, iy, thumbW, ih, thumbW, Math.max(0, (p - 0.65) / 0.35));
        c.save(); c.strokeStyle = '#4a4b7d'; c.lineWidth = 1; c.strokeRect(mx + 0.5, iy + 0.5, thumbW - 1, ih - 1); c.restore();
        const bx0 = x0 + thumbW + 22, bx1 = mx - 22, span = bx1 - bx0;
        const hs = [0.8, 0.56, 0.36, 0.2, 0.36, 0.56, 0.8], n = hs.length, slot = span / n, bw = Math.min(56, slot * 0.62), cy = y0 + h / 2;
        const xs = hs.map((_, i) => bx0 + slot * (i + 0.5));
        c.save(); c.setLineDash([4, 5]); c.lineDashOffset = REDUCED ? 0 : -performance.now() / 120; c.strokeStyle = 'rgba(232,181,71,0.75)'; c.lineWidth = 1.4;
        for (let i = 0; i < 3; i++) { const a = xs[i], b = xs[n - 1 - i], top = cy - hs[i] * h / 2 - 6; c.beginPath(); c.moveTo(a, top); c.quadraticCurveTo((a + b) / 2, top - 26 + i * 10, b, top); c.stroke(); }
        c.restore();
        const lit = Math.floor(p * (n + 0.999));      // blocks light up one by one as the picture passes through
        hs.forEach((f, i) => {
          const bh = f * h, x = xs[i] - bw / 2, y = cy - bh / 2;
          c.save(); c.fillStyle = i === 3 ? '#b44a5e' : (i < lit ? '#5a3a80' : '#3a2a5e'); c.strokeStyle = '#e8b547'; c.lineWidth = 1.5;
          c.beginPath(); c.roundRect ? c.roundRect(x, y, bw, bh, 6) : c.rect(x, y, bw, bh); c.fill(); c.stroke(); c.restore();
        });
        if (!REDUCED) {   // a few dots travelling through, slowly
          const pathX = t => x0 + thumbW + (mx - x0 - thumbW) * t;
          for (let k = 0; k < 3; k++) { const t = ((performance.now() / 5200) + k / 3) % 1; c.save(); c.fillStyle = '#fff4d0'; c.globalAlpha = 0.9 - k * 0.2;
            c.beginPath(); c.arc(pathX(t), cy, 4 - k * 0.6, 0, Math.PI * 2); c.fill(); c.restore(); }
        }
        this.label('picture in', x0 + thumbW / 2, H - 10, 'center');
        this.label(W < 560 ? (this.kind === 'Aalto' ? '2 U-Nets' : 'U-Net') : (this.kind === 'Aalto' ? 'two U-Nets in a row' : 'squeezed down, built back up'), (bx0 + bx1) / 2, H - 10, 'center');
        this.label('mask out', mx + thumbW / 2, H - 10, 'center');
        break;
      }
      case 3: {   // the mask
        this.image(d.mask, x0, y0, w, h, w * p);
        this.label('bright = keep', x0, H - 10); this.label('dark = turn down', x0 + w, H - 10, 'right');
        break;
      }
      case 4: {   // apply it: wipe from original to cleaned
        const cut = x0 + w * p;
        this.image(d.so, x0, y0, w, h);
        this.image(d.sv, x0, y0, w, h, cut - x0);
        if (p < 1 || this.manual != null) {
          const band = this.manual != null ? 0 : Math.min(60, w * 0.08);
          c.save(); c.beginPath(); c.rect(cut, y0, band, h); c.clip(); c.globalAlpha = 0.85; c.drawImage(d.mask, x0, y0, w, h); c.restore();
          this.line(cut, y0, y0 + h, '#fff4d0', 2);
        }
        this.label('cleaned', x0, H - 10); this.label(p < 1 ? 'original' : 'all cleaned', x0 + w, H - 10, 'right');
        if (this.manual != null) { this.label(this.name, x0 + 10, y0 + 18, 'left', '#e6e3fa', true); this.label('original', x0 + w - 10, y0 + 18, 'right', '#e6e3fa', true); }
        break;
      }
      case 5: {   // back to sound
        const hh = (h - 12) / 2;
        this.wave(d.wo, x0, y0, w, hh, '#b44a5e', 1, 0.8);
        this.wave(d.wv, x0, y0 + hh + 12, w, hh, '#e8b547', p);
        this.playhead(x0, w, y0, h);
        this.label('original', x0 + 10, y0 + 16, 'left', '#e6e3fa', true);
        this.label(this.name, x0 + 10, y0 + hh + 30, 'left', '#e6e3fa', true);
        break;
      }
    }
  },
};

/* ---------------- page ---------------- */
function init() {
  Walk.setup();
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
