// Listening gallery. The records and audio file paths come from records.js (made in Colab by cell 7.1).
// To add or rename a version, edit VERSIONS: each key must match a key in records.js.
const VERSIONS = [
  { key: 'original', name: 'Original', hint: 'unrestored',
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
    about: 'Model 2 fine-tuned on real damaged Arabic 78s (Noisier2Noise), using the noise in the records\' run-in grooves.' },
  { key: 'm5', name: 'Model 5', hint: '+ more noise',
    about: 'Model 4\'s recipe with about 21 times more real record noise, found in quiet passages throughout the records. Trained after the listening test, so it has only been compared by measurement.' },
];
const DAMAGE = { light: 'Light damage', medium: 'Medium damage', heavy: 'Heavy damage' };

const ICONS = '<svg class="icon-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg>' +
              '<svg class="icon-pause" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/></svg>';

const fmt = s => { s = Math.max(0, Math.floor(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

let current = null;   // the card that is playing (only one at a time)

class RecordCard {
  constructor(rec) {
    this.rec = rec;
    this.versions = VERSIONS.filter(v => rec.audio && rec.audio[v.key]);
    this.key = this.versions[0] ? this.versions[0].key : null;
    this.audios = null;
    this.playing = false;
    this.duration = rec.seconds || 30;
    this.root = this.render();
  }

  render() {
    const r = this.rec;
    const card = el('article', 'record');
    card.dataset.damage = r.damage;
    const sub = [r.title, r.year].filter(Boolean).map(esc).join(' · ');
    const link = r.archive ? `<a href="${esc(r.archive)}" target="_blank" rel="noopener">Internet Archive</a>` : '';
    card.innerHTML = `
      <div class="record-head">
        <div>
          <h3>${esc(r.artist || r.id)}</h3>
          <p class="record-sub">${[sub, link].filter(Boolean).join(' · ')}</p>
        </div>
        <span class="badge ${esc(r.damage)}">${DAMAGE[r.damage] || esc(r.damage)}</span>
      </div>
      <div class="player">
        <button type="button" class="play" aria-label="Play">${ICONS}</button>
        <input class="seek" type="range" min="0" max="${this.duration}" step="0.01" value="0" aria-label="Position">
        <span class="time">0:00 / ${fmt(this.duration)}</span>
      </div>
      <div class="versions" role="radiogroup" aria-label="Version"></div>`;
    const box = card.querySelector('.versions');
    for (const v of this.versions) {
      const db = r.noise_db && r.noise_db[v.key] != null ? `${r.noise_db[v.key] > 0 ? '+' : '−'}${Math.abs(r.noise_db[v.key]).toFixed(1)} dB` : '—';
      const b = el('button', 'v', `<span class="v-name">${v.name}</span><span class="v-hint">${v.hint}</span><span class="v-db">${db}</span>`);
      b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.key = v.key;
      b.setAttribute('aria-checked', String(v.key === this.key));
      b.addEventListener('click', () => this.select(v.key));
      box.appendChild(b);
    }
    this.playBtn = card.querySelector('.play');
    this.seek = card.querySelector('.seek');
    this.time = card.querySelector('.time');
    this.playBtn.addEventListener('click', () => this.toggle());
    this.seek.addEventListener('input', () => this.seekTo(parseFloat(this.seek.value)));
    return card;
  }

  load() {
    if (this.audios) return;
    this.audios = {};
    this.root.classList.add('loading');
    for (const v of this.versions) {
      const a = new Audio();
      a.preload = 'auto';
      a.src = this.rec.audio[v.key];
      a.addEventListener('timeupdate', () => { if (v.key === this.key) this.showTime(); });
      a.addEventListener('loadedmetadata', () => {
        if (v.key === this.key) { this.duration = a.duration || this.duration; this.seek.max = this.duration; this.showTime(); }
      });
      a.addEventListener('canplay', () => { if (v.key === this.key) this.root.classList.remove('loading'); });
      a.addEventListener('ended', () => { if (v.key === this.key) { this.setPlaying(false); this.seekTo(0); } });
      this.audios[v.key] = a;
    }
  }

  get audio() { return this.audios && this.audios[this.key]; }

  setTime(a, t) {
    if (a.readyState >= 1) { try { a.currentTime = t; } catch (e) { /* not seekable yet */ } }
    else a.addEventListener('loadedmetadata', () => { try { a.currentTime = t; } catch (e) {} }, { once: true });
  }

  toggle() { this.playing ? this.pause() : this.play(); }

  play() {
    this.load();
    if (current && current !== this) current.pause();
    current = this;
    const p = this.audio.play();
    if (p && p.catch) p.catch(() => this.setPlaying(false));
    this.setPlaying(true);
  }

  pause() {
    if (this.audio) this.audio.pause();
    this.setPlaying(false);
  }

  select(key) {
    if (key === this.key) return;
    const t = this.audio ? this.audio.currentTime : parseFloat(this.seek.value) || 0;
    const wasPlaying = this.playing;
    if (this.audio) this.audio.pause();
    this.key = key;
    this.root.querySelectorAll('.v').forEach(b => b.setAttribute('aria-checked', String(b.dataset.key === key)));
    this.load();
    this.setTime(this.audio, t);
    if (wasPlaying) this.play();
  }

  seekTo(t) {
    if (this.audio) this.setTime(this.audio, t);
    this.seek.value = t;
    this.showTime(t);
  }

  showTime(t) {
    const now = t != null ? t : (this.audio ? this.audio.currentTime : 0);
    this.seek.value = now;
    this.seek.style.setProperty('--pos', `${(100 * now / (this.duration || 1)).toFixed(2)}%`);
    this.time.textContent = `${fmt(now)} / ${fmt(this.duration)}`;
  }

  setPlaying(on) {
    this.playing = on;
    this.root.classList.toggle('is-playing', on);
    this.root.classList.toggle('is-active', on);
    this.playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
  }
}

function init() {
  const legend = document.getElementById('legend');
  for (const v of VERSIONS) legend.insertAdjacentHTML('beforeend', `<dt>${v.name} · ${v.hint}</dt><dd>${v.about}</dd>`);

  const box = document.getElementById('records');
  const data = window.GALLERY;
  if (!data || !Array.isArray(data.records) || !data.records.length) {
    box.innerHTML = '<p class="empty">No records yet. Add <code>records.js</code> and the <code>audio</code> folders from <code>gallery_audio.zip</code> next to this page.</p>';
    return;
  }
  const cards = data.records.map(r => new RecordCard(r));
  cards.forEach(c => box.appendChild(c.root));

  const count = document.getElementById('count');
  const filters = document.querySelectorAll('.filter');
  const apply = f => {
    let n = 0;
    for (const c of cards) {
      const show = f === 'all' || c.rec.damage === f;
      c.root.hidden = !show;
      if (show) n++; else if (c.playing) c.pause();
    }
    count.textContent = `${n} record${n === 1 ? '' : 's'}`;
    filters.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === f)));
  };
  filters.forEach(b => b.addEventListener('click', () => apply(b.dataset.filter)));
  apply('all');

  const toggle = document.getElementById('show-db');
  const help = document.getElementById('db-help');
  toggle.addEventListener('change', () => { document.body.classList.toggle('show-db', toggle.checked); help.hidden = !toggle.checked; });
}

init();
