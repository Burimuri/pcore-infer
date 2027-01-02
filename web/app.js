let history = [];
let allPresets = [];
let localModels = [];
let activeCategory = 'All';
let isBusy = false;
let isGenerating = false;
let abortCtrl = null;
let pollTimer = null;

const SETTINGS_KEY = 'pcore_settings_v33';
const MODE_KEY = 'pcore_compute_mode';
const Q_KEY = 'pcore_quality';
const CHATS_KEY = 'pcore_chats_v1';
const categories = ['All', 'Latest', 'Fast', 'Balanced', 'Large', 'Coding', 'Reasoning', 'MoE', 'Downloaded', 'Local'];

const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const setup = document.getElementById('setup');
const settingsEl = document.getElementById('settings');
const sendBtn = document.getElementById('send-btn');

let curMode = localStorage.getItem(MODE_KEY) || 'hybrid';
let curQuality = localStorage.getItem(Q_KEY) || 'balanced';
if (!['hybrid', 'gpu', 'cpu'].includes(curMode)) curMode = 'hybrid';
if (!['fast', 'balanced', 'max'].includes(curQuality)) curQuality = 'balanced';
let modeSynced = false;
let srvMode = 'cpu';

let chats = [];
let activeChatId = null;
let activeModelName = '';
let activePresetId = '';
let activeModelFile = '';
let activeThinkStart = '';
let activeThinkEnd = '';
let lastDlState = null;
let pendingChatAssignId = null;
let serverInfo = null;

// Pending attachments for the next message: {kind:'image'|'text', name, dataUrl?, thumbUrl?, text?, size}
let pendingAttachments = [];
const MAX_TEXT_FILE_BYTES = 64 * 1024;
const MAX_IMAGES_PER_MSG = 4;

function normalizeKvMode(v) {
  if (v === 'q4' || v === '1' || v === true) return 'q4';
  if (v === 'q8' || v === '0' || v === false) return 'q8';
  return 'auto';
}
function loadSettings() {
  let s = { sys: '', draft: 'auto', kv: 'auto', ctx: 0, max: 1024, temp: 0.0, topp: 0.9, autosw: false };
  try { Object.assign(s, JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}')); } catch {}
  s.kv = normalizeKvMode(s.kv);
  document.getElementById('s-sys').value = s.sys || '';
  document.getElementById('s-draft').value = s.draft || 'auto';
  document.getElementById('s-kv').value = s.kv;
  const ctxEl = document.getElementById('s-ctx');
  if (ctxEl) ctxEl.value = String(Number(s.ctx) || 0);
  document.getElementById('s-max').value = Math.max(128, Math.min(4096, Number(s.max) || 1024));
  document.getElementById('s-temp').value = Math.max(0, Math.min(1.2, Number(s.temp) || 0));
  document.getElementById('s-topp').value = Math.max(0.1, Math.min(1.0, Number(s.topp) || 0.9));
  const aw = document.getElementById('s-autosw');
  if (aw) aw.checked = !!s.autosw;
  updateRangeLabels();
  return s;
}
function getSettings() {
  const aw = document.getElementById('s-autosw');
  const ctxEl = document.getElementById('s-ctx');
  return {
    sys: document.getElementById('s-sys').value.trim(),
    draft: document.getElementById('s-draft').value,
    kv: normalizeKvMode(document.getElementById('s-kv').value),
    ctx: ctxEl ? (parseInt(ctxEl.value, 10) || 0) : 0,
    max: Math.max(128, Math.min(4096, parseInt(document.getElementById('s-max').value, 10) || 1024)),
    temp: parseFloat(document.getElementById('s-temp').value) || 0,
    topp: parseFloat(document.getElementById('s-topp').value) || 0.9,
    autosw: !!(aw && aw.checked)
  };
}
function updateRangeLabels() {
  document.getElementById('s-temp-v').textContent = (parseFloat(document.getElementById('s-temp').value) || 0).toFixed(1);
  document.getElementById('s-topp-v').textContent = (parseFloat(document.getElementById('s-topp').value) || 0.9).toFixed(2);
}
function saveSettings() {
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(getSettings())); } catch {}
}
function loadParams() {
  const s = getSettings();
  return '&kv_mode=' + encodeURIComponent(s.kv) + (s.kv === 'q4' ? '&kv_q4=1' : '') + (s.ctx > 0 ? '&ctx=' + s.ctx : '') + modeParam();
}

function fmtMB(mb) {
  if (mb >= 1024) return `${mb.toFixed(1)} MB (${(mb / 1024).toFixed(2)} GB)`;
  return `${mb.toFixed(1)} MB`;
}
function fmtGB(mb) {
  return (mb / 1024).toFixed(1);
}
function fmtETA(remMB, speed) {
  if (!speed || speed < 0.05 || remMB <= 0) return '';
  const sec = Math.round(remMB / speed);
  if (sec < 60) return `ETA ~${sec}s`;
  return `ETA ~${Math.floor(sec / 60)}m ${sec % 60}s`;
}
function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function safeHref(url) {
  const u = String(url || '').trim();
  if (/^https?:\/\//i.test(u)) return esc(u);
  return '';
}
function copyText(text, btn) {
  const done = () => {
    if (!btn) return;
    const o = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = o; }, 1200);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else {
    fallbackCopy(text, done);
  }
}
function copyCode(btn) {
  const code = btn.closest('.code-blk').querySelector('code').textContent;
  copyText(code, btn);
}
function fallbackCopy(text, cb) {
  const ta = document.createElement('textarea');
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand('copy'); } catch {}
  document.body.removeChild(ta);
  cb();
}

// Offline LaTeX-to-Unicode/HTML formatter (zero external dependencies)
const TEX_MAP = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε',
  zeta: 'ζ', eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ',
  mu: 'μ', nu: 'ν', xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ',
  phi: 'φ', varphi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
  Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π',
  Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
  le: '≤', leq: '≤', ge: '≥', geq: '≥', ne: '≠', neq: '≠',
  approx: '≈', equiv: '≡', sim: '∼', propto: '∝',
  pm: '±', mp: '∓', times: '×', cdot: '·', div: '÷',
  to: '→', rightarrow: '→', leftarrow: '←', Rightarrow: '⇒', Leftarrow: '⇐',
  leftrightarrow: '↔', Leftrightarrow: '⇔', mapsto: '↦',
  infty: '∞', sum: '∑', prod: '∏', int: '∫', partial: '∂', nabla: '∇',
  forall: '∀', exists: '∃', in: '∈', notin: '∉', subset: '⊂', subseteq: '⊆',
  cup: '∪', cap: '∩', land: '∧', lor: '∨', neg: '¬',
  ldots: '…', cdots: '⋯', therefore: '∴', because: '∵', deg: '°'
};
function formatMathExpr(raw) {
  let s = String(raw || '').trim();
  // Recursively expand simple \frac{a}{b} and \sqrt{a}
  for (let i = 0; i < 4; i++) {
    s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, '($1)/($2)');
    s = s.replace(/\\sqrt\{([^{}]+)\}/g, '√($1)');
    s = s.replace(/\\(?:text|mathrm|mathbf|mathit)\{([^{}]+)\}/g, '$1');
  }
  s = esc(s);
  s = s.replace(/\\([a-zA-Z]+)/g, (m, cmd) => TEX_MAP[cmd] || cmd);
  s = s.replace(/\\[{},;!\s]/g, ' ');
  s = s.replace(/\^\{([^{}]+)\}/g, '<sup>$1</sup>');
  s = s.replace(/_\{([^{}]+)\}/g, '<sub>$1</sub>');
  s = s.replace(/\^([a-zA-Z0-9+\-])/g, '<sup>$1</sup>');
  s = s.replace(/_([a-zA-Z0-9+\-])/g, '<sub>$1</sub>');
  s = s.replace(/[{}]/g, '');
  return s;
}

function fmtInline(raw) {
  const placeholders = [];
  const stash = (html) => {
    const idx = placeholders.length;
    placeholders.push(html);
    return `\u0000P${idx}\u0000`;
  };
  let s = String(raw || '');
  // 1. Inline code
  s = s.replace(/`([^`\n]+)`/g, (_, c) => stash(`<code class="inl">${esc(c)}</code>`));
  // 2. \( ... \) inline math
  s = s.replace(/\\\((.+?)\\\)/g, (_, m) => stash(`<span class="math-inl">${formatMathExpr(m)}</span>`));
  // 3. $...$ inline math (skip currency like $100, $5.99, $50–$60)
  s = s.replace(/\$([^\s$](?:[^$\n]*?[^\s$])?)\$/g, (full, m) => {
    if (/^\d/.test(m) && !/[\\^_=+*/<>a-zA-Z]/.test(m)) return full;
    if (/^\s/.test(m) || /\s$/.test(m)) return full;
    if (/^[A-Z_]+$/.test(m) && m.length > 2) return full;
    return stash(`<span class="math-inl">${formatMathExpr(m)}</span>`);
  });
  // 4. Markdown links [label](https://...)
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, lbl, url) => {
    const href = safeHref(url);
    return href ? stash(`<a href="${href}" target="_blank" rel="noopener noreferrer">${esc(lbl)}</a>`) : esc(lbl);
  });
  s = esc(s);
  s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  s = s.replace(/\u0000P(\d+)\u0000/g, (_, i) => placeholders[Number(i)]);
  return s;
}

function isTableSep(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
}
function splitTableRow(line) {
  let t = line.trim();
  if (t.startsWith('|')) t = t.slice(1);
  if (t.endsWith('|')) t = t.slice(0, -1);
  return t.split('|').map(c => c.trim());
}

function renderBlocks(text) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  return parts.map(part => {
    if (part.startsWith('```') && part.endsWith('```') && part.length >= 6) {
      const inner = part.slice(3, -3);
      const nl = inner.indexOf('\n');
      const lang = (nl >= 0 ? inner.slice(0, nl) : '').trim() || 'code';
      const body = nl >= 0 ? inner.slice(nl + 1) : inner;
      return `<div class="code-blk"><div class="code-hdr"><span>${esc(lang)}</span><button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button></div><pre><code>${esc(body)}</code></pre></div>`;
    }
    const openFence = part.indexOf('```');
    if (openFence >= 0) {
      const before = part.slice(0, openFence);
      const tail = part.slice(openFence + 3);
      const nl = tail.indexOf('\n');
      const lang = (nl >= 0 ? tail.slice(0, nl) : '').trim() || 'code';
      const body = nl >= 0 ? tail.slice(nl + 1) : '';
      return renderBlocks(before) + `<div class="code-blk"><div class="code-hdr"><span>${esc(lang)}</span><button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button></div><pre><code>${esc(body)}</code></pre></div>`;
    }

    // Extract display math blocks $$...$$ and \[...\]
    const mathParts = part.split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])/g);
    return mathParts.map(mp => {
      if (mp.startsWith('$$') && mp.endsWith('$$') && mp.length >= 4) {
        return `<div class="math-blk">${formatMathExpr(mp.slice(2, -2))}</div>`;
      }
      if (mp.startsWith('\\[') && mp.endsWith('\\]') && mp.length >= 4) {
        return `<div class="math-blk">${formatMathExpr(mp.slice(2, -2))}</div>`;
      }

      const lines = mp.split('\n');
      let out = '';
      let listTag = '';
      const closeList = () => { if (listTag) { out += `</${listTag}>`; listTag = ''; } };

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        // GFM Table
        if (i + 1 < lines.length && line.includes('|') && isTableSep(lines[i + 1])) {
          closeList();
          const hdrCells = splitTableRow(line);
          i += 2;
          const rows = [];
          while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
            rows.push(splitTableRow(lines[i]));
            i++;
          }
          i--;
          let tbl = '<div class="tbl-wrap"><table><thead><tr>' + hdrCells.map(c => `<th>${fmtInline(c)}</th>`).join('') + '</tr></thead><tbody>';
          for (const r of rows) {
            tbl += '<tr>' + hdrCells.map((_, ci) => `<td>${fmtInline(r[ci] || '')}</td>`).join('') + '</tr>';
          }
          tbl += '</tbody></table></div>';
          out += tbl;
          continue;
        }
        const hm = line.match(/^(#{1,6})\s+(.+)$/);
        const ulm = line.match(/^\s*[-*+]\s+(.+)$/);
        const olm = line.match(/^\s*\d+\.\s+(.+)$/);
        const bqm = line.match(/^\s*>\s?(.*)$/);
        const hrm = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line);
        if (hrm) {
          closeList();
          out += '<hr>';
        } else if (hm) {
          closeList();
          out += `<h${hm[1].length}>${fmtInline(hm[2])}</h${hm[1].length}>`;
        } else if (ulm) {
          if (listTag !== 'ul') { closeList(); out += '<ul>'; listTag = 'ul'; }
          out += `<li>${fmtInline(ulm[1])}</li>`;
        } else if (olm) {
          if (listTag !== 'ol') { closeList(); out += '<ol>'; listTag = 'ol'; }
          out += `<li>${fmtInline(olm[1])}</li>`;
        } else if (bqm) {
          closeList();
          out += `<blockquote>${fmtInline(bqm[1])}</blockquote>`;
        } else if (line.trim() === '') {
          closeList();
        } else {
          closeList();
          out += `<p>${fmtInline(line)}</p>`;
        }
      }
      closeList();
      return out;
    }).join('');
  }).join('');
}

function renderMarkdown(full, tStart, tEnd) {
  let html = '', src = String(full || '');
  const sTag = (tStart !== undefined) ? tStart : activeThinkStart;
  const eTag = (tEnd !== undefined) ? tEnd : activeThinkEnd;
  if (sTag && eTag && sTag !== '<think>') {
    src = src.split(sTag + '\n').join('<think>').split(sTag).join('<think>').split(eTag).join('</think>');
  }
  src = src.split('<|channel>thought\n').join('<think>')
           .split('<|channel>thought').join('<think>')
           .split('<channel|>').join('</think>');
  while (src.includes('<think>')) {
    const s = src.indexOf('<think>');
    if (s > 0) html += renderBlocks(src.slice(0, s));
    const e = src.indexOf('</think>', s + 7);
    if (e < 0) {
      html += `<details class="think" open><summary>Reasoning / Thinking...</summary><div class="think-body">${esc(src.slice(s + 7))}</div></details>`;
      return html;
    }
    html += `<details class="think"><summary>Reasoning / Thinking</summary><div class="think-body">${esc(src.slice(s + 7, e))}</div></details>`;
    src = src.slice(e + 8);
  }
  return html + renderBlocks(src);
}

// --- Attachments (Images + Text/Code Files) ---
function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result || ''));
    fr.onerror = () => reject(fr.error);
    fr.readAsDataURL(file);
  });
}
function loadImageEl(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}
async function processImageFile(file) {
  const rawUrl = await fileToDataUrl(file);
  const img = await loadImageEl(rawUrl);
  const isWebp = (file.type === 'image/webp' || /\.webp$/i.test(file.name || ''));
  const maxSide = 1600;
  let w = img.naturalWidth || img.width;
  let h = img.naturalHeight || img.height;
  let fullUrl = rawUrl;
  if (isWebp || w > maxSide || h > maxSide) {
    const scale = Math.min(1, maxSide / Math.max(w, h));
    const cw = Math.max(1, Math.round(w * scale));
    const ch = Math.max(1, Math.round(h * scale));
    const c = document.createElement('canvas');
    c.width = cw; c.height = ch;
    c.getContext('2d').drawImage(img, 0, 0, cw, ch);
    fullUrl = c.toDataURL(file.type === 'image/png' ? 'image/png' : 'image/jpeg', 0.90);
  }
  const thumbSide = 220;
  const ts = Math.min(1, thumbSide / Math.max(w, h));
  const tc = document.createElement('canvas');
  tc.width = Math.max(1, Math.round(w * ts));
  tc.height = Math.max(1, Math.round(h * ts));
  tc.getContext('2d').drawImage(img, 0, 0, tc.width, tc.height);
  const thumbUrl = tc.toDataURL('image/jpeg', 0.72);
  return { kind: 'image', name: file.name || 'image.png', dataUrl: fullUrl, thumbUrl, size: file.size || 0 };
}
async function attachFiles(fileList) {
  const files = Array.from(fileList || []);
  for (const f of files) {
    if (f.type && f.type.startsWith('image/')) {
      const imgCnt = pendingAttachments.filter(a => a.kind === 'image').length;
      if (imgCnt >= MAX_IMAGES_PER_MSG) {
        alert('Maximum 4 images per message.');
        break;
      }
      try {
        const item = await processImageFile(f);
        pendingAttachments.push(item);
      } catch {
        alert('Could not read image: ' + (f.name || 'image'));
      }
    } else {
      if (f.size > MAX_TEXT_FILE_BYTES) {
        alert(`File "${f.name}" is larger than 64 KB. Please attach smaller text/code files.`);
        continue;
      }
      try {
        const text = await f.text();
        pendingAttachments.push({ kind: 'text', name: f.name || 'file.txt', text, size: f.size || text.length });
      } catch {
        alert('Could not read file: ' + (f.name || 'file'));
      }
    }
  }
  renderAttachStrip();
  updateVisionWarnBar();
}
function onFilePick(ev) {
  attachFiles(ev.target.files);
  ev.target.value = '';
}
function removeAttachment(idx) {
  pendingAttachments.splice(idx, 1);
  renderAttachStrip();
  updateVisionWarnBar();
}
function renderAttachStrip() {
  const strip = document.getElementById('attach-strip');
  if (!strip) return;
  if (!pendingAttachments.length) {
    strip.className = '';
    strip.innerHTML = '';
    return;
  }
  strip.className = 'has';
  strip.innerHTML = pendingAttachments.map((a, i) => {
    const thumb = a.kind === 'image' ? `<img class="att-thumb" src="${a.thumbUrl}" alt="${esc(a.name)}">` : '<span>&#128196;</span>';
    return `<div class="att-chip">${thumb}<span title="${esc(a.name)}">${esc(a.name.slice(0, 26))}</span><button type="button" class="att-rm" onclick="removeAttachment(${i})">&times;</button></div>`;
  }).join('');
}
function updateVisionWarnBar() {
  const bar = document.getElementById('vision-warn-bar');
  if (!bar) return;
  const hasImg = pendingAttachments.some(a => a.kind === 'image');
  if (!hasImg || (serverInfo && serverInfo.has_vision)) {
    bar.style.display = 'none';
    return;
  }
  bar.style.display = 'flex';
  if (serverInfo && serverInfo.active_supports_vision && serverInfo.mtmd_enabled) {
    bar.innerHTML = `<span>Images attached, but Vision projector is not active.</span><button type="button" class="bar-btn" ${isBusy ? 'disabled' : ''} onclick="enableVision()">Enable Vision</button>`;
  } else {
    bar.innerHTML = `<span>Images attached, but the active model has no Vision projector loaded. Load a Vision-capable preset (Gemma 4 / Qwen3.5) and click <strong>+ Vision</strong>.</span>`;
  }
}

// --- Filters & Model Presets ---
function renderFilters() {
  document.getElementById('filters').innerHTML = categories.map(c =>
    `<button class="chip ${activeCategory === c ? 'active' : ''}" onclick="setCat('${c}')">${c}</button>`
  ).join('');
}
function setCat(c) { activeCategory = c; renderFilters(); renderPresets(); }

function renderPresets() {
  const q = (document.getElementById('search').value || '').trim().toLowerCase();
  const cards = [];
  if (activeCategory !== 'Local') {
    for (const p of allPresets) {
      if (activeCategory === 'Downloaded' && !p.downloaded) continue;
      if (activeCategory === 'Latest' && !p.is_latest) continue;
      if (activeCategory !== 'All' && activeCategory !== 'Downloaded' && activeCategory !== 'Latest' && p.category !== activeCategory) continue;
      if (q && !(p.name.toLowerCase().includes(q) || (p.family || '').toLowerCase().includes(q) || p.category.toLowerCase().includes(q) || p.draft_label.toLowerCase().includes(q))) continue;
      const sizeTxt = p.draft_mb > 0
        ? `Main: ${fmtMB(p.main_mb)} &middot; Draft: ${fmtMB(p.draft_mb)} &middot; Total: ${fmtMB(p.total_mb)}`
        : `Download: ${fmtMB(p.total_mb)}`;
      const visInfo = p.supports_vision ? ` &middot; Vision: ${p.mmproj_downloaded ? 'Ready' : ('+' + p.mmproj_mb.toFixed(0) + ' MB')}` : '';
      const hasPartial = !p.downloaded && p.partial_mb > 0.5;
      const isAct = !!(activePresetId && activePresetId === p.id);
      const btnCls = hasPartial ? 'p-btn resume' : 'p-btn';
      const btnLabel = isAct ? 'Active' : (p.downloaded ? 'Load' : (hasPartial ? `Resume (${p.partial_mb.toFixed(0)} MB)` : `Download (${p.total_mb.toFixed(0)} MB)`));
      const newTag = p.is_latest ? '<span class="tag tag-new">NEW</span>' : '';
      const visTag = p.supports_vision ? `<span class="tag tag-vis">${p.mmproj_downloaded ? 'Vision Ready' : 'Vision'}</span>` : '';
      const actTag = isAct ? '<span class="tag tag-act">Active</span>' : '';
      const dlTag = p.downloaded ? '<span class="tag tag-ok">Downloaded</span>' : '';
      const extraInfo = hasPartial ? ` &middot; On disk: ${p.partial_mb.toFixed(1)} MB / ${p.total_mb.toFixed(1)} MB` : '';
      const visBtn = (p.supports_vision && !p.mmproj_downloaded && serverInfo && serverInfo.mtmd_enabled)
        ? `<button class="p-btn vis" ${isBusy || isGenerating ? 'disabled' : ''} onclick="loadPreset('${esc(p.id)}',{withVision:true})">+ Vision</button>` : '';
      const delBtn = (p.downloaded || hasPartial)
        ? `<button class="p-btn del" ${isBusy || isGenerating ? 'disabled' : ''} onclick="deletePreset('${esc(p.id)}','${esc(p.name)}')">Delete</button>` : '';
      cards.push(`<div class="preset ${isAct ? 'active-mdl' : (p.downloaded ? 'downloaded' : '')}">
        <div class="p-info">
          <div class="p-title" title="${esc(p.name)}">${esc(p.name)}</div>
          <div class="p-tags">${actTag}${newTag}${visTag}<span class="tag tag-cat">${esc(p.category)}</span><span class="tag">${p.ram_gb} GB RAM</span><span class="tag">${esc(p.quant)}</span><span class="tag">${esc(p.draft_label)}</span>${dlTag}</div>
          <div class="p-size">${sizeTxt}${visInfo}${extraInfo}</div>
        </div>
        <div class="p-actions">
          <button class="${btnCls}" ${isBusy || isGenerating || isAct ? 'disabled' : ''} onclick="loadPreset('${esc(p.id)}')">${btnLabel}</button>${visBtn}${delBtn}
        </div>
      </div>`);
    }
  }
  if (activeCategory === 'All' || activeCategory === 'Downloaded' || activeCategory === 'Local') {
    for (const m of localModels) {
      if (q && !m.file.toLowerCase().includes(q)) continue;
      const isAct = (!activePresetId && activeModelFile === m.file);
      cards.push(`<div class="preset ${isAct ? 'active-mdl' : 'downloaded'}">
        <div class="p-info">
          <div class="p-title" title="${esc(m.file)}">${esc(m.file)}</div>
          <div class="p-tags">${isAct ? '<span class="tag tag-act">Active</span>' : ''}<span class="tag tag-local">Local GGUF</span><span class="tag tag-ok">On Disk</span></div>
          <div class="p-size">Size: ${fmtMB(m.mb)}</div>
        </div>
        <div class="p-actions">
          <button class="p-btn" ${isBusy || isGenerating || isAct ? 'disabled' : ''} onclick="loadLocal('${esc(m.file)}')">${isAct ? 'Active' : 'Load'}</button>
          <button class="p-btn del" ${isBusy || isGenerating ? 'disabled' : ''} onclick="deleteLocal('${esc(m.file)}')">Delete</button>
        </div>
      </div>`);
    }
  }
  document.getElementById('presets').innerHTML = cards.length ? cards.join('') : '<p style="color:#8b949e;font-size:13px">No matching models.</p>';
}

function updateProgress(dl) {
  const box = document.getElementById('progress-box');
  const cancelBtn = document.getElementById('cancel-dl-btn');
  if (!dl || dl.phase === 'idle') { box.style.display = 'none'; return; }
  box.style.display = 'block';
  box.className = dl.phase === 'error' ? 'error' : (dl.phase === 'ready' ? 'ready' : (dl.phase === 'cancelled' ? 'cancelled' : ''));
  if (cancelBtn) cancelBtn.style.display = (dl.phase === 'downloading' && dl.busy) ? 'inline-block' : 'none';
  const pct = Math.max(0, Math.min(100, dl.percent || 0));
  document.getElementById('prog-fill').style.width = pct.toFixed(1) + '%';
  document.getElementById('prog-pct').textContent = pct.toFixed(1) + '%';
  document.getElementById('prog-title').textContent =
    dl.phase === 'loading' ? `Loading into memory: ${dl.preset_name}` :
    dl.phase === 'ready' ? `Ready: ${dl.preset_name}` :
    dl.phase === 'cancelled' ? `Cancelled: ${dl.message}` :
    dl.phase === 'error' ? `Error: ${dl.message}` :
    `Downloading: ${dl.preset_name}`;
  const totTxt = dl.total_mb > 0
    ? `${(dl.total_downloaded_mb || 0).toFixed(1)} MB / ${(dl.total_mb || 0).toFixed(1)} MB downloaded`
    : `${(dl.file_downloaded_mb || 0).toFixed(1)} MB downloaded`;
  document.getElementById('prog-mb').textContent = totTxt;
  document.getElementById('prog-speed').textContent = dl.speed_mbps > 0.01 ? `${dl.speed_mbps.toFixed(1)} MB/s` : '';
  document.getElementById('prog-file').textContent =
    dl.file_count > 0 && dl.current_file
      ? `File ${dl.file_index}/${dl.file_count}: ${dl.current_file} (${(dl.file_downloaded_mb || 0).toFixed(1)}${dl.file_total_mb > 0 ? ' / ' + dl.file_total_mb.toFixed(1) : ''} MB)`
      : (dl.message || '');
  const rem = Math.max(0, (dl.total_mb || 0) - (dl.total_downloaded_mb || 0));
  document.getElementById('prog-eta').textContent = dl.phase === 'downloading' ? fmtETA(rem, dl.speed_mbps) : '';
}

function updateGpuPill(d) {
  const pill = document.getElementById('vram-pill');
  if (!pill) return;
  if (!d || !d.loaded || !d.gpu_available || d.compute_mode === 'cpu') {
    pill.style.display = 'none';
    return;
  }
  const nLayer = d.n_layer || 0;
  const ngl = d.ngl_main || 0;
  const gpuLayers = (ngl >= 999 && nLayer > 0) ? nLayer : Math.min(ngl, nLayer || ngl);
  const usedMb = (d.main_gpu_mb || 0) + (d.kv_main_mb || 0);
  const totMb = d.gpu_total_mb || 0;
  const memTxt = totMb > 0 ? ` · ${fmtGB(usedMb)}/${fmtGB(totMb)} GB` : '';
  if (d.moe_gpu_expert_layers > 0 && nLayer > 0) {
    pill.textContent = `MoE ${d.moe_gpu_expert_layers}/${nLayer} Exp GPU${memTxt}`;
    pill.className = 'badge-gpu';
  } else if (ngl >= 999) {
    pill.textContent = (nLayer > 0 ? `${nLayer}/${nLayer} GPU` : 'Full GPU') + memTxt;
    pill.className = d.warning ? 'badge-gpu warn' : 'badge-gpu full';
  } else if (nLayer > 0) {
    pill.textContent = `${gpuLayers}/${nLayer} GPU${memTxt}`;
    pill.className = 'badge-gpu';
  } else {
    pill.textContent = `GPU${memTxt}`;
    pill.className = 'badge-gpu';
  }
  pill.style.display = 'inline-block';
  const extra = [];
  if (d.cpu_simd) extra.push(`ISA: ${d.cpu_simd}`);
  if (d.e_cores > 0) extra.push(`CPU: ${d.p_cores}P+${d.e_cores}E`);
  if (d.avail_ram_mb > 0 && d.ram_mb > 0) extra.push(`RAM: ${fmtGB(d.avail_ram_mb)}/${fmtGB(d.ram_mb)} GB free`);
  if (d.loaded) {
    extra.push(`CPU_REPACK: ${d.cpu_repack ? 'ON' : 'OFF'}`);
    extra.push(`SWA Compact: ${d.swa_compact ? 'ON' : 'OFF'}`);
    if (d.n_batch) extra.push(`Batch: ${d.n_batch}/${d.n_ubatch || d.n_batch}`);
  }
  const baseTip = d.offload_detail || d.warning || '';
  pill.title = [baseTip, extra.join(' · ')].filter(Boolean).join('\n');
}

function updateHwTelemetry(d) {
  const el = document.getElementById('hw-telemetry');
  if (!el || !d) return;
  const chips = [];
  const cpuLbl = (d.e_cores > 0)
    ? `${d.p_cores || 0}P+${d.e_cores}E Cores`
    : `${d.p_cores || 0} P-Cores`;
  chips.push(`<span class="hw-chip">CPU: ${esc(cpuLbl)}${d.cpu_simd ? ' (' + esc(d.cpu_simd) + ')' : ''}</span>`);
  if (d.ram_mb > 0) {
    const freeStr = d.avail_ram_mb > 0 ? `${fmtGB(d.avail_ram_mb)}/` : '';
    chips.push(`<span class="hw-chip">RAM: ${freeStr}${fmtGB(d.ram_mb)} GB${d.avail_ram_mb > 0 ? ' free' : ''}</span>`);
  }
  if (d.gpu_available && d.gpu_backend) {
    const gcnt = (d.gpu_count > 1) ? `${d.gpu_count}x ` : '';
    const vram = d.gpu_total_mb > 0 ? ` (${fmtGB(d.gpu_free_mb || 0)}/${fmtGB(d.gpu_total_mb)} GB)` : '';
    chips.push(`<span class="hw-chip on">${esc(gcnt + d.gpu_backend)}${esc(vram)}</span>`);
  }
  if (d.loaded) {
    const kvTxt = d.kv_q4 ? (d.auto_kv_q4 ? 'Q4_0 auto' : 'Q4_0') : 'Q8_0';
    chips.push(`<span class="hw-chip ${d.auto_kv_q4 ? 'auto' : ''}">KV: ${esc(kvTxt)}</span>`);
    chips.push(`<span class="hw-chip ${d.cpu_repack ? 'on' : ''}">CPU_REPACK: ${d.cpu_repack ? 'ON' : 'OFF'}</span>`);
    chips.push(`<span class="hw-chip ${d.swa_compact ? 'on' : ''}">SWA Compact: ${d.swa_compact ? 'ON' : 'OFF'}</span>`);
    if (d.n_batch) chips.push(`<span class="hw-chip">Batch: ${d.n_batch}/${d.n_ubatch || d.n_batch}</span>`);
  }
  el.innerHTML = chips.join('');
}

function updateVisionBadge(d) {
  const vb = document.getElementById('vision-badge');
  if (!vb) return;
  if (!d || !d.loaded || !d.mtmd_enabled) {
    vb.style.display = 'none';
    return;
  }
  if (d.has_vision) {
    vb.style.display = 'inline-block';
    vb.className = 'badge-vis';
    vb.textContent = 'Vision ON';
    vb.title = 'Vision projector loaded: ' + (d.active_mmproj_name || 'mmproj');
  } else if (d.active_supports_vision) {
    vb.style.display = 'inline-block';
    vb.className = 'badge-vis off';
    vb.textContent = '+ Vision';
    vb.title = 'Download & enable Vision projector for this model';
  } else {
    vb.style.display = 'none';
  }
}
function onVisionBadgeClick() {
  if (!serverInfo || serverInfo.has_vision || isBusy || isGenerating) return;
  if (serverInfo.active_supports_vision) enableVision();
}
async function enableVision() {
  if (isBusy || isGenerating) return;
  const r = await fetch('/api/enable_vision', { method: 'POST' }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to enable Vision.' }));
  document.getElementById('dl-status').textContent = r.message || '';
  if (r.ok) setup.style.display = 'block';
  refreshInfo();
}
async function cancelDownload() {
  await fetch('/api/cancel_download', { method: 'POST' }).catch(() => {});
  const btn = document.getElementById('cancel-dl-btn');
  if (btn) btn.disabled = true;
}
async function downloadCustomUrl() {
  if (isBusy || isGenerating) return;
  const urlInp = document.getElementById('custom-url');
  const raw = (urlInp.value || '').trim();
  if (!raw) return;
  const s = getSettings();
  const r = await fetch('/api/download_url', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url: raw, mode: curMode, kv_mode: s.kv, kv_q4: s.kv === 'q4', ctx: s.ctx })
  }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to start custom download.' }));
  document.getElementById('dl-status').textContent = r.message || '';
  if (r.ok) { urlInp.value = ''; pendingChatAssignId = activeChatId; }
  refreshInfo();
}
async function applyLoadSettings() {
  if (isBusy || isGenerating) return;
  saveSettings();
  const s = getSettings();
  const q = '?ctx=' + s.ctx + '&kv_mode=' + encodeURIComponent(s.kv) + (s.kv === 'q4' ? '&kv_q4=1' : '');
  const r = await fetch('/api/apply_load_settings' + q, { method: 'POST' }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to reload model.' }));
  document.getElementById('apply-load-hint').textContent = r.message || '';
  document.getElementById('dl-status').textContent = r.message || '';
  refreshInfo();
}

async function refreshInfo() {
  const d = await fetch('/api/info').then(r => r.json());
  serverInfo = d;
  activeModelName = d.loaded ? (d.active_model || 'Local model') : '';
  activePresetId = d.loaded ? (d.active_preset_id || '') : '';
  activeModelFile = d.loaded ? (d.active_model_file || '') : '';
  activeThinkStart = d.think_start || '';
  activeThinkEnd = d.think_end || '';
  lastDlState = d.download || null;
  applyHw(d);
  updateGpuPill(d);
  updateHwTelemetry(d);
  updateVisionBadge(d);
  updateModelBtn(d);
  updateVisionWarnBar();

  const ctxCur = document.getElementById('s-ctx-cur');
  if (ctxCur) {
    const kvLbl = d.kv_q4 ? (d.auto_kv_q4 ? 'KV Q4_0 auto' : 'KV Q4_0') : 'KV Q8_0';
    ctxCur.textContent = d.loaded ? `Active: ${d.n_ctx} tokens (${kvLbl})` : 'Active: —';
  }

  const db = document.getElementById('draft-badge');
  if (d.loaded) {
    db.style.display = 'inline-block';
    db.textContent = d.has_neural_draft ? (d.neural_auto_paused ? 'Draft: Auto N-gram' : 'Draft: 2-Stage Ready') : 'Draft: N-gram';
  } else { db.style.display = 'none'; }

  document.getElementById('dl-status').textContent = d.status || '';
  isBusy = !!(d.download && d.download.busy);
  const cancelBtn = document.getElementById('cancel-dl-btn');
  if (cancelBtn && !isBusy) cancelBtn.disabled = false;

  allPresets = d.presets || [];
  localModels = d.local_models || [];
  if (!d.loaded || (d.download && (d.download.phase === 'downloading' || d.download.phase === 'error' || d.download.phase === 'cancelled'))) {
    setup.style.display = 'block';
  }
  updateProgress(d.download);
  renderFilters();
  renderPresets();
  renderModelMenu();
  updateChatModelBar();
  if (isBusy && !pollTimer) {
    pollTimer = setInterval(refreshInfo, 500);
  } else if (!isBusy) {
    const hadPoll = !!pollTimer;
    if (hadPoll) { clearInterval(pollTimer); pollTimer = null; }
    if (d.download && d.download.phase === 'ready' && d.loaded) {
      if (pendingChatAssignId) onModelReadyAssign();
      if (hadPoll) setTimeout(() => { if (!isBusy) setup.style.display = 'none'; }, 900);
    } else if (d.download && (d.download.phase === 'error' || d.download.phase === 'cancelled')) {
      pendingChatAssignId = null;
    }
  }
}

function toggleSetup() { closeModelMenu(); setup.style.display = (setup.style.display === 'block') ? 'none' : 'block'; if (setup.style.display === 'block') settingsEl.style.display = 'none'; }
function toggleSettings() { closeModelMenu(); settingsEl.style.display = (settingsEl.style.display === 'block') ? 'none' : 'block'; if (settingsEl.style.display === 'block') setup.style.display = 'none'; }
async function newChat() { await startNewChat(); }
async function loadPreset(id, opts) {
  if (isBusy || isGenerating) return;
  markChatAssign(opts);
  const wv = (opts && opts.withVision) ? '&with_vision=1' : '';
  const r = await fetch('/api/load_preset?id=' + encodeURIComponent(id) + wv + loadParams(), { method: 'POST' }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to start model switch.' }));
  document.getElementById('dl-status').textContent = r.message || '';
  if (!r.ok) pendingChatAssignId = null;
  refreshInfo();
}
async function loadLocal(file, opts) {
  if (isBusy || isGenerating) return;
  markChatAssign(opts);
  const r = await fetch('/api/load_local?file=' + encodeURIComponent(file) + loadParams(), { method: 'POST' }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to start model switch.' }));
  document.getElementById('dl-status').textContent = r.message || '';
  if (!r.ok) pendingChatAssignId = null;
  refreshInfo();
}
async function deletePreset(id, name) {
  if (isBusy || isGenerating || !confirm(`Delete downloaded files for ${name}?`)) return;
  const r = await fetch('/api/delete_model?id=' + encodeURIComponent(id), { method: 'POST' }).then(x => x.json());
  document.getElementById('dl-status').textContent = r.message || '';
  refreshInfo();
}
async function deleteLocal(file) {
  if (isBusy || isGenerating || !confirm(`Delete models/${file}?`)) return;
  const r = await fetch('/api/delete_model?file=' + encodeURIComponent(file), { method: 'POST' }).then(x => x.json());
  document.getElementById('dl-status').textContent = r.message || '';
  refreshInfo();
}
async function stopGen() {
  if (!isGenerating) return;
  await fetch('/api/stop', { method: 'POST' }).catch(() => {});
  if (abortCtrl) abortCtrl.abort();
}
function setGenState(on) {
  isGenerating = on;
  sendBtn.textContent = on ? 'Stop' : 'Send';
  sendBtn.className = on ? 'send stop' : 'send';
  sendBtn.type = on ? 'button' : 'submit';
  sendBtn.onclick = on ? stopGen : null;
  const ab = document.getElementById('attach-btn');
  if (ab) ab.disabled = on || isBusy || !activeModelName;
}

// --- Message Rendering & Actions (Edit & Resend / Regenerate / Copy) ---
function createUserMsgEl(m, idx) {
  const el = document.createElement('div');
  el.className = 'msg user';
  el.dataset.idx = String(idx);
  if (Array.isArray(m.thumbs) && m.thumbs.length) {
    const td = document.createElement('div');
    td.className = 'msg-thumbs';
    for (const src of m.thumbs) {
      const im = document.createElement('img');
      im.className = 'msg-thumb';
      im.src = src;
      td.appendChild(im);
    }
    el.appendChild(td);
  }
  const txt = document.createElement('div');
  txt.className = 'msg-text';
  txt.textContent = m.content || '';
  el.appendChild(txt);
  const acts = document.createElement('div');
  acts.className = 'msg-actions';
  acts.innerHTML = `<button type="button" class="m-act" onclick="copyMsgText(${idx},this)">Copy</button>` +
                   `<button type="button" class="m-act" onclick="startEditMsg(${idx})">Edit &amp; Resend</button>`;
  el.appendChild(acts);
  return el;
}
function createBotMsgEl(m, idx) {
  const bot = document.createElement('div');
  bot.className = 'msg bot';
  bot.dataset.idx = String(idx);
  if (m.model) {
    const me = document.createElement('div');
    me.className = 'msg-model';
    me.textContent = m.model;
    bot.appendChild(me);
  }
  const be = document.createElement('div');
  be.className = 'msg-body';
  be.innerHTML = renderMarkdown(m.content || '', m.ts || '', m.te || '');
  bot.appendChild(be);
  const se = document.createElement('div');
  se.className = 'stats';
  if (m.stats) se.innerHTML = m.stats;
  bot.appendChild(se);
  const acts = document.createElement('div');
  acts.className = 'msg-actions';
  acts.innerHTML = `<button type="button" class="m-act" onclick="copyMsgText(${idx},this)">Copy</button>` +
                   `<button type="button" class="m-act" onclick="regenerateAt(${idx})">Regenerate</button>`;
  bot.appendChild(acts);
  return bot;
}
function renderChatMessages() {
  chat.innerHTML = '';
  history.forEach((m, idx) => {
    chat.appendChild(m.role === 'user' ? createUserMsgEl(m, idx) : createBotMsgEl(m, idx));
  });
  chat.scrollTop = chat.scrollHeight;
}
function copyMsgText(idx, btn) {
  if (!history[idx]) return;
  copyText(history[idx].content || '', btn);
}
function startEditMsg(idx) {
  if (isGenerating || isBusy || !history[idx] || history[idx].role !== 'user') return;
  const msgEl = chat.querySelector(`.msg.user[data-idx="${idx}"]`);
  if (!msgEl) return;
  const orig = history[idx].content || '';
  msgEl.innerHTML = `<div class="edit-box"><textarea class="edit-ta" id="edit-ta-${idx}">${esc(orig)}</textarea><div class="edit-btns"><button type="button" class="m-act" onclick="renderChatMessages()">Cancel</button><button type="button" class="bar-btn" onclick="commitEditMsg(${idx})">Send</button></div></div>`;
  const ta = document.getElementById(`edit-ta-${idx}`);
  if (ta) { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); }
}
async function commitEditMsg(idx) {
  if (isGenerating || isBusy || !activeModelName) return;
  const ta = document.getElementById(`edit-ta-${idx}`);
  const text = ta ? ta.value.trim() : '';
  if (!text) return;
  const cur = chats.find(x => x.id === activeChatId);
  const oldThumbs = history[idx] ? history[idx].thumbs : undefined;
  history = history.slice(0, idx);
  if (cur) cur.messages = history.slice();
  await fetch('/api/reset', { method: 'POST' }).catch(() => {});
  renderChatMessages();
  await sendMessage(text, [], oldThumbs);
}
async function regenerateAt(idx) {
  if (isGenerating || isBusy || !activeModelName) return;
  let uIdx = idx - 1;
  while (uIdx >= 0 && history[uIdx].role !== 'user') uIdx--;
  if (uIdx < 0) return;
  history = history.slice(0, uIdx + 1);
  const cur = chats.find(x => x.id === activeChatId);
  if (cur) { cur.messages = history.slice(); saveChats(); }
  await fetch('/api/reset', { method: 'POST' }).catch(() => {});
  renderChatMessages();
  await streamAssistantReply(cur, []);
}

function fmtTtft(ms) {
  if (!ms || ms <= 0) return '';
  return ms >= 1000 ? ` · TTFT ${(ms / 1000).toFixed(2)}s` : ` · TTFT ${Math.round(ms)}ms`;
}

async function sendMessage(rawText, attachments, keepThumbs) {
  if (isGenerating || isBusy || !activeModelName) return;
  const imgAtts = (attachments || []).filter(a => a.kind === 'image');
  const txtAtts = (attachments || []).filter(a => a.kind === 'text');
  let prompt = String(rawText || '').trim();
  if (txtAtts.length) {
    const blocks = txtAtts.map(f => `\n\n\`\`\`${f.name}\n${f.text}\n\`\`\``).join('');
    prompt = (prompt || 'Please review the attached file(s).') + blocks;
  }
  if (!prompt && !imgAtts.length) return;
  if (imgAtts.length && (!serverInfo || !serverInfo.has_vision)) {
    updateVisionWarnBar();
    return;
  }

  const usedModel = activeModelName || 'Local model';
  const usedRef = getCurrentModelRef();
  const cur = ensureActiveChat(prompt || imgAtts[0]?.name || 'Image chat', usedModel, usedRef);
  const thumbs = keepThumbs ? keepThumbs.slice() : imgAtts.map(a => a.thumbUrl);
  const userMsg = { role: 'user', content: prompt };
  if (thumbs.length) userMsg.thumbs = thumbs;
  history.push(userMsg);
  cur.messages.push(userMsg);
  cur.updatedAt = Date.now();
  saveChats();
  renderChatList();
  renderChatMessages();

  await streamAssistantReply(cur, imgAtts);
}

async function streamAssistantReply(cur, imgAtts) {
  const cfg = getSettings();
  const usedModel = activeModelName || 'Local model';
  const usedRef = getCurrentModelRef();

  const bot = document.createElement('div');
  bot.className = 'msg bot';
  const mdlEl = document.createElement('div');
  mdlEl.className = 'msg-model';
  mdlEl.textContent = usedModel;
  const bodyEl = document.createElement('div');
  bodyEl.className = 'msg-body';
  const statsEl = document.createElement('div');
  statsEl.className = 'stats';
  bot.appendChild(mdlEl);
  bot.appendChild(bodyEl);
  bot.appendChild(statsEl);
  chat.appendChild(bot);
  chat.scrollTop = chat.scrollHeight;

  const apiMsgs = history.map((m, idx) => {
    if (idx === history.length - 1 && m.role === 'user' && imgAtts && imgAtts.length) {
      const parts = [];
      for (const im of imgAtts) {
        parts.push({ type: 'image_url', image_url: { url: im.dataUrl } });
      }
      parts.push({ type: 'text', text: m.content || 'Describe this image.' });
      return { role: 'user', content: parts };
    }
    return { role: m.role, content: m.content };
  });
  const reqMsgs = cfg.sys ? [{ role: 'system', content: cfg.sys }, ...apiMsgs] : apiMsgs;

  abortCtrl = new AbortController();
  setGenState(true);
  const t0 = performance.now();
  let toks = 0, full = '', srvStats = null, buf = '';
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: 'local', stream: true, messages: reqMsgs,
        max_tokens: cfg.max, temperature: cfg.temp, top_p: cfg.topp, draft_mode: cfg.draft,
        quality: curQuality, compute_mode: curMode
      })
    });
    if (!res.ok) {
      bodyEl.textContent = 'Error: ' + await res.text();
      setGenState(false); abortCtrl = null;
      return;
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.startsWith('data: ') || line.includes('[DONE]')) continue;
        try {
          const j = JSON.parse(line.slice(6));
          if (j.pcore_stats) srvStats = j.pcore_stats;
          const c = j.choices?.[0]?.delta?.content || '';
          if (c) {
            toks++; full += c;
            bodyEl.innerHTML = renderMarkdown(full);
            const sec = (performance.now() - t0) / 1000;
            statsEl.textContent = `Generating... ${(toks / Math.max(sec, 0.05)).toFixed(1)} tok/s (${toks} tokens)`;
            chat.scrollTop = chat.scrollHeight;
          }
        } catch {}
      }
    }
  } catch (err) {
    if (err && err.name !== 'AbortError') {
      if (full) bodyEl.innerHTML = renderMarkdown(full);
      else bodyEl.textContent = 'Error: ' + err;
    }
  }
  setGenState(false); abortCtrl = null;
  const sec = (performance.now() - t0) / 1000;
  let statsHtml = '';
  if (srvStats) {
    const tps = (srvStats.tok_per_sec || (toks / Math.max(sec, 0.01))).toFixed(1);
    const hits = `${srvStats.draft_hits || 0}/${srvStats.draft_proposed || 0} draft hits`;
    const ttft = fmtTtft(srvStats.ttft_ms);
    const note = srvStats.auto_paused ? ' · Auto N-gram' : (srvStats.cancelled ? ' · Stopped' : '');
    statsHtml = `&#9889; ${tps} tok/s &middot; ${srvStats.tokens || toks} tokens &middot; ${hits}${ttft}${note}`;
  } else {
    statsHtml = `&#9889; ${(toks / Math.max(sec, 0.01)).toFixed(1)} tok/s &middot; ${toks} tokens in ${sec.toFixed(1)}s`;
  }
  if (full && cur) {
    const botMsg = { role: 'assistant', content: full, model: usedModel, stats: statsHtml, ts: activeThinkStart, te: activeThinkEnd };
    history.push(botMsg);
    cur.messages.push(botMsg);
    recordChatModel(cur, usedModel, usedRef);
    cur.updatedAt = Date.now();
    saveChats();
    renderChatList();
    updateChatModelBar();
    renderChatMessages();
  } else {
    statsEl.innerHTML = statsHtml;
  }
  refreshInfo();
}

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  if (isGenerating || isBusy || !activeModelName) return;
  const text = inp.value;
  const atts = pendingAttachments.slice();
  if (!text.trim() && !atts.length) return;
  inp.value = '';
  autoResizeInput();
  pendingAttachments = [];
  renderAttachStrip();
  updateVisionWarnBar();
  await sendMessage(text, atts);
};

function autoResizeInput() {
  if (!inp) return;
  inp.style.height = 'auto';
  inp.style.height = Math.min(160, Math.max(40, inp.scrollHeight)) + 'px';
}
if (inp) {
  inp.addEventListener('input', autoResizeInput);
  inp.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      document.getElementById('f').requestSubmit();
    }
  });
  inp.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files = [];
    for (const it of items) {
      if (it.kind === 'file') {
        const f = it.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      e.preventDefault();
      attachFiles(files);
    }
  });
}

// Drag & drop support on main pane
const mainPane = document.getElementById('main-pane');
const dropOv = document.getElementById('drop-overlay');
if (mainPane && dropOv) {
  let dragDepth = 0;
  mainPane.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer?.types?.includes('Files')) return;
    e.preventDefault();
    dragDepth++;
    dropOv.classList.add('show');
  });
  mainPane.addEventListener('dragover', (e) => {
    if (!e.dataTransfer?.types?.includes('Files')) return;
    e.preventDefault();
  });
  mainPane.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropOv.classList.remove('show');
  });
  mainPane.addEventListener('drop', (e) => {
    dragDepth = 0;
    dropOv.classList.remove('show');
    if (e.dataTransfer?.files?.length) {
      e.preventDefault();
      attachFiles(e.dataTransfer.files);
    }
  });
}

// --- Compute Mode & Quality Presets ---
function modeParam() { return '&mode=' + encodeURIComponent(curMode); }
function paintSeg(id, val) {
  const el = document.getElementById(id);
  if (!el) return;
  for (const b of el.querySelectorAll('button')) {
    b.classList.toggle('on', b.dataset.v === val);
  }
}
function setQuality(q) {
  curQuality = q;
  localStorage.setItem(Q_KEY, q);
  paintSeg('q-seg', q);
}
async function setMode(m) {
  if (isBusy || isGenerating) return;
  if (m === curMode && m === srvMode) return;
  const r = await fetch('/api/set_mode?mode=' + encodeURIComponent(m), { method: 'POST' }).then(x => x.json()).catch(() => ({ ok: false, message: 'Failed to change compute mode.' }));
  if (r.ok) {
    curMode = m;
    srvMode = m;
    localStorage.setItem(MODE_KEY, m);
    paintSeg('mode-seg', m);
  }
  const st = document.getElementById('dl-status');
  if (st && r.message) st.textContent = r.message;
  refreshInfo();
}
function applyHw(d) {
  const seg = document.getElementById('mode-seg');
  if (seg) {
    const tip = !d.build_gpu_backend
      ? 'This build is CPU-only. Use CUDA or Vulkan release builds for Hybrid / GPU modes.'
      : ('No GPU detected by the ' + d.build_gpu_backend + ' backend.');
    for (const b of seg.querySelectorAll('button')) {
      if (b.dataset.v === 'cpu') {
        b.disabled = false;
        b.title = 'Run all layers on pinned P-Cores (you can switch back anytime)';
      } else {
        b.disabled = !d.gpu_available;
        b.title = d.gpu_available
          ? (b.dataset.v === 'hybrid' ? 'Dynamic VRAM offload + P-Cores' : 'Full GPU offload')
          : tip;
      }
    }
  }
  srvMode = d.requested_mode || d.compute_mode || 'cpu';
  if (!modeSynced) {
    modeSynced = true;
    const want = (!d.gpu_available && curMode !== 'cpu') ? 'cpu' : curMode;
    if (d.loaded) {
      curMode = srvMode;
      localStorage.setItem(MODE_KEY, curMode);
    } else if (want !== srvMode) {
      fetch('/api/set_mode?mode=' + encodeURIComponent(want), { method: 'POST' }).then(x => x.json()).then(r => {
        if (r.ok) {
          curMode = want;
          srvMode = want;
          localStorage.setItem(MODE_KEY, curMode);
          paintSeg('mode-seg', curMode);
        }
      }).catch(() => {});
    } else {
      curMode = want;
      localStorage.setItem(MODE_KEY, curMode);
    }
  } else if (!(d.download && d.download.busy)) {
    curMode = srvMode;
  }
  paintSeg('mode-seg', curMode);
  const hwEl = document.getElementById('hw');
  hwEl.textContent = d.summary + ' | ' + (d.ram_mb / 1024).toFixed(0) + ' GB RAM';
  let tip = d.offload_detail || '';
  if (d.warning) tip = tip ? (tip + '\n' + d.warning) : d.warning;
  hwEl.title = tip;
  hwEl.style.background = d.warning ? '#9e6a03' : '';
}
paintSeg('q-seg', curQuality);
paintSeg('mode-seg', curMode);

// --- Per-Chat Model Tracking & Quick Switcher ---
function getCurrentModelRef() {
  if (activePresetId) return { kind: 'preset', id: activePresetId };
  if (activeModelFile) return { kind: 'local', file: activeModelFile };
  return null;
}
function getChatLastModel(c) {
  if (!c) return '';
  if (c.lastModel) return c.lastModel;
  if (Array.isArray(c.models) && c.models.length) return c.models[c.models.length - 1];
  return c.startedModel || '';
}
function resolveModelRef(ref, name) {
  if (ref && ref.kind === 'preset' && ref.id) {
    const p = allPresets.find(x => x.id === ref.id);
    if (p) return { kind: 'preset', id: p.id, name: p.name, downloaded: !!p.downloaded, partial_mb: p.partial_mb || 0 };
  }
  if (ref && ref.kind === 'local' && ref.file) {
    const m = localModels.find(x => x.file === ref.file);
    if (m) return { kind: 'local', file: m.file, name: m.file, downloaded: true, partial_mb: 0 };
  }
  if (name) {
    const lo = String(name).toLowerCase();
    const p = allPresets.find(x => x.id.toLowerCase() === lo || x.name.toLowerCase() === lo);
    if (p) return { kind: 'preset', id: p.id, name: p.name, downloaded: !!p.downloaded, partial_mb: p.partial_mb || 0 };
    const m = localModels.find(x => x.file.toLowerCase() === lo);
    if (m) return { kind: 'local', file: m.file, name: m.file, downloaded: true, partial_mb: 0 };
  }
  return null;
}
function isRefActive(ref, name) {
  if (!activeModelName) return false;
  if (ref && ref.kind === 'preset' && ref.id) return activePresetId === ref.id;
  if (ref && ref.kind === 'local' && ref.file) return !activePresetId && activeModelFile === ref.file;
  return !!(name && (activeModelName === name || activeModelFile === name));
}
function markChatAssign(opts) {
  const assign = (!opts || opts.assignToChat !== false);
  pendingChatAssignId = (assign && activeChatId) ? activeChatId : null;
}
function onModelReadyAssign() {
  const cid = pendingChatAssignId;
  pendingChatAssignId = null;
  if (!cid || !activeModelName) return;
  const c = chats.find(x => x.id === cid);
  if (!c) return;
  recordChatModel(c, activeModelName, getCurrentModelRef());
  c.updatedAt = Date.now();
  saveChats();
  renderChatList();
  updateChatModelBar();
}

function updateModelBtn(d) {
  const btn = document.getElementById('active-model-btn');
  const txt = document.getElementById('active-model');
  if (!btn || !txt) return;
  const busy = !!(d && d.download && d.download.busy);
  if (busy) {
    const dl = d.download;
    btn.className = 'mdl-btn busy';
    txt.textContent = dl.phase === 'downloading'
      ? `Downloading ${(dl.percent || 0).toFixed(0)}%...`
      : `Switching to ${dl.preset_name || 'model'}...`;
  } else if (d && d.loaded) {
    btn.className = 'mdl-btn loaded';
    txt.textContent = activeModelName + ' · Change';
  } else {
    btn.className = 'mdl-btn';
    txt.textContent = 'Select Model';
  }
  const lock = busy || !(d && d.loaded);
  if (inp) {
    inp.disabled = lock;
    inp.placeholder = busy
      ? 'Loading model, please wait...'
      : ((d && d.loaded) ? 'Type a message... (Shift+Enter for newline)' : 'Select a model to start chatting...');
  }
  const ab = document.getElementById('attach-btn');
  if (ab && !isGenerating) ab.disabled = lock;
  if (sendBtn && !isGenerating) sendBtn.disabled = lock;
}
function toggleModelMenu(ev) {
  if (ev) ev.stopPropagation();
  const menu = document.getElementById('model-menu');
  if (!menu) return;
  const open = !menu.classList.contains('open');
  if (open) { renderModelMenu(); menu.classList.add('open'); }
  else menu.classList.remove('open');
}
function closeModelMenu() {
  const menu = document.getElementById('model-menu');
  if (menu) menu.classList.remove('open');
}
function openModelBrowser() {
  closeModelMenu();
  setup.style.display = 'block';
  settingsEl.style.display = 'none';
}
function renderModelMenu() {
  const menu = document.getElementById('model-menu');
  if (!menu) return;
  const rows = [];
  const dis = (isBusy || isGenerating) ? 'disabled' : '';
  for (const p of allPresets) {
    if (!p.downloaded) continue;
    const act = (activePresetId && activePresetId === p.id);
    rows.push(`<button type="button" class="mm-item${act ? ' act' : ''}" ${act || dis ? 'disabled' : ''} onclick="closeModelMenu();loadPreset('${esc(p.id)}')">`
      + `<span class="mm-name" title="${esc(p.name)}">${esc(p.name)}</span>`
      + `<span class="mm-tag">${act ? 'Active' : esc(p.quant)}</span></button>`);
  }
  for (const m of localModels) {
    const act = (!activePresetId && activeModelFile === m.file);
    rows.push(`<button type="button" class="mm-item${act ? ' act' : ''}" ${act || dis ? 'disabled' : ''} onclick="closeModelMenu();loadLocal('${esc(m.file)}')">`
      + `<span class="mm-name" title="${esc(m.file)}">${esc(m.file)}</span>`
      + `<span class="mm-tag">${act ? 'Active' : 'Local'}</span></button>`);
  }
  menu.innerHTML = `<div class="mm-hdr">Switch Model (No Restart)</div>`
    + (rows.length ? rows.join('') : '<div class="mm-empty">No downloaded models yet.</div>')
    + `<div class="mm-sep"></div>`
    + `<button type="button" class="mm-browse" onclick="openModelBrowser()">Browse / Download Models...</button>`;
}
document.addEventListener('click', (e) => {
  const wrap = document.getElementById('mdl-wrap');
  if (wrap && !wrap.contains(e.target)) closeModelMenu();
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModelMenu(); });

// --- Saved Chats Sidebar (Search, Rename, Export .md, Delete) ---
function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('hidden');
}
function fmtChatTime(ts) {
  if (!ts) return '';
  const d = new Date(ts);
  const pad = n => String(n).padStart(2, '0');
  return pad(d.getDate()) + '.' + pad(d.getMonth() + 1) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
}
function recordChatModel(c, name, ref) {
  if (!c || !name) return;
  if (!c.startedModel) c.startedModel = name;
  c.lastModel = name;
  if (ref) c.lastModelRef = ref;
  if (!Array.isArray(c.models)) c.models = [];
  if (!c.models.includes(name)) c.models.push(name);
}
function ensureActiveChat(firstText, modelName, ref) {
  let c = chats.find(x => x.id === activeChatId);
  if (c) return c;
  const id = 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);
  const title = String(firstText || 'New chat').replace(/\s+/g, ' ').trim().slice(0, 48) || 'New chat';
  c = {
    id, title,
    startedModel: modelName || '',
    lastModel: modelName || '',
    lastModelRef: ref || null,
    models: modelName ? [modelName] : [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
    messages: []
  };
  chats.unshift(c);
  activeChatId = id;
  return c;
}
function saveChats() {
  const payload = JSON.stringify(chats.slice(0, 100));
  try { localStorage.setItem(CHATS_KEY, payload); } catch {}
  fetch('/api/chats', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: payload }).catch(() => {});
}
async function loadChats() {
  let local = [];
  try { const p = JSON.parse(localStorage.getItem(CHATS_KEY) || '[]'); if (Array.isArray(p)) local = p; } catch {}
  let server = [];
  try { const r = await fetch('/api/chats'); if (r.ok) { const p = await r.json(); if (Array.isArray(p)) server = p; } } catch {}
  const map = new Map();
  for (const c of [...local, ...server]) {
    if (!c || !c.id || !Array.isArray(c.messages)) continue;
    const prev = map.get(c.id);
    if (!prev || (c.updatedAt || 0) >= (prev.updatedAt || 0)) map.set(c.id, c);
  }
  chats = Array.from(map.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  renderChatList();
}
function renderChatList() {
  const el = document.getElementById('chat-list');
  if (!el) return;
  const searchEl = document.getElementById('chat-search');
  const q = (searchEl ? searchEl.value : '').trim().toLowerCase();
  const filtered = q
    ? chats.filter(c => (c.title || '').toLowerCase().includes(q) ||
        (Array.isArray(c.messages) && c.messages.some(m => (m.content || '').toLowerCase().includes(q))))
    : chats;
  if (!filtered.length) {
    el.innerHTML = `<div class="sb-empty">${q ? 'No matching chats.' : 'No saved chats yet.'}</div>`;
    return;
  }
  el.innerHTML = filtered.map(c => {
    const cls = c.id === activeChatId ? 'ci active' : 'ci';
    const last = getChatLastModel(c);
    const all = Array.isArray(c.models) && c.models.length ? c.models : (c.startedModel ? [c.startedModel] : []);
    const ordered = last ? [last, ...all.filter(m => m !== last)] : all;
    const badges = ordered.map(m => {
      const isLast = (m === last);
      const tip = isLast ? ('Last used: ' + m) : (m === c.startedModel ? ('Started with: ' + m) : ('Also used: ' + m));
      return `<span class="ci-m${isLast ? ' last' : ''}" title="${esc(tip)}">${esc(m)}</span>`;
    }).join('');
    const cnt = Array.isArray(c.messages) ? c.messages.length : 0;
    return `<div class="${cls}" onclick="openChat('${esc(c.id)}')">`
      + `<div class="ci-top"><span class="ci-title" title="${esc(c.title)}">${esc(c.title)}</span>`
      + `<div class="ci-actions">`
      + `<button class="ci-act" type="button" title="Rename chat" onclick="renameChat('${esc(c.id)}',event)">&#9998;</button>`
      + `<button class="ci-act" type="button" title="Export Markdown" onclick="exportChatMd('${esc(c.id)}',event)">&#8595;</button>`
      + `<button class="ci-act del" type="button" title="Delete chat" onclick="deleteChat('${esc(c.id)}',event)">&times;</button>`
      + `</div></div>`
      + (badges ? `<div class="ci-models">${badges}</div>` : '')
      + `<div class="ci-meta">${cnt} msg${cnt === 1 ? '' : 's'} &middot; ${fmtChatTime(c.updatedAt || c.createdAt)}</div>`
      + `</div>`;
  }).join('');
}
function renameChat(id, ev) {
  if (ev) ev.stopPropagation();
  const c = chats.find(x => x.id === id);
  if (!c) return;
  const next = prompt('Rename chat:', c.title || '');
  if (next === null) return;
  const clean = next.trim().slice(0, 80);
  if (!clean) return;
  c.title = clean;
  c.updatedAt = Date.now();
  saveChats();
  renderChatList();
}
function exportChatMd(id, ev) {
  if (ev) ev.stopPropagation();
  const c = chats.find(x => x.id === id);
  if (!c) return;
  const lines = [`# ${c.title || 'Chat'}`, ''];
  if (c.models && c.models.length) lines.push(`> Models: ${c.models.join(', ')}`, '');
  for (const m of (c.messages || [])) {
    const who = m.role === 'user' ? 'User' : (m.model || 'Assistant');
    lines.push(`## ${who}`, '', m.content || '', '');
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = ((c.title || 'chat').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'chat') + '.md';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function switchToChatModel(chatId) {
  const c = chats.find(x => x.id === chatId);
  if (!c || isBusy || isGenerating) return;
  const r = resolveModelRef(c.lastModelRef, getChatLastModel(c));
  if (!r) { openModelBrowser(); return; }
  if (r.kind === 'preset') loadPreset(r.id, { assignToChat: false });
  else loadLocal(r.file, { assignToChat: false });
}
function updateChatModelBar() {
  const bar = document.getElementById('chat-model-bar');
  if (!bar) return;
  bar.className = '';
  if (lastDlState && lastDlState.busy) {
    bar.className = 'busy';
    bar.style.display = 'flex';
    const pct = lastDlState.phase === 'downloading' ? ` (${(lastDlState.percent || 0).toFixed(0)}%)` : '';
    bar.innerHTML = `<span>${esc(lastDlState.message || 'Switching model...')}${pct}</span>`;
    return;
  }
  const c = chats.find(x => x.id === activeChatId);
  const last = getChatLastModel(c);
  if (!c || !last) { bar.style.display = 'none'; return; }
  const ref = resolveModelRef(c.lastModelRef, last);
  if (isRefActive(ref || c.lastModelRef, last)) {
    bar.style.display = 'none';
    return;
  }
  const dis = (isBusy || isGenerating) ? 'disabled' : '';
  const cur = activeModelName || 'none';
  let actBtn = '';
  if (ref) {
    const lbl = ref.downloaded ? ('Switch to ' + last) : ('Download ' + last);
    actBtn = `<button type="button" class="bar-btn" ${dis} onclick="switchToChatModel('${esc(c.id)}')">${esc(lbl)}</button>`;
  } else {
    actBtn = `<button type="button" class="bar-btn sec" ${dis} onclick="openModelBrowser()">Find Model</button>`;
  }
  bar.style.display = 'flex';
  bar.innerHTML = `<span>Last used: <strong>${esc(last)}</strong> &middot; Active: <strong>${esc(cur)}</strong></span>`
    + actBtn
    + `<button type="button" class="bar-btn sec" ${dis} onclick="openModelBrowser()">Change Model</button>`;
}
async function openChat(id) {
  if (isGenerating) return;
  const c = chats.find(x => x.id === id);
  if (!c) return;
  activeChatId = c.id;
  history = c.messages.slice();
  renderChatMessages();
  renderChatList();
  updateChatModelBar();
  if (window.innerWidth <= 900) document.getElementById('sidebar').classList.add('hidden');
  await fetch('/api/reset', { method: 'POST' }).catch(() => {});
  if (getSettings().autosw && !isBusy && !isGenerating) {
    const last = getChatLastModel(c);
    const ref = resolveModelRef(c.lastModelRef, last);
    if (ref && ref.downloaded && !isRefActive(ref, last)) {
      switchToChatModel(c.id);
    }
  }
}
async function deleteChat(id, ev) {
  if (ev) ev.stopPropagation();
  if (isGenerating) return;
  chats = chats.filter(x => x.id !== id);
  if (activeChatId === id) {
    activeChatId = null;
    history = [];
    chat.innerHTML = '';
    await fetch('/api/reset', { method: 'POST' }).catch(() => {});
  }
  saveChats();
  renderChatList();
  updateChatModelBar();
}
async function startNewChat() {
  if (isGenerating) return;
  activeChatId = null;
  history = [];
  chat.innerHTML = '';
  pendingAttachments = [];
  renderAttachStrip();
  updateVisionWarnBar();
  renderChatList();
  updateChatModelBar();
  await fetch('/api/reset', { method: 'POST' }).catch(() => {});
}

loadSettings();
loadChats();
refreshInfo();
