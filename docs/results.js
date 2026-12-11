/* Interactive 252-Session Equity & Drawdown Explorer + Tabs + Lightbox + BibTeX Copy */
(() => {
  const data = window.STUDY_DATA;
  if (!data) return;

  const svg = document.getElementById('wealth-svg');
  const togglesEl = document.getElementById('series-toggles');
  const readoutBody = document.getElementById('readout-tbody');
  const dateBadge = document.getElementById('inspect-date');
  const modeButtons = document.querySelectorAll('.mode-tab');

  let currentMode = 'exploratory';
  let hiddenIds = new Set();
  let inspectIndex = data.dates.length - 1;

  function computeDrawdown(navArr) {
    let peak = -Infinity;
    return navArr.map(v => {
      if (v > peak) peak = v;
      return ((v / peak) - 1) * 100;
    });
  }

  // Precompute running drawdowns
  data.benchmark.dd = computeDrawdown(data.benchmark.nav);
  data.frozen.forEach(s => { s.dd = computeDrawdown(s.nav); });
  data.exploratory.forEach(s => { s.dd = computeDrawdown(s.nav); });

  function activeSeriesList() {
    if (currentMode === 'frozen') {
      return [...data.frozen, data.benchmark];
    }
    if (currentMode === 'exploratory') {
      return [...data.exploratory, data.benchmark];
    }
    // Compare both frontiers
    return [
      data.exploratory[0], // 25% LGB + 75% Mom (+9.84%)
      data.exploratory[1], // 25% MASTER + 75% Mom (+8.71%)
      data.exploratory[2], // 75% Mom + 25% LowVol (+8.47%)
      data.frozen[1],      // 50:50 Frozen Blend (-0.04%)
      data.frozen[0],      // Frozen LGB Rank (-0.33%)
      data.benchmark,
    ];
  }

  function fmtSigned(num, digits = 2) {
    const s = Math.abs(num).toFixed(digits);
    return (num >= 0 ? '+' : '−') + s;
  }

  function fmtMoney(num) {
    return num.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function renderChips() {
    togglesEl.replaceChildren();
    for (const s of activeSeriesList()) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'series-chip' + (hiddenIds.has(s.id) ? ' muted' : '');
      const sw = document.createElement('span');
      sw.className = 'chip-swatch';
      sw.style.background = s.color;
      const txt = document.createElement('span');
      txt.textContent = `${s.name} (${fmtSigned(s.returnPct)}%)`;
      btn.append(sw, txt);
      btn.addEventListener('click', () => {
        if (hiddenIds.has(s.id)) hiddenIds.delete(s.id);
        else hiddenIds.add(s.id);
        renderChips();
        renderChart();
        renderReadout();
      });
      togglesEl.append(btn);
    }
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  function renderChart() {
    const W = 940;
    const H = 415;
    const padL = 64;
    const padR = 22;
    const navTop = 16;
    const navH = 216;
    const ddTop = 264;
    const ddH = 122;
    const plotW = W - padL - padR;

    const visible = activeSeriesList().filter(s => !hiddenIds.has(s.id));
    const n = data.dates.length;
    const xAt = i => padL + (i / (n - 1)) * plotW;

    let minNav = 88000, maxNav = 135000;
    if (visible.length) {
      const allVals = visible.flatMap(s => s.nav);
      minNav = Math.min(88000, Math.floor(Math.min(...allVals) / 2000) * 2000);
      maxNav = Math.max(115000, Math.ceil(Math.max(...allVals) / 5000) * 5000);
    }
    const yNav = v => navTop + navH - ((v - minNav) / (maxNav - minNav)) * navH;
    const minDD = -21.0;
    const yDD = v => ddTop + ((0 - v) / (0 - minDD)) * ddH;

    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.replaceChildren();

    // Gridlines for NAV
    const navStep = (maxNav - minNav) > 36000 ? 10000 : 5000;
    for (let v = Math.ceil(minNav / navStep) * navStep; v <= maxNav; v += navStep) {
      const y = yNav(v);
      svg.append(svgEl('line', {
        x1: padL, y1: y, x2: W - padR, y2: y,
        stroke: v === 100000 ? '#94a3b8' : '#e2e8f0',
        'stroke-width': v === 100000 ? 1.1 : 0.8,
        'stroke-dasharray': v === 100000 ? '4,3' : '2,3'
      }));
      const lbl = svgEl('text', {
        x: padL - 8, y: y + 4, 'text-anchor': 'end',
        fill: '#475569', 'font-size': '11', 'font-family': 'Inter, sans-serif'
      });
      lbl.textContent = (v / 1000).toFixed(0) + 'k';
      svg.append(lbl);
    }

    // Gridlines for Drawdown
    for (const dv of [0, -5, -10, -15, -20]) {
      const y = yDD(dv);
      svg.append(svgEl('line', {
        x1: padL, y1: y, x2: W - padR, y2: y,
        stroke: dv === 0 ? '#94a3b8' : '#e2e8f0',
        'stroke-width': 0.8,
        'stroke-dasharray': dv === 0 ? '' : '2,3'
      }));
      const lbl = svgEl('text', {
        x: padL - 8, y: y + 4, 'text-anchor': 'end',
        fill: '#475569', 'font-size': '11', 'font-family': 'Inter, sans-serif'
      });
      lbl.textContent = dv + '%';
      svg.append(lbl);
    }

    // Panel axis labels
    const navTitle = svgEl('text', {
      x: padL + 4, y: navTop + 12, fill: '#0f172a', 'font-size': '11.5', 'font-weight': '700'
    });
    navTitle.textContent = 'Cumulative Net Asset Value (CNY, initial 100,000)';
    svg.append(navTitle);

    const ddTitle = svgEl('text', {
      x: padL + 4, y: ddTop - 7, fill: '#0f172a', 'font-size': '11.5', 'font-weight': '700'
    });
    ddTitle.textContent = 'Running Underwater Drawdown (%)';
    svg.append(ddTitle);

    // X-axis date ticks
    const tickIndices = [0, 62, 124, 187, n - 1];
    for (const ti of tickIndices) {
      const x = xAt(ti);
      const anchor = ti === 0 ? 'start' : (ti === n - 1 ? 'end' : 'middle');
      const t = svgEl('text', {
        x, y: H - 8, 'text-anchor': anchor, fill: '#475569', 'font-size': '11'
      });
      t.textContent = data.dates[ti];
      svg.append(t);
    }

    // Plot curves
    for (const s of visible) {
      const navPts = s.nav.map((v, i) => `${xAt(i).toFixed(1)},${yNav(v).toFixed(1)}`).join(' ');
      const ddPts = s.dd.map((v, i) => `${xAt(i).toFixed(1)},${yDD(v).toFixed(1)}`).join(' ');
      const isStar = Boolean(s.star) || s.id === 'repaired' || s.id === 'fusion';
      const common = {
        fill: 'none',
        stroke: s.color,
        'stroke-width': isStar ? 2.25 : 1.55,
        'stroke-linejoin': 'round',
        'stroke-linecap': 'round'
      };
      if (s.dash) common['stroke-dasharray'] = s.dash;
      else if (s.id.includes('momentum')) common['stroke-dasharray'] = '6,3';

      svg.append(svgEl('polyline', { ...common, points: navPts }));
      svg.append(svgEl('polyline', { ...common, 'stroke-width': isStar ? 1.8 : 1.3, points: ddPts }));
    }

    // Interactive Crosshair Line & Dots
    const cx = xAt(inspectIndex);
    svg.append(svgEl('line', {
      id: 'crosshair-line',
      x1: cx, y1: navTop, x2: cx, y2: ddTop + ddH,
      stroke: '#0f172a', 'stroke-width': 1, 'stroke-dasharray': '3,3', opacity: 0.55
    }));

    for (const s of visible) {
      svg.append(svgEl('circle', {
        cx, cy: yNav(s.nav[inspectIndex]), r: 3.8,
        fill: s.color, stroke: '#ffffff', 'stroke-width': 1.3
      }));
      svg.append(svgEl('circle', {
        cx, cy: yDD(s.dd[inspectIndex]), r: 3.2,
        fill: s.color, stroke: '#ffffff', 'stroke-width': 1.1
      }));
    }

    // Transparent pointer capture overlay
    const hit = svgEl('rect', {
      x: padL, y: navTop, width: plotW, height: ddTop + ddH - navTop,
      fill: 'transparent'
    });
    const onMove = clientX => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (svgX - padL) / plotW));
      const idx = Math.round(ratio * (n - 1));
      if (idx !== inspectIndex) {
        inspectIndex = idx;
        renderChart();
        renderReadout();
      }
    };
    hit.addEventListener('mousemove', e => onMove(e.clientX));
    hit.addEventListener('touchmove', e => {
      if (e.touches.length) onMove(e.touches[0].clientX);
    }, { passive: true });
    svg.append(hit);
  }

  function renderReadout() {
    const dt = data.dates[inspectIndex];
    dateBadge.textContent = `Session ${inspectIndex + 1} / ${data.dates.length} · ${dt}`;
    const benchRet = (data.benchmark.nav[inspectIndex] / 100000 - 1) * 100;

    readoutBody.replaceChildren();
    for (const s of activeSeriesList()) {
      if (hiddenIds.has(s.id)) continue;
      const navVal = s.nav[inspectIndex];
      const retVal = (navVal / 100000 - 1) * 100;
      const exVal = s.id === 'csi300_tr' ? 0 : (retVal - benchRet);
      const ddVal = s.dd[inspectIndex];

      const tr = document.createElement('tr');
      if (s.star) tr.className = 'star-row';

      const tdName = document.createElement('td');
      const dot = document.createElement('span');
      dot.className = 'chip-swatch';
      dot.style.background = s.color;
      dot.style.marginRight = '7px';
      tdName.append(dot, document.createTextNode(s.name));

      const tdNav = document.createElement('td');
      tdNav.textContent = 'CNY ' + fmtMoney(navVal);

      const tdRet = document.createElement('td');
      tdRet.className = retVal >= 0 ? 'pos-val' : 'neg-val';
      tdRet.textContent = fmtSigned(retVal) + '%';

      const tdEx = document.createElement('td');
      tdEx.className = exVal >= 0 ? 'pos-val' : 'neg-val';
      tdEx.textContent = s.id === 'csi300_tr' ? '0.00 pp' : (fmtSigned(exVal) + ' pp');

      const tdDD = document.createElement('td');
      tdDD.textContent = Math.abs(ddVal).toFixed(2) + '%';

      const tdFullMDD = document.createElement('td');
      tdFullMDD.textContent = s.mddPct.toFixed(2) + '%';

      tr.append(tdName, tdNav, tdRet, tdEx, tdDD, tdFullMDD);
      readoutBody.append(tr);
    }
  }

  modeButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      currentMode = btn.dataset.protocol;
      hiddenIds.clear();
      modeButtons.forEach(b => b.classList.toggle('active', b === btn));
      renderChips();
      renderChart();
      renderReadout();
    });
  });

  renderChips();
  renderChart();
  renderReadout();

  // Deep-dive gallery tabs
  const gTabs = document.querySelectorAll('.gallery-tab');
  const gPanels = document.querySelectorAll('.gallery-panel');
  gTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.panel;
      gTabs.forEach(t => t.classList.toggle('active', t === tab));
      gPanels.forEach(p => p.classList.toggle('active', p.id === target));
    });
  });

  // Lightbox zoom on figures
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  document.querySelectorAll('.zoomable').forEach(img => {
    img.addEventListener('click', () => {
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      lightbox.classList.add('open');
    });
  });
  lightbox.addEventListener('click', () => lightbox.classList.remove('open'));
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') lightbox.classList.remove('open');
  });

  // One-click BibTeX copy
  const copyBtn = document.getElementById('copy-bibtex');
  const bibEl = document.getElementById('bibtex-source');
  if (copyBtn && bibEl) {
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(bibEl.textContent.trim());
        copyBtn.classList.add('copied');
        copyBtn.querySelector('span').textContent = 'Copied!';
        setTimeout(() => {
          copyBtn.classList.remove('copied');
          copyBtn.querySelector('span').textContent = 'Copy BibTeX';
        }, 2000);
      } catch (_) {}
    });
  }

  // Scroll-to-top visibility
  const scrollBtn = document.getElementById('scroll-top');
  window.addEventListener('scroll', () => {
    scrollBtn.classList.toggle('visible', window.scrollY > 360);
  }, { passive: true });
  scrollBtn.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
})();
