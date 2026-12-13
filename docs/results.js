(() => {
  const data = window.STUDY_DATA;
  const explorer = document.getElementById('explorer');

  if (data && data.dates.length) {
    const svg = document.getElementById('wealth-svg');
    const toggles = document.getElementById('series-toggles');
    const readout = document.getElementById('readout-tbody');
    const dateLabel = document.getElementById('inspect-date');
    const slider = document.getElementById('session-range');
    const replayButton = document.getElementById('replay-sessions');
    const protocolNote = document.getElementById('protocol-note');
    const modeButtons = document.querySelectorAll('[data-protocol]');
    const measureButtons = document.querySelectorAll('[data-measure]');
    const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
    const lastSession = data.dates.length - 1;
    const millisecondsPerSession = 12_000 / Math.max(1, lastSession);
    const initialAssets = data.benchmark.nav[0];
    const dateFormat = new Intl.DateTimeFormat('en-GB', {
      day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'
    });
    const moneyFormat = new Intl.NumberFormat('en-US', {
      minimumFractionDigits: 2, maximumFractionDigits: 2
    });
    const names = {
      repaired: 'LightGBM rank', fusion: '50:50 blend', master: 'MASTER rank',
      price_head: 'LightGBM price', momentum20: '20-day momentum',
      lgb_mom75: 'Momentum + LightGBM', master12_mom75: 'Momentum + MASTER',
      mom75_lowvol25: 'Momentum + low volatility',
      mom75_lowvol25_bearhalf: 'Low volatility (half-risk)', exp_momentum20: '20-day momentum',
      csi300_tr: 'CSI 300 Total Return'
    };
    const colors = {
      repaired: '#1e715b', momentum20: '#a36327', csi300_tr: '#647990',
      lgb_mom75: '#1e715b', master12_mom75: '#934b6d', mom75_lowvol25: '#325c95'
    };

    let protocol = 'frozen';
    let measure = 'nav';
    let selection = lastSession;
    let shown = new Set();
    let geometry = null;
    let markerLayer = null;
    let playbackFrame = null;
    let paused = false;

    for (const series of [...data.frozen, ...data.exploratory, data.benchmark]) {
      let peak = series.nav[0];
      series.dd = series.nav.map(value => {
        peak = Math.max(peak, value);
        return (value / peak - 1) * 100;
      });
    }

    function available() {
      return [...data[protocol], data.benchmark];
    }

    function visible() {
      return available().filter(series => shown.has(series.id));
    }

    function swatch(color) {
      const span = document.createElement('span');
      span.className = 'swatch';
      span.style.background = color;
      span.setAttribute('aria-hidden', 'true');
      return span;
    }

    function seriesColor(series) {
      return colors[series.id] || series.color;
    }

    function svgElement(tag, attributes, content) {
      const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
      for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
      if (content !== undefined) element.textContent = content;
      return element;
    }

    function revealPlot(paths, clipRect, width) {
      const duration = 950;
      const start = performance.now();
      const finish = () => paths.removeAttribute('clip-path');
      paths.setAttribute('clip-path', 'url(#plot-reveal)');
      clipRect.setAttribute('width', 0);
      // A background tab may delay animation frames. Always leave a complete chart.
      window.setTimeout(finish, duration);
      function frame(now) {
        if (!paths.isConnected || !paths.hasAttribute('clip-path')) return;
        const progress = Math.min(1, (now - start) / duration);
        if (motionPreference.matches || progress >= 1) {
          finish();
          return;
        }
        clipRect.setAttribute('width', width * (1 - (1 - progress) ** 2));
        requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    }

    function renderChart(reveal = false) {
      const assets = measure === 'nav';
      const width = Math.max(220, Math.round(svg.clientWidth));
      const compact = width < 540;
      const height = compact ? 238 : 312;
      const left = compact ? 43 : 53;
      const right = width - 16;
      const top = 31;
      const bottom = height - 31;
      const values = available().flatMap(series => series[measure]);
      const step = assets ? 10000 : 5;
      const low = Math.floor(Math.min(...values) / step) * step;
      const high = assets ? Math.ceil(Math.max(...values) / step) * step : 0;
      const x = index => left + (index / lastSession) * (right - left);
      const y = value => bottom - (value - low) / (high - low) * (bottom - top);

      geometry = { width, left, right, top, bottom, x, y };
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('aria-label', assets ? 'Daily net asset values in CNY' : 'Daily drawdown from peak assets in percent');
      svg.replaceChildren();
      svg.append(svgElement('text', { x: 0, y: 16, class: 'axis-title' }, assets ? 'Net assets (CNY)' : 'Drawdown (%)'));

      for (let tick = low; tick <= high; tick += step) {
        const emphasis = tick === (assets ? initialAssets : 0);
        const position = y(tick);
        svg.append(svgElement('line', {
          x1: left, x2: right, y1: position, y2: position,
          class: emphasis ? 'gridline reference' : 'gridline'
        }));
        svg.append(svgElement('text', { x: left - 8, y: position + 4, 'text-anchor': 'end' },
          assets ? `${tick / 1000}k` : `${tick}%`));
      }

      const dateTicks = compact ? [0, 126, lastSession] : [0, 62, 124, 187, lastSession];
      for (const index of dateTicks) {
        const anchor = index === 0 ? 'start' : index === lastSession ? 'end' : 'middle';
        const date = new Date(data.dates[index] + 'T00:00:00Z');
        const label = date.toLocaleDateString('en-GB', { month: 'short', year: 'numeric', timeZone: 'UTC' });
        svg.append(svgElement('text', { x: x(index), y: height - 10, 'text-anchor': anchor }, label));
      }

      // Reveal the plotted samples without interpolating or altering the data.
      const defs = svgElement('defs', {});
      const clip = svgElement('clipPath', { id: 'plot-reveal' });
      const clipRect = svgElement('rect', {
        x: left - 2, y: top - 2, width: right - left + 4, height: bottom - top + 4
      });
      clip.append(clipRect);
      defs.append(clip);
      const gradient = svgElement('linearGradient', {
        id: 'portfolio-wash', gradientUnits: 'userSpaceOnUse',
        x1: 0, x2: 0, y1: top, y2: bottom
      });
      gradient.append(
        svgElement('stop', { 'stop-color': '#309976', 'stop-opacity': .22 }),
        svgElement('stop', { offset: '100%', 'stop-color': '#309976', 'stop-opacity': .025 })
      );
      defs.append(gradient);
      svg.append(defs);

      const paths = svgElement('g', {});
      const selectedSeries = visible();
      const primaryId = protocol === 'frozen' ? 'repaired' : 'lgb_mom75';
      const primary = selectedSeries.find(series => series.id === primaryId);
      if (assets && primary) {
        const points = primary.nav.map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`);
        paths.append(svgElement('polygon', {
          points: [`${left},${bottom}`, ...points, `${right},${bottom}`].join(' '),
          fill: 'url(#portfolio-wash)'
        }));
      }
      for (const series of selectedSeries) {
        const points = series[measure].map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`);
        paths.append(svgElement('polyline', {
          points: points.join(' '), fill: 'none', stroke: seriesColor(series),
          'stroke-width': series.id === primaryId ? 2.45 : 1.75,
          'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-dasharray': series.dash || ''
        }));
      }
      svg.append(paths);
      if (reveal && !motionPreference.matches) revealPlot(paths, clipRect, right - left + 4);
      markerLayer = svgElement('g', {});
      svg.append(markerLayer);
      renderMarker();
    }

    function renderMarker() {
      const { x, y, top, bottom } = geometry;
      const mark = x(selection);
      const cursor = svgElement('line', { x1: mark, x2: mark, y1: top, y2: bottom, class: 'cursor' });
      markerLayer.replaceChildren(cursor);
      for (const series of visible()) {
        markerLayer.append(svgElement('circle', {
          cx: mark, cy: y(series[measure][selection]), r: 4,
          fill: seriesColor(series), stroke: '#fff', 'stroke-width': 1.5
        }));
      }
    }

    function renderReadout() {
      const date = new Date(data.dates[selection] + 'T00:00:00Z');
      const label = dateFormat.format(date);
      slider.value = String(selection);
      slider.setAttribute('aria-valuetext', label);
      dateLabel.textContent = label;
      readout.replaceChildren();

      for (const series of visible()) {
        const nav = series.nav[selection];
        const net = (nav / initialAssets - 1) * 100;
        const tr = document.createElement('tr');
        const name = document.createElement('th');
        name.scope = 'row';
        const marker = document.createElement('span');
        marker.className = 'row-label';
        marker.append(swatch(seriesColor(series)), names[series.id]);
        name.append(marker);
        tr.append(name);
        const direction = net < 0 ? '−' : net > 0 ? '+' : '';
        for (const value of [moneyFormat.format(nav), `${direction}${Math.abs(net).toFixed(2)}%`, Math.abs(series.dd[selection]).toFixed(2) + '%']) {
          const cell = document.createElement('td');
          cell.textContent = value;
          tr.append(cell);
        }
        readout.append(tr);
      }
    }

    function renderToggles() {
      toggles.replaceChildren();
      for (const series of available()) {
        const button = document.createElement('button');
        button.type = 'button';
        button.setAttribute('aria-pressed', String(shown.has(series.id)));
        button.append(swatch(seriesColor(series)), names[series.id]);
        button.addEventListener('click', () => {
          if (shown.has(series.id) && shown.size === 1) return;
          if (shown.has(series.id)) shown.delete(series.id);
          else shown.add(series.id);
          button.setAttribute('aria-pressed', String(shown.has(series.id)));
          renderChart();
          renderReadout();
        });
        toggles.append(button);
      }
    }

    function chooseProtocol(value) {
      protocol = value;
      shown = new Set(value === 'frozen'
        ? ['repaired', 'momentum20', data.benchmark.id]
        : ['lgb_mom75', 'master12_mom75', 'mom75_lowvol25']);
      protocolNote.hidden = protocol === 'frozen';
      for (const button of modeButtons) button.setAttribute('aria-pressed', String(button.dataset.protocol === value));
      renderToggles();
      renderChart(true);
      renderReadout();
    }

    function inspect(index) {
      if (selection === index) return;
      selection = index;
      renderMarker();
      renderReadout();
    }

    function stopPlayback(allowResume = false) {
      if (playbackFrame !== null) cancelAnimationFrame(playbackFrame);
      playbackFrame = null;
      paused = allowResume;
      replayButton.textContent = paused ? 'Resume' : 'Replay';
    }

    function startPlayback() {
      const firstSession = paused ? selection : 0;
      const start = performance.now();
      paused = false;
      replayButton.textContent = 'Pause';
      inspect(firstSession);
      function playFrame(now) {
        const elapsed = Math.max(0, now - start);
        const nextSession = Math.min(lastSession, firstSession + Math.floor(elapsed / millisecondsPerSession));
        inspect(nextSession);
        if (nextSession === lastSession) {
          stopPlayback();
        } else {
          playbackFrame = requestAnimationFrame(playFrame);
        }
      }
      playbackFrame = requestAnimationFrame(playFrame);
    }

    slider.max = String(lastSession);
    slider.addEventListener('pointerdown', () => stopPlayback());
    slider.addEventListener('input', () => {
      stopPlayback();
      inspect(slider.valueAsNumber);
    });
    replayButton.addEventListener('click', () => {
      if (playbackFrame === null) startPlayback();
      else stopPlayback(true);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && playbackFrame !== null) stopPlayback(true);
    });
    function inspectPointer(event) {
      if (!geometry) return;
      const rect = svg.getBoundingClientRect();
      const location = (event.clientX - rect.left) / rect.width * geometry.width;
      const fraction = (location - geometry.left) / (geometry.right - geometry.left);
      inspect(Math.round(Math.max(0, Math.min(1, fraction)) * lastSession));
    }
    svg.addEventListener('pointermove', event => {
      if (event.pointerType === 'mouse' && playbackFrame === null) {
        if (paused) stopPlayback();
        inspectPointer(event);
      }
    });
    svg.addEventListener('click', event => {
      stopPlayback();
      inspectPointer(event);
    });
    const settings = toggles.closest('details');
    settings.addEventListener('keydown', event => {
      if (event.key !== 'Escape') return;
      settings.open = false;
      settings.querySelector('summary').focus();
    });
    document.addEventListener('click', event => {
      if (!settings.contains(event.target)) settings.open = false;
    });
    for (const button of modeButtons) button.addEventListener('click', () => chooseProtocol(button.dataset.protocol));
    for (const button of measureButtons) {
      button.addEventListener('click', () => {
        measure = button.dataset.measure;
        for (const control of measureButtons) control.setAttribute('aria-pressed', String(control === button));
        renderChart(true);
      });
    }
    new ResizeObserver(() => {
      const width = Math.max(220, Math.round(svg.clientWidth));
      if (geometry && width !== geometry.width) renderChart();
    }).observe(svg);
    explorer.hidden = false;
    document.querySelector('.measure-toggle').hidden = false;
    chooseProtocol('frozen');
  }

  const dialog = document.getElementById('figure-dialog');
  const dialogImage = document.getElementById('dialog-image');
  if (typeof dialog.showModal === 'function') {
    for (const link of document.querySelectorAll('.figure-link')) {
      link.addEventListener('click', event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        dialogImage.src = link.href;
        dialogImage.alt = link.querySelector('img').alt;
        dialog.showModal();
      });
    }
  }

  const copy = document.getElementById('copy-bibtex');
  if (navigator.clipboard) {
    copy.hidden = false;
    copy.addEventListener('click', async () => {
      try {
        const citation = document.getElementById('bibtex-source').textContent.trim();
        await navigator.clipboard.writeText(citation);
        copy.textContent = 'Copied';
      } catch {
        copy.textContent = 'Select and copy below';
      }
    });
  }
})();
