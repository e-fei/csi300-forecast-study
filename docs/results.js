(() => {
  const data = window.STUDY_DATA;
  const explorer = document.getElementById('explorer');

  if (data && data.dates.length) {
    const svg = document.getElementById('wealth-svg');
    const toggles = document.getElementById('series-toggles');
    const readout = document.getElementById('readout-tbody');
    const dateLabel = document.getElementById('inspect-date');
    const slider = document.getElementById('session-range');
    const protocolNote = document.getElementById('protocol-note');
    const modeButtons = document.querySelectorAll('[data-protocol]');
    const measureButtons = document.querySelectorAll('[data-measure]');
    const lastSession = data.dates.length - 1;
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

    let protocol = 'frozen';
    let measure = 'nav';
    let selection = lastSession;
    let shown = new Set();
    let geometry = null;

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

    function svgElement(tag, attributes, content) {
      const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
      for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
      if (content !== undefined) element.textContent = content;
      return element;
    }

    function renderChart() {
      const assets = measure === 'nav';
      const width = Math.max(260, Math.round(svg.clientWidth));
      const compact = width < 540;
      const height = compact ? 226 : 304;
      const left = compact ? 43 : 53;
      const right = width - 16;
      const top = 32;
      const bottom = height - 33;
      const values = available().flatMap(series => series[measure]);
      const step = assets ? 10000 : 5;
      const low = Math.floor(Math.min(...values) / step) * step;
      const high = assets ? Math.ceil(Math.max(...values) / step) * step : 0;
      const x = index => left + (index / lastSession) * (right - left);
      const y = value => bottom - (value - low) / (high - low) * (bottom - top);

      geometry = { width, left, right };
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

      for (const series of visible()) {
        const points = series[measure].map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`);
        svg.append(svgElement('polyline', {
          points: points.join(' '), fill: 'none', stroke: series.color,
          'stroke-width': series === data.benchmark ? 1.5 : 1.9,
          'stroke-linejoin': 'round', 'stroke-dasharray': series.dash || ''
        }));
      }
      svg.append(svgElement('line', { x1: x(selection), x2: x(selection), y1: top, y2: bottom, class: 'cursor' }));
      for (const series of visible()) {
        svg.append(svgElement('circle', {
          cx: x(selection), cy: y(series[measure][selection]), r: 3.5,
          fill: series.color, stroke: '#fff', 'stroke-width': 1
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
        marker.append(swatch(series.color), names[series.id]);
        name.append(marker);
        tr.append(name);
        for (const value of [moneyFormat.format(nav), `${net < 0 ? '−' : '+'}${Math.abs(net).toFixed(2)}%`, Math.abs(series.dd[selection]).toFixed(2) + '%']) {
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
        button.append(swatch(series.color), names[series.id]);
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
      renderChart();
      renderReadout();
    }

    function inspect(index) {
      if (selection === index) return;
      selection = index;
      renderChart();
      renderReadout();
    }

    slider.max = String(lastSession);
    slider.addEventListener('input', () => inspect(slider.valueAsNumber));
    function inspectPointer(event) {
      if (!geometry) return;
      const rect = svg.getBoundingClientRect();
      const location = (event.clientX - rect.left) / rect.width * geometry.width;
      const fraction = (location - geometry.left) / (geometry.right - geometry.left);
      inspect(Math.round(Math.max(0, Math.min(1, fraction)) * lastSession));
    }
    svg.addEventListener('pointermove', event => {
      if (event.pointerType === 'mouse') inspectPointer(event);
    });
    svg.addEventListener('click', inspectPointer);
    for (const button of modeButtons) button.addEventListener('click', () => chooseProtocol(button.dataset.protocol));
    for (const button of measureButtons) {
      button.addEventListener('click', () => {
        measure = button.dataset.measure;
        for (const control of measureButtons) control.setAttribute('aria-pressed', String(control === button));
        renderChart();
      });
    }
    window.addEventListener('resize', renderChart);
    svg.classList.add('explorer-chart');
    explorer.hidden = false;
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
