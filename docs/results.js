(() => {
  const data = window.STUDY_DATA;
  const explorer = document.getElementById('explorer');

  const $ = selector => document.querySelector(selector);
  const theme = $('#theme');
  const menu = $('#menu');
  const nav = $('#navigation');
  const dark = () => document.documentElement.dataset.theme === 'dark';
  function setMenu(open) {
    menu.setAttribute('aria-expanded', String(open));
    nav.classList.toggle('open', open);
  }
  menu.addEventListener('click', () => setMenu(!nav.classList.contains('open')));
  document.addEventListener('click', e => {
    if (!menu.contains(e.target)) setMenu(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && nav.classList.contains('open')) {
      setMenu(false);
      menu.focus();
    }
  });
  function themeLabel() {
    theme.setAttribute('aria-label', dark() ? 'Switch to light mode' : 'Switch to dark mode');
  }
  themeLabel();
  theme.addEventListener('click', () => {
    document.documentElement.dataset.theme = dark() ? 'light' : 'dark';
    try { localStorage.setItem('csi-theme', document.documentElement.dataset.theme) } catch {}
    themeLabel();
  });

  if (data && data.dates.length) {
    const legend = $('#legend');
    const quote = $('#cursor-quote');
    const summary = $('#summary-body');
    const summaryURL = $('#summary-link');
    const svg = document.getElementById('wealth-svg');
    const toggles = document.getElementById('series-toggles');
    const readout = document.getElementById('readout-tbody');
    const dateLabel = document.getElementById('inspect-date');
    const traceDate = document.getElementById('trace-date');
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
    const palette = {
      repaired: ['#245cea','#77a0ff'], momentum20: ['#af6806','#ffba59'],
      exp_momentum20: ['#af6806','#ffba59'], csi300_tr: ['#65738d','#a8b5d0'],
      lgb_mom75: ['#245cea','#77a0ff'], master12_mom75: ['#854ac2','#d39aff'],
      mom75_lowvol25: ['#008574','#4cdbc3'], mom75_lowvol25_bearhalf: ['#c24164','#fc859b'],
      fusion: ['#008574','#4cdbc3'], master: ['#854ac2','#d39aff'], price_head: ['#c24164','#fc859b']
    };
    const signed = (v, suffix = '%') => (v < 0 ? '−' : v > 0 ? '+' : '') + Math.abs(v).toFixed(2) + suffix;
    const dates = data.dates.map(s => dateFormat.format(new Date(s+'T00:00:00Z')));
    const frozenSelections = ['repaired',data.benchmark.id];
    const explorations = ['lgb_mom75','master12_mom75','mom75_lowvol25',data.benchmark.id];
    let protocol = 'frozen';
    let measure = 'ret';
    let selection = lastSession;
    let shown = new Set();
    let geometry = null;
    let markerLayer = null;
    let playbackFrame = null;
    let paused = false;

    for (const series of [...data.frozen, ...data.exploratory, data.benchmark]) {
      series.ret = series.nav.map(v => (v / initialAssets - 1) * 100);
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
      return palette[series.id]?.[dark() ? 1 : 0] || series.color;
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
      const height = compact ? 232 : 306;
      const left = compact ? 37 : 52;
      const right = width - 16;
      const top = 27;
      const bottom = height - 31;
      const values = visible().flatMap(series => series[measure]);
      const spread = Math.max(...values) - Math.min(...values);
      const step = (assets ? [1000, 2000, 2500, 5000, 10000, 20000] : [1, 2, 2.5, 5, 10, 20])
        .find(v => v >= spread/(compact ? 5 : 6)) || (assets ? 20000 : 20);
      const low = Math.floor(Math.min(...values) / step) * step;
      const high = Math.max(low + step, Math.ceil(Math.max(...values) / step) * step);
      const x = index => left + (index / lastSession) * (right - left);
      const y = value => bottom - (value - low) / (high - low) * (bottom - top);

      geometry = { width, left, right, top, bottom, x, y };
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('aria-label', assets ? 'Daily net assets in CNY' :
        measure === 'dd' ? 'Drawdown from peak assets' : 'Cumulative return since 10 October 2025');
      svg.replaceChildren();
      if (protocol === 'frozen' && measure === 'dd' && shown.has('repaired')) {
        const start = data.dates.indexOf('2025-10-27');
        const end = data.dates.indexOf('2026-06-30');
        svg.append(svgElement('rect', {
          x: x(start), y: top, width: x(end)-x(start), height: bottom-top, fill: '#5882ee', opacity: .075
        }));
      }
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

      const firstInMonth = month => Math.max(0, data.dates.findIndex(d => d.startsWith('2026-' + month)));
      const dateTicks = compact ? [0, firstInMonth('04'), lastSession] :
        [0, firstInMonth('01'), firstInMonth('04'), firstInMonth('07'), lastSession];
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
        svgElement('stop', { 'stop-color': '#337cff', 'stop-opacity': .21 }),
        svgElement('stop', { offset: '100%', 'stop-color': '#337cff', 'stop-opacity': .006 })
      );
      defs.append(gradient);
      svg.append(defs);

      const paths = svgElement('g', {});
      const selectedSeries = visible();
      const primaryId = protocol === 'frozen' ? 'repaired' : 'lgb_mom75';
      const primary = selectedSeries.find(series => series.id === primaryId);
      if (primary) {
        const points = primary[measure].map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`);
        paths.append(svgElement('polygon', {
          points: [`${left},${measure==='dd'?top:bottom}`, ...points, `${right},${measure==='dd'?top:bottom}`].join(' '),
          fill: 'url(#portfolio-wash)'
        }));
      }
      for (const series of [...selectedSeries].reverse()) {
        const points = series[measure].map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`);
        paths.append(svgElement('polyline', {
          points: points.join(' '), fill: 'none', stroke: seriesColor(series),
          'stroke-width': series.id === primaryId ? 2.45 : 1.75,
          'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-dasharray': series.dash || ''
        }));
      }
      svg.append(paths);
      if (reveal && playbackFrame === null && !motionPreference.matches) revealPlot(paths, clipRect, right - left + 4);
      markerLayer = svgElement('g', {});
      svg.append(markerLayer);
      renderMarker();
    }

    function renderMarker() {
      const { x, y, top, bottom } = geometry;
      const mark = x(selection);
      quote.hidden = selection === lastSession;
      quote.textContent = dates[selection];
      quote.style.left = Math.max(0, Math.min(geometry.width - 106, mark - 52)) + 'px';
      const cursor = svgElement('line', { x1: mark, x2: mark, y1: top, y2: bottom, class: 'cursor' });
      markerLayer.replaceChildren(cursor);
      for (const series of visible()) {
        markerLayer.append(svgElement('circle', {
          cx: mark, cy: y(series[measure][selection]), r: 4,
          fill: seriesColor(series), stroke: '#fff', 'stroke-width': 1.5
        }));
      }
    }

    function numberCell(row, value, className = '') {
      const td = row.insertCell();
      td.textContent = value;
      td.className = className;
      return td;
    }

    function seriesRow(body, series, showColor) {
      const row = body.insertRow();
      const head = document.createElement('th');
      head.scope = 'row';
      const label = document.createElement('span');
      label.className = 'row-label';
      if (showColor) label.append(swatch(seriesColor(series)));
      label.append(names[series.id]);
      head.append(label);
      row.append(head);
      return row;
    }

    function summaryTable() {
      summary.replaceChildren();
      for (const item of available()) {
        const row = seriesRow(summary,item,false);
        const mini = numberCell(row,'','mini');
        const spark = svgElement('svg',{viewBox:'0 0 115 27','aria-hidden':true});
        const lo = Math.min(...item.nav), span = Math.max(...item.nav) - lo || 1;
        const y = v => (25-23*(v-lo)/span).toFixed(2);
        spark.append(svgElement('line',{x1:1,x2:114,y1:y(initialAssets),y2:y(initialAssets),class:'baseline'}));
        const points = item.nav.map((v,i)=>[(1+i*113/lastSession).toFixed(2),y(v)].join(',')).join(' ');
        spark.append(svgElement('polyline',{points,fill:'none','stroke-linejoin':'round',stroke:seriesColor(item),'stroke-width':1.35}));
        mini.append(spark);
        numberCell(row,moneyFormat.format(item.endYuan),'value-col');
        numberCell(row,signed(item.returnPct),item.returnPct<0?'net down':'net up');
        numberCell(row,item===data.benchmark?'—':signed(item.excessPp,''));
        numberCell(row,item.mddPct.toFixed(2)+'%');
      }
      const frozen = protocol==='frozen';
      $('#frozen-finding').hidden=!frozen;
      $('#explore-finding').hidden=frozen;
      summaryURL.firstChild.textContent=frozen?'Source CSV':'All 9 in CSV';
      summaryURL.href='https://github.com/e-fei/csi300-forecast-study/blob/main/'+(frozen?
        'examples/five-accounts.csv':'evidence/master-explore-20261206-e/comparison.csv');
    }

    function renderReadout() {
      const label=dates[selection];
      slider.value=String(selection);
      slider.setAttribute('aria-valuetext',label);
      slider.style.setProperty('--fill',selection*100/lastSession+'%');
      dateLabel.textContent=label;
      dateLabel.dateTime=data.dates[selection];
      traceDate.hidden = protocol !== 'frozen' || !shown.has('repaired') || !window.CSI_REPLAY;
      traceDate.href = '#replay-' + data.dates[selection];
      traceDate.firstChild.textContent = 'Inspect LightGBM on ' + label;
      const selected=visible();
      if (legend.childElementCount!==selected.length || legend.dataset.ids!==selected.map(s=>s.id).join()) {
        legend.dataset.ids=selected.map(s=>s.id).join();
        legend.replaceChildren();
        readout.replaceChildren();
        for (const series of selected) {
          const entry=document.createElement('span');
          entry.append(swatch(seriesColor(series)), names[series.id], document.createElement('b'));
          legend.append(entry);
          const row=seriesRow(readout,series,true);
          for(let i=0;i<3;i++) numberCell(row,'');
        }
      }
      selected.forEach((series,i)=>{
        const nav = moneyFormat.format(series.nav[selection]);
        const ret = signed(series.ret[selection]);
        const dd = Math.abs(series.dd[selection]).toFixed(2)+'%';
        const cells=readout.rows[i].cells;
        cells[1].textContent=nav;
        cells[2].textContent=ret;
        cells[3].textContent=dd;
        legend.children[i].lastChild.textContent = measure==='nav' ? '¥'+nav : measure==='ret'?ret:signed(series.dd[selection]);
      });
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
      shown = new Set(value === 'frozen' ? frozenSelections : explorations);
      stopPlayback();
      selection = lastSession;
      summaryTable();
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
      replayButton.innerHTML='<svg class="icon" aria-hidden="true"><use href="#i-play"/></svg>' + (paused?'Resume':'Replay');
    }

    function startPlayback() {
      const firstSession = paused ? selection : 0;
      svg.querySelector('[clip-path]')?.removeAttribute('clip-path');
      const start = performance.now();
      paused = false;
      replayButton.innerHTML='<svg class="icon" aria-hidden="true"><use href="#i-pause"/></svg>Pause';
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
    traceDate.addEventListener('click', () => stopPlayback());
    document.addEventListener('trade-replay:focus', () => {
      if (playbackFrame !== null) stopPlayback(true);
    });
    document.addEventListener('trade-replay:ready', renderReadout);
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
      if (event.pointerType === 'mouse' && playbackFrame === null && !paused) {
        inspectPointer(event);
      }
    });
    svg.addEventListener('click', event => {
      stopPlayback();
      inspectPointer(event);
    });
    const settings = toggles.closest('details');
    $('#open-blends').addEventListener('click',()=>{
      $('#results [data-measure="ret"]').click();
      const blends = $('#results [data-protocol="exploratory"]');
      blends.click();
      blends.focus({preventScroll:true});
      $('#results').scrollIntoView({block:'start'});
    });
    $('#peak-link').addEventListener('click',()=>{
      if (protocol !== 'frozen') chooseProtocol('frozen');
      stopPlayback();
      shown = new Set(frozenSelections);
      renderToggles();
      $('#results [data-measure="dd"]').click();
      inspect(data.dates.indexOf('2026-06-30'));
      slider.focus({preventScroll:true});
      explorer.scrollIntoView({block:'center'});
    });
    theme.addEventListener('click',()=>{
      legend.dataset.ids='';
      renderChart();
      summaryTable();
      renderToggles();
      renderReadout();
    });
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
        renderReadout();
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

  const tabs = [
    ['MASTER','fig2_master_original','Market-guided stock transformer. Li et al., AAAI 2024, Fig. 2.',
     'Market conditions weight the stock features. Temporal attention uses eight sessions of history, while cross-stock attention relates a company to its peers. I averaged forecasts from five random seeds.'],
    ['LightGBM','fig1_lgb_original','Level-wise and leaf-wise tree growth. Microsoft LightGBM documentation, MIT.',
     'The tree splits the leaf that most reduces squared error. I trained two sets of 80 trees on the same 20 inputs. Changing the target from closing-price return to holding-period rank added CNY 4,565.03 to the final account.'],
    ['Forecasts','fig3_price_forecast','Five-session price forecasts and absolute errors.',
     'For China Merchants Bank, the first LightGBM forecast missed the realized price by ¥1.53. Simply keeping the previous close missed by ¥1.41. Across all 60,635 scored stock-days, the 95% interval for the blended model’s improvement included zero.'],
    ['Portfolios','fig4_frozen_accounts','Frozen strategies, net of costs.',
     'Momentum was the only frozen strategy to grow capital. Its maximum drawdown reached 18.66%, compared with 9.61% for the primary LightGBM ranker and 8.77% for the equal blend.'],
    ['Drawdown','fig5_drawdown_replay','Contributions to the LightGBM peak-to-trough decline.',
     'On 14 January 2026, two sales and two purchases cost ¥44.86. The account fell ¥763.86 that day. The prices of the holdings accounted for most of the loss.'],
    ['Ablations','fig6_historical_ablations','Historical tests of market gating, peer attention and trading rules.',
     'Market gating helped in 2024 and hurt in 2022 when peer attention was on. Doubling commissions and slippage reduced returns in all nine matched historical comparisons, by 2.04 to 4.81 percentage points.'],
    ['Blends','fig7_exploratory_hybrids','Exploratory blends and calendar-year replays.',
     'These combinations were selected after observing the results. Momentum plus LightGBM returned 9.84% in the coursework window but lost 23.18% in the 2022 replay.']
  ];
  const figures = $('#figure-tabs');
  function selectTab(index) {
    const [name, file, caption, description] = tabs[index];
    const path = 'assets/'+file+'.png';
    $('#plate-image').src = path;
    $('#plate-image').alt = caption;
    $('.figure-link').href = path;
    $('.figure-link').setAttribute('aria-label', 'Enlarge '+name+' figure');
    $('#plate-caption').textContent = caption;
    $('#plate-details').textContent = description;
    $('#figure-count').textContent = '0'+(index+1)+' / 0'+tabs.length;
    Array.from(figures.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  }
  tabs.forEach(([name],index)=>{
    const button = document.createElement('button');
    button.type='button';
    button.textContent=name;
    button.addEventListener('click',()=>selectTab(index));
    button.addEventListener('keydown',event=>{
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
      event.preventDefault();
      const i = event.key==='Home'?0:event.key==='End'?tabs.length-1:
        (index+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;
      selectTab(i);figures.children[i].focus();
    });
    figures.append(button);
  });
  selectTab(0);

  const dialog = $('#figure-dialog');
  const dialogImage = $('#dialog-image');
  if (typeof dialog.showModal === 'function') {
    const link = $('.figure-link');
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      dialogImage.src = link.href;
      dialogImage.alt = $('#plate-image').alt;
      dialog.showModal();
    });
    dialog.addEventListener('click', event => {
      if (event.target===dialog) dialog.close();
    });
  }

  const copy = $('#copy-bibtex');
  let clearLabel;
  copy.addEventListener('click', async () => {
    const source=$('#bibtex-source');
    const label=copy.querySelector('span');
    clearTimeout(clearLabel);
    try {
      await navigator.clipboard.writeText(source.textContent.trim());
      label.textContent='Copied';
    } catch {
      const selection=getSelection();
      selection.removeAllRanges();
      selection.selectAllChildren(source);
      label.textContent=document.execCommand('copy')?'Copied':'Select and copy';
    }
    clearLabel=setTimeout(()=>{label.textContent='Copy citation'},2450);
  });
})();
