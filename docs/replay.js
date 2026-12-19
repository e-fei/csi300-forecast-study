// Shared by the project page, the focused view and the private offline export.
(() => {
  'use strict';
  const data = window.CSI_REPLAY;
  const host = document.getElementById('replay');
  if (!data || !host) return;
  const solo = document.body.classList.contains('replay-page');
  const local = data.private === true;
  if (local && (!solo || !document.documentElement.lang.startsWith('zh'))) return;
  const t = (en, zh) => local ? zh : en;
  const days = data.days;
  const find = date => days.findIndex(day => day.date === date);
  const firstPeak = find(data.peak), low = find(data.trough), example = find(data.focus);
  const entries = days.map((d,i) => d.signal ? i : -1).filter(i => i >= 0);
  const all = days.map((_,i) => i);
  const format = new Intl.DateTimeFormat(local?'zh-CN':'en-GB', {day:'numeric', month:'short',year:'numeric',timeZone:'UTC'});
  const dateName = d => format.format(new Date(d+'T00:00:00Z'));
  const dates = days.map(d => dateName(d.date));
  const number = new Intl.NumberFormat('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
  const money = (c, signed=false) => c==null ? '—' : (c < 0 ? '−' : signed && c ? '+' : '')+'¥'+number.format(Math.abs(c)/100);
  const shares = q => q==null ? '—' : q.toLocaleString('en-US');
  const pct = v => (v<0?'−':v>0?'+':'')+Math.abs(v*100).toFixed(2)+'%';
  const tone = v => v<0?'rp-neg':v>0?'rp-pos':'';
  const icon = path => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
  const down=icon('m7 10 5 5 5-5'), left=icon('m15 5-7 7 7 7'), right=icon('m9 5 7 7-7 7');
  const play=icon('M7 4 20 12 7 20Z'), pause=icon('M8 5v14M16 5v14');
  const prevTitle=t('Previous session','上一交易日'),nextTitle=t('Next session','下一交易日');
  const tabs=local?[['orders','交易决策'],['signals','完整信号'],['pnl','逐股损益']]:[['orders','Trade decisions'],['pnl','Stock P&L']];
  const labels={buy:t('Buy','买入'),sell:t('Sell','卖出'),hold:t('Hold','持有'),
    filled:t('Filled','已成交'),unchanged:t('Unchanged','持股不变'),
    no_prior_slot:t('No free slot','无预留仓位'),below_one_lot:t('Below one lot','不足一手')};
  const $ = id => host.querySelector('#rp-'+id);
  let i=example, tab='orders', timer=null, pathX, geometryWidth;
  const dateFromHash=()=>find(location.hash.replace(/^#(?:replay-|d-)/,''));
  const fromLink=dateFromHash();
  if (fromLink>=0) i=fromLink;

  if (solo) {
    const theme = document.querySelector('#theme');
    const describe = () => theme.setAttribute('aria-label',document.documentElement.dataset.theme==='dark'
      ? t('Switch to light mode','浅色模式') : t('Switch to dark mode','深色模式'));
    theme.onclick=()=>{
      const html=document.documentElement;
      html.dataset.theme=html.dataset.theme==='dark'?'light':'dark';
      try { localStorage.setItem('csi-theme',html.dataset.theme); } catch {}
      describe();
    };
    describe();
    if(local) document.querySelector('.rp-back').textContent='项目主页 ↗';
  }

  const heading=solo?'h1':'h2';
  const headingText=t('Trade replay','交易回放');
  const context=t('LightGBM rank · Frozen strategy','LightGBM 排序 · 冻结策略');
  host.setAttribute('aria-label',context+' · '+headingText);
  host.innerHTML=`
    <div class="rp-heading">
      <div><${heading}>${headingText}</${heading}>
        <p class="period">${context} <span>${t('252 sessions · 51 rebalances','252 个交易日 · 51 次调仓')}</span></p>
      </div>
      ${solo?'':`<a id="rp-full" class="text-link">Full view ${icon('M6 18 18 6M7 6h11v11')}</a>`}
    </div>
    <div class="terminal rp-panel">
      <div class="rp-controls">
        <div class="rp-select">
          <button id="rp-prev" aria-label="${prevTitle}">${left}</button>
          <div class="rp-pick"><select id="rp-day" aria-label="${t('Trading date','交易日期')}"></select>${down}</div>
          <button id="rp-next" aria-label="${nextTitle}">${right}</button>
          <button id="rp-play" aria-label="${t('Play sessions','播放交易日')}">${play}</button>
        </div>
        <div class="rp-jumps" role="group" aria-label="${t('Key dates','关键日期')}">
          <button data-jump="${firstPeak}">${t('Peak','峰值')}</button>
          <button data-jump="${example}">${t('Paper example','论文案例')}</button>
          <button data-jump="${low}">${t('Trough','谷值')}</button>
        </div>
      </div>
      <div class="rp-overview">
        <div class="rp-trend">
          <div class="rp-value"><span id="rp-nav" title="${t('Net assets at the close','收盘净资产')}"></span><span id="rp-delta" title="${t('Daily change after costs','扣费后当日变化')}"></span></div>
          <div class="rp-plot">
            <svg id="rp-chart" role="img" aria-label="${t('Closing assets in CNY. Shading marks the maximum drawdown.','收盘资产，阴影为最大回撤区间。')}"></svg>
            <input type="range" id="rp-range" min="0" max="${days.length-1}" aria-label="${t('Select a session on the asset chart','从净值图选择交易日')}">
            <output id="rp-tip" hidden></output>
          </div>
          <div class="rp-switchline">
            <label><input type="checkbox" id="rp-only">${t('Rebalances only','只看调仓日')}</label>
            <span class="rp-seq"></span>
          </div>
        </div>
        <div class="rp-wallet">
          <h3>${t('Closing balance','收盘资产构成')}</h3>
          <div class="rp-bar" aria-hidden="true"><i></i><i></i><i></i></div>
          <dl>
            <div><dt>${t('Stocks','股票市值')}</dt><dd id="rp-stock"></dd></div>
            <div><dt>${t('Cash','可用现金')}</dt><dd id="rp-cash"></dd></div>
            <div><dt>${t('Receivables','应收权益')}</dt><dd id="rp-due"></dd></div>
            <div><dt>${t('Trading costs','当日交易成本')}</dt><dd id="rp-fees"></dd></div>
            <div><dt>${t('Current drawdown','当日回撤')}</dt><dd id="rp-dd"></dd></div>
          </dl>
        </div>
      </div>
      <div class="rp-sectionbar">
        <div class="rp-tabs" role="group" aria-label="${t('Inspect portfolio','查看组合')}">
          ${tabs.map(([key,name])=>`<button data-view="${key}">${name}</button>`).join('')}
        </div>
        <span id="rp-count"></span>
      </div>
      <div id="rp-message"></div>
      <div id="rp-body"></div>
      <p id="rp-foot"></p>
    </div>
    <p class="note">${t('Shading marks the 9.61% peak-to-trough decline. The public view shows stock codes only for the six decisions in the paper. Other rows are anonymous within each session.','阴影标出最大回撤区间（9.61%）。本地版含逐股信号和成交记录，点击行可展开明细。交易成本已含佣金、过户费、印花税、滑点和适用的红利税。')}</p>`;

  const plot=$('chart'),range=$('range'),only=$('only'),picker=$('day');
  const active=()=>only.checked ? entries : all;
  const peakSoFar=[];
  days.forEach((d,k)=>peakSoFar.push(Math.max(peakSoFar[k-1]||0,d.nav)));
  const dd=k=>days[k].nav/peakSoFar[k]-1;
  function options() {
    const pool=active();
    picker.replaceChildren(...pool.map(k=>new Option(dates[k],k)));
    range.max=String(pool.length-1);
    $('prev').setAttribute('aria-label',only.checked?t('Previous rebalance','上次调仓'):prevTitle);
    $('next').setAttribute('aria-label',only.checked?t('Next rebalance','下次调仓'):nextTitle);
  }
  function graph() {
    const width=geometryWidth=Math.round(plot.clientWidth);
    if(!width) return;
    const h=162, top=15,bottom=135,pad=7;
    const x=k=>pad+(width-2*pad)*k/(days.length-1);
    const y=k=>top+(bottom-top)*(1-(days[k].nav-days[low].nav)/(days[firstPeak].nav-days[low].nav));
    pathX=x;
    const points=days.map((_,k)=>x(k).toFixed(2)+','+y(k).toFixed(2));
    const cutoff=x(days.length-1);
    const line=points.join(' ');
    const labels=width<420?[0,Math.floor(days.length/2),days.length-1]:[0,62,123,188,days.length-1];
    const ticks=labels.map((k,j)=>{
      const date=new Date(days[k].date+'T00:00:00Z');
      const label = new Intl.DateTimeFormat(local?'zh-CN':'en-GB',{timeZone:'UTC',month:'short',year:'numeric'}).format(date);
      return `<text y="158" x="${x(k)}" text-anchor="${j===0?'start':j===labels.length-1?'end':'middle'}">${label}</text>`;
    });
    plot.setAttribute('viewBox',`0 0 ${width} ${h}`);
    plot.innerHTML=`<defs><linearGradient id="rp-fill" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="currentColor" stop-opacity=".18"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/>
      </linearGradient></defs>
      <rect x="${x(firstPeak)}" width="${x(low)-x(firstPeak)}" y="5" height="132" fill="currentColor" opacity=".055"/>
      ${[15,55,95,135].map(v=>`<path d="M${pad} ${v}H${cutoff}" stroke="var(--grid)" stroke-dasharray="3 3"/>`).join('')}
      <polygon points="${pad},137 ${line} ${cutoff},137" fill="url(#rp-fill)"/>
      <polyline points="${line}" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-width="1.9"/>
      ${entries.map(k=>`<circle cx="${x(k)}" cy="${y(k)}" r="${only.checked?2.5:1.45}" fill="currentColor"/>`).join('')}
      ${ticks.join('')}
      <g id="rp-now"><path d="M0 4V137" stroke="currentColor" stroke-dasharray="3 3"/>
        <g id="rp-dot"><circle r="9" fill="currentColor" opacity=".16"/><circle r="4.6" fill="currentColor" stroke="var(--bg)" stroke-width="2"/></g>
      </g>`;
    pathX.y=y;
    marker();
  }
  function marker(){
    if(!$('now')) return;
    $('now').setAttribute('transform',`translate(${pathX(i)} 0)`);
    $('dot').setAttribute('transform',`translate(0 ${pathX.y(i)})`);
  }
  const blocked=r=>r.state==='below_one_lot'||r.state==='no_prior_slot';
  const tag=r=>r.symbol || (r.rank?'#'+r.rank:t('Exit','资格退出'));
  const cell=(label,cls='')=>`<td class="${cls}">${label}</td>`;
  const header=(values)=>`<thead><tr>${values.map(v=>`<th scope="col">${v}</th>`).join('')}</tr></thead>`;
  function detail(r) {
    const pairs=tab==='pnl' ? [
      ['前收市值',money(r.start)],['当日市值',money(r.end)],['买入金额',money(r.bought)],['卖出金额',money(r.sold)],
      ['新增权益',money(r.income)],['含税交易成本',money(r.fee)],['净损益',money(r.pnl,true)]
    ] : [
      ['排名',r.rank??'—'],['模型分数',r.score?.toFixed(5)??'—'],['原持股',shares(r.held)],['目标股',shares(r.target)],
      ['计划股数',shares(r.plan)],['委托股数',shares(r.requested)],['成交股数',shares(r.filled)],['成交开盘价',money(r.open)],
      ['成本',money(r.fee)],['逐单后现金',money(r.cashAfter)]
    ];
    return pairs.map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');
  }
  function row(r,id,first,rest,n) {
    const link=local?`<button aria-expanded="false" aria-controls="rp-detail-${id}">${down}${first}</button>`:first;
    const extra=local?`<tr hidden id="rp-detail-${id}"><td colspan="${n}"><dl>${detail(r)}</dl></td></tr>`:'';
    return `<tr><th scope="row">${link}</th>${rest}</tr>${extra}`;
  }
  function table(day) {
    const priced=local || i===example;
    const orders=day.rows.filter(r=>r.action!=='hold');
    const fills=orders.filter(r=>r.state==='filled');
    const noOrder=orders.length-fills.length;
    let cols,body,msg='',foot='',summary='';
    if (tab==='pnl') {
      const rows=day.rows.filter(r=>!blocked(r)).sort((a,b)=>b.pnl-a.pnl);
      const max=Math.max(1,...rows.map(r=>Math.abs(r.pnl)));
      const sum=rows.reduce((v,r)=>v+r.pnl,0);
      const hasRank=Boolean(day.signal);
      cols=[local?'股票':hasRank?'Rank / stock':'Position',t('Contribution','损益贡献'),t('Net P&L','净损益')];
      body=rows.map((r,k)=>{
        const width=49*Math.abs(r.pnl)/max;
        const name=local||hasRank?tag(r):t('Position ','持仓 ')+String(k+1).padStart(2,'0');
        const bar=`<div class="rp-impact"><i class="${tone(r.pnl)}" style="width:${width}%;${r.pnl<0?'right':'left'}:50%"></i></div>`;
        return row(r,k,name,cell(bar,'rp-mid')+cell(money(r.pnl,true),tone(r.pnl)),cols.length);
      }).join('');
      summary=t('Daily total ','当日合计 ')+money(sum,true);
      msg=local?'按当日净损益排序。包含已卖出的持仓，点击股票代码查看贡献构成。':
        'Daily gains and losses include trading costs and positions sold at the open.';
      if(!local && !hasRank) foot='Position numbers refer only to this session and are ordered by net P&L.';
    } else {
      const signals=tab==='signals';
      const rows=signals && day.signal?day.rows:orders;
      const prefix=priced?[t('Stock','股票'),t('Rank','排名')]:['Rank'];
      cols=[...prefix,t('Side','方向'),...(signals?['模型分数','原持股','目标股']:priced?[t('Planned','计划股'),t('Filled','成交股'),t('Cost','成本')]:['Net P&L']),t('Outcome','执行结果')];
      body=rows.map((r,k)=>{
        const rank=r.rank==null?'—':'#'+r.rank;
        const side=cell(labels[r.action],'rp-'+r.action);
        const mid=signals?cell(r.score?.toFixed(5)??'—')+cell(shares(r.held))+cell(shares(r.target)):
          priced?cell(shares(r.plan))+cell(shares(r.filled))+cell(money(r.fee)):cell(blocked(r)?'—':money(r.pnl,true),tone(r.pnl));
        const result=cell(`<span>${labels[r.state]}</span>`,'rp-status '+(blocked(r)?'rp-blocked':''));
        return row(r,k,priced?r.symbol:rank,(priced?cell(rank):'')+side+mid+result,cols.length);
      }).join('');
      summary=signals?'共 '+rows.length+' 个信号':t(`${fills.length} filled · ${noOrder} not submitted`,`成交 ${fills.length} 笔 · 未提交 ${noOrder} 笔`);
      if(day.signal){
        msg=t(`${dateName(day.signal)} close → ${dates[i]} open`,`${dateName(day.signal)} 收盘选股 → ${dates[i]} 开盘执行`);
        if(local)msg+=' · 前收现金 '+money(days[i-1].cash);
        if(i===example) foot=t('Ranks 8 and 9 had no reserved slots. The two sales freed capacity only after orders were submitted.',
          '第 8、9 名没有预留仓位。两笔卖出要到开盘成交后才释放仓位，因此这两笔买入均未提交。');
        else if(rows.some(r=>blocked(r))) foot=t('New orders use the previous close’s free slots and cash. Purchases require a full 100-share lot.',
          '下单依据前一日收盘的空位和可用资金，买入至少需要一手（100 股）。');
        if(local && !foot) foot='点击股票代码查看预留、委托与成交后的现金。';
      }else{
        msg=i?t('No rebalance was scheduled for this session.','本日没有安排调仓。'):t('The account opened with ¥100,000 in cash.','账户初始资金为 100,000 元现金。');
        summary='';
      }
    }
    $('count').textContent=summary;
    $('message').textContent=msg;
    $('foot').hidden=!foot;
    $('foot').textContent=foot;
    const box=$('body');
    if(body){
      const className=tab==='pnl'?'rp-profit':tab==='signals'?'rp-signals':priced?'rp-example':'';
      box.innerHTML=`<div class="rp-scroll" tabindex="0" role="region" aria-label="${msg}"><table class="${className}">${header(cols)}<tbody>${body}</tbody></table></div>`;
    }else{
      const next=entries.find(k=>k>i);
      box.innerHTML=`<div class="rp-idle">${next!=null?`<button class="text-link" data-jump="${next}">${t('Next rebalance','下次调仓')} · ${dates[next]} ${right}</button>`:''}
        ${i && tab!=='pnl'?`<button class="text-link" data-view="pnl">${t('Inspect stock P&L','查看逐股损益')} ${right}</button>`:''}</div>`;
    }
    host.querySelectorAll('.rp-tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===tab)));
  }

  function render() {
    const d=days[i],before=days[i-1]?.nav??days[0].nav;
    const pool=active(),pos=pool.indexOf(i);
    $('prev').disabled=pos<=0;
    $('next').disabled=pos===pool.length-1;
    picker.value=String(i);
    range.value=String(pos);
    range.setAttribute('aria-valuetext',dates[i]);
    $('nav').textContent=money(d.nav);
    $('delta').textContent=money(d.nav-before,true)+' ('+pct((d.nav-before)/before)+')';
    $('delta').className=tone(d.nav-before);
    host.querySelector('.rp-seq').textContent=(only.checked?t('Rebalance','调仓'):t('Session','交易日'))+` ${pos+1} / ${pool.length}`;
    ['stock','cash','due','fees'].forEach(k=>$(k).textContent=money(d[k]));
    host.querySelectorAll('.rp-bar i').forEach((el,k)=>el.style.width=100*d[['stock','cash','due'][k]]/d.nav+'%');
    $('dd').textContent=Math.abs(dd(i)*100).toFixed(2)+'%';
    if(!solo) $('full').href='replay.html#d-'+d.date;
    host.querySelectorAll('.rp-jumps button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.jump)===i)));
    marker();
    table(d);
  }
  function select(k,save=true) {
    if(k<0 || !days[k])return;
    if(only.checked && !entries.includes(k)){only.checked=false; options(); graph();}
    i=k;render();
    if(save){
      const fragment=(solo?'#d-':'#replay-')+days[i].date;
      try{history.replaceState(null,'',fragment);}catch{}
    }
  }
  function stop() {
    if(timer!==null) clearInterval(timer);
    timer=null;
    $('play').innerHTML=play;
    $('play').setAttribute('aria-label',t('Play sessions','播放交易日'));
  }
  function advance(step,save=true){
    const seq=active(),pos=seq.indexOf(i);
    if(seq[pos+step]!=null)select(seq[pos+step],save);
    else stop();
  }
  function pauseAll(){
    stop();
    document.dispatchEvent(new Event('trade-replay:focus'));
  }
  $('play').onclick=()=>{
    if(timer!==null){stop();select(i);return;}
    pauseAll();
    if(i===active().at(-1))select(active()[0]);
    $('play').innerHTML=pause;
    $('play').setAttribute('aria-label',t('Pause replay','暂停回放'));
    timer=setInterval(()=>{
      advance(1,false);
      if(i===active().at(-1)){stop();select(i);}
    },only.checked?2000:850);
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  if(!solo) document.getElementById('replay-sessions').addEventListener('click',stop);
  $('prev').onclick=()=>{pauseAll(); advance(-1);};
  $('next').onclick=()=>{pauseAll(); advance(1);};
  picker.onchange=()=>{pauseAll();select(Number(picker.value));};
  only.onchange=()=>{
    pauseAll();options();
    const nearest=active().reduce((a,b)=>Math.abs(a-i)<=Math.abs(b-i)?a:b);
    select(nearest);graph();
  };
  host.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(!b)return;
    if(b.dataset.jump!==undefined){
      pauseAll();
      if(Number(b.dataset.jump)===example)tab='orders';
      select(Number(b.dataset.jump));
    }
    else if(b.dataset.view){pauseAll();tab=b.dataset.view;table(days[i]);}
    else if(b.hasAttribute('aria-controls')){
      pauseAll();
      const detail=document.getElementById(b.getAttribute('aria-controls'));
      detail.hidden=!detail.hidden;
      b.setAttribute('aria-expanded',String(!detail.hidden));
    }
  });
  range.oninput=()=>{pauseAll();select(active()[range.valueAsNumber]);};
  function nearest(e) {
    const x=e.clientX-plot.getBoundingClientRect().left;
    return active().reduce((a,b)=>Math.abs(pathX(a)-x)<=Math.abs(pathX(b)-x)?a:b);
  }
  function move(e){
    if(!pathX)return;
    const k=nearest(e);
    if(range.hasPointerCapture(e.pointerId) && e.buttons)select(k);
    const tip=$('tip');
    tip.textContent=dates[k]+' · '+money(days[k].nav);
    tip.hidden=false;
    tip.style.left=Math.max(0,Math.min(pathX(k)-tip.offsetWidth/2,plot.clientWidth-tip.offsetWidth))+'px';
  }
  range.addEventListener('pointerdown',e=>{
    if(e.button!==0 || !pathX)return;
    e.preventDefault();
    range.focus({preventScroll:true});
    pauseAll();range.setPointerCapture(e.pointerId);select(nearest(e));move(e);
  });
  range.addEventListener('pointermove',move);
  for(const event of ['pointerleave','pointercancel','pointerup','blur'])range.addEventListener(event,()=>$('tip').hidden=true);
  function visit(){
    const k=dateFromHash();
    if(k<0 && location.hash!=='#replay')return;
    pauseAll();
    select(k<0?example:k,false);
    if(!solo && k>=0)host.scrollIntoView({block:'start'});
  }
  window.addEventListener('hashchange',visit);
  if(!solo) {
    document.querySelectorAll('a[href="#replay"],#trace-date').forEach(link=>link.addEventListener('click',e=>{
      if(e.metaKey||e.ctrlKey||e.altKey||e.shiftKey)return;
      e.preventDefault();
      if(location.hash!==link.hash)history.pushState(null,'',link.hash);
      visit();
      if(location.hash==='#replay')host.scrollIntoView({block:'start'});
    }));
  }
  options();
  render();
  graph();
  new ResizeObserver(()=>{if(Math.round(plot.clientWidth)!==geometryWidth)graph();}).observe(plot);
  document.dispatchEvent(new Event('trade-replay:ready'));
  if(!solo && fromLink>=0)requestAnimationFrame(visit);
})();
