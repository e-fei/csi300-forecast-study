const chart = document.getElementById('bars');
const buttons = document.querySelectorAll('[data-mode]');
const rows = Array.from(document.querySelectorAll('#accounts tbody tr'));
function draw(mode) {
  const returns = mode === 'return';
  const minimum = returns ? -10 : 0;
  const span = 20;
  chart.style.setProperty('--zero', (-minimum / span) * 100 + '%');
  chart.replaceChildren();
  for (const row of rows) {
    const valueText = row.cells[returns ? 1 : 3].textContent;
    const value = Number.parseFloat(valueText.replace('−', '-'));
    const entry = document.createElement('div');
    entry.className = 'barrow';
    const label = document.createElement('span');
    label.textContent = row.cells[0].textContent;
    const track = document.createElement('div');
    track.className = 'track';
    track.setAttribute('aria-hidden','true');
    const bar = document.createElement('span');
    bar.className = returns && value >= 0 ? 'bar pos' : 'bar';
    bar.style.left = ((Math.min(value, 0) - minimum) / span) * 100 + '%';
    bar.style.width = (Math.abs(value) / span) * 100 + '%';
    track.append(bar);
    const number = document.createElement('span');
    number.className = 'bars-value';
    number.textContent = valueText;
    entry.append(label, track, number);
    chart.append(entry);
  }
  for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
  document.getElementById('metric-note').textContent = returns
    ? 'Percentage change from CNY 100,000 after fees and taxes. The benchmark includes dividends.'
    : 'Largest peak-to-trough loss in daily assets over the same period. A smaller percentage indicates a shallower drawdown.';
}
for (const button of buttons) button.addEventListener('click', () => draw(button.dataset.mode));
draw('return');
