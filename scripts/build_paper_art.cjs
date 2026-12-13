// Render the decorative marks in the paper title from the same archived series as the site.
// Run with Node and sharp 0.35.5. Pre-rendered artwork is included with the paper builder.
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');
const site = process.argv[2] || (fs.existsSync('project-page/dist/data.js') ? 'project-page/dist' : 'docs');
const out = path.join(__dirname, 'paper_art');
fs.mkdirSync(out, {recursive: true});
const data = JSON.parse(fs.readFileSync(path.join(site, 'data.js'),'utf8')
  .replace(/^window\.STUDY_DATA\s*=\s*/, '').replace(/;\s*$/, ''));
const model = data.frozen.find(s=>s.id==='repaired').nav;
const index = data.benchmark.nav;
if (model.length !== 252 || index.length !== model.length || data.dates.length !== model.length)
  throw new Error('Unexpected trading calendar');
function save(id,w,h,scale,content) {
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="'+w*scale+'" height="'+h*scale+
    '" viewBox="0 0 '+w+' '+h+'">'+content+'</svg>';
  return sharp(Buffer.from(svg)).png({compressionLevel:9}).toFile(path.join(out,id+'.png'));
}
const navy = '#123965', teal='#067F86';
const html = fs.readFileSync(path.join(site,'index.html'),'utf8');
const git = html.match(/<symbol id="i-git"[^>]*>(.*?)<\/symbol>/s)[1].replace('currentColor',navy);
const globe='<g stroke="'+navy+'" fill="none" stroke-width="1.9"><circle cx="12" cy="12" r="10.9"/><ellipse cx="12" cy="12" rx="5.1" ry="10.9"/><path d="M1.1 12h21.8M3 5.9Q12 9 21 5.9M3 18.1Q12 15 21 18.1"/></g>';
// Both series use the same dates and vertical scale. No smoothing or resampling.
function ribbon(w,h,series){
  const low=Math.min(...series.flatMap(s=>s.series)), high=Math.max(...series.flatMap(s=>s.series));
  const X=i=>2+(w-4)*i/(data.dates.length-1);
  const Y=v=>1.65+(h-5.3)*(high-v)/(high-low);
  const baseline=h-0.72;
  const f=n=>n.toFixed(3);
  let body='<rect width="'+w+'" height="'+h+'" fill="white"/>';
  for (let i=1;i<data.dates.length;i++) if(data.dates[i].slice(0,7)!==data.dates[i-1].slice(0,7)){
    body+='<path d="M'+f(X(i))+' 1V'+baseline+'" stroke="#d3e1eb" stroke-width="0.42"/>';
  }
  body+='<path d="M0 '+f(Y(model[0]))+'h'+w+'" stroke="#afc5d7" stroke-width=".48" stroke-dasharray="1.8 2"/>';
  for(const {series:points,color,id} of series){
    const line=points.map((v,i)=>(i?'L':'M')+f(X(i))+' '+f(Y(v))).join(' ');
    body+='<defs><linearGradient id="'+id+'" x1="0" y1="0" x2="0" y2="1"><stop stop-color="'+color+'" stop-opacity=".17"/><stop offset="1" stop-color="'+color+'" stop-opacity=".015"/></linearGradient></defs>';
    body+='<path d="'+line+' V'+baseline+' H2Z" fill="url(#'+id+')"/>';
    body+='<path d="'+line+'" fill="none" stroke="'+color+'" stroke-linejoin="round" stroke-linecap="round" stroke-width=".92"/>';
    body+='<circle cx="'+(w-2)+'" cy="'+f(Y(points[points.length-1]))+'" r="1.65" fill="'+color+'" stroke="white" stroke-width=".45"/>';
  }
  return body+'<path d="M0 '+baseline+'H'+w+'" stroke="'+navy+'" stroke-width="1.28"/>';
}
const a={series:model,color:navy,id:'strategy'}, b={series:index,color:teal,id:'benchmark'};
Promise.all([
  save('github',24,24,8,git),
  save('web',24,24,8,globe),
  save('market',480,25,9,ribbon(480,25,[b,a]))
]).catch(error=>{console.error(error);process.exitCode=1});
