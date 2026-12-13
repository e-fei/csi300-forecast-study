// Optional typesetting assets for the paper. The separate watercolor pair is included
// in paper_art/bull-bear.png and is placed directly by the Word builder.
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');
const site = process.argv[2] || (fs.existsSync('project-page/dist/index.html') ? 'project-page/dist' : 'docs');
const out = path.join(__dirname, 'paper_art');
fs.mkdirSync(out, {recursive: true});
function save(id,w,h,scale,content) {
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="'+w*scale+'" height="'+h*scale+
    '" viewBox="0 0 '+w+' '+h+'">'+content+'</svg>';
  return sharp(Buffer.from(svg)).png({compressionLevel:9}).toFile(path.join(out,id+'.png'));
}
const navy = '#123965';
const html = fs.readFileSync(path.join(site,'index.html'),'utf8');
const git = html.match(/<symbol id="i-git"[^>]*>(.*?)<\/symbol>/s)[1].replace('currentColor',navy);
const globe='<g stroke="'+navy+'" fill="none" stroke-width="1.9"><circle cx="12" cy="12" r="10.9"/><ellipse cx="12" cy="12" rx="5.1" ry="10.9"/><path d="M1.1 12h21.8M3 5.9Q12 9 21 5.9M3 18.1Q12 15 21 18.1"/></g>';
// Two fine, tapered printer's rules with a central space for the editable heading.
function rule(right) {
  const transform = right ? 'translate(94,0) scale(-1,1)' : '';
  return '<g transform="'+transform+'" fill="#B68A39">'+
    '<path d="M0 4.5L55 3.85 71 4.5 55 5.15Z"/>'+
    '<circle cx="74" cy="4.5" r="0.95"/>'+
    '<path d="M80 1Q80.6 3.8 84 4.5Q80.6 5.2 80 8Q79.4 5.2 76 4.5Q79.4 3.8 80 1Z"/></g>';
}
Promise.all([
  save('github',24,24,8,git),
  save('web',24,24,8,globe),
  save('rule-left',94,9,12,rule(false)),
  save('rule-right',94,9,12,rule(true))
]).catch(error=>{console.error(error);process.exitCode=1});
