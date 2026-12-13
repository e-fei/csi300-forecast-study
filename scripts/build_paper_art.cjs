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

// Lengths here are typographic points. All typeset text, including the changing
// page number, remains in Word. These drawings are transparent at text positions.
const gold = '#AF8034', blue = '#244B7D';
const group = (transform, body) => '<g transform="'+transform+'">'+body+'</g>';
const line = (d, stroke, weight) =>
  '<path d="'+d+'" fill="none" stroke="'+stroke+'" stroke-width="'+weight+'" stroke-linecap="round" stroke-linejoin="round"/>';
const shape = (d, fill) => '<path d="'+d+'" fill="'+fill+'"/>';
const dot = (x,y,r,fill) => '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'"/>';
const star = (x,y,size,color) => group('translate('+x+' '+y+') scale('+size+')',
  shape('M0 -1 Q.13 -.12 1 0 Q.13 .12 0 1 Q-.13 .12 -1 0 Q-.13 -.12 0 -1Z',color));

// Fine engine-turned curves echo the engraved medallions of a banknote.
function guilloche(x,y,rx,ry,lobes,amplitude,phase,color,weight) {
  let d='';
  const samples=lobes*22;
  for (let k=0;k<samples;k++) {
    const t=2*Math.PI*k/samples;
    const r=1+amplitude*Math.cos(lobes*t+phase);
    d+=(k?'L':'M')+(x+rx*r*Math.cos(t)).toFixed(3)+' '+(y+ry*r*Math.sin(t)).toFixed(3);
  }
  return line(d+'Z',color,weight);
}
function rosette(x,y) {
  let petals=dot(0,0,5,'white');
  for (let k=0;k<3;k++)
    petals+=guilloche(0,0,3.7,3.7,8,.32,2*Math.PI*k/3,k===0?gold:blue,.34);
  return group('translate('+x+' '+y+')',petals+dot(0,0,2.35,'white')+star(0,0,2.9,gold));
}
function abstractFrame(h) {
  const b=h-9, mid=(b+26)/2;
  // Recess the shoulders to clear the lower curls of the two watercolors.
  let side=line('M136 9 H86 C64 9 66 26 42 26 H11 V'+b+' H235',gold,.65);
  side+=line('M103 11 H86 C66 11 67 28.4 41 28.4 H22 Q21 35 13.4 36 V'+(b-10)+
    ' Q21 '+(b-9)+' 22 '+(b-2.4)+' H156', '#6484A7',.44);
  side+=line('M14 47 Q15 31 31 30 M14 '+(b-21)+' Q15 '+(b-5)+' 31 '+(b-4),gold,.5);
  side+=rosette(11,26)+rosette(11,b);
  side+=dot(11,mid,4.5,'white')+star(11,mid,3.6,blue);
  side+=dot(11,mid-6,.78,gold)+dot(11,mid+6,.78,gold);
  side+=star(78,9,2.65,gold)+dot(72.4,9,.65,blue);
  side+=line('M223 '+b+' q10 0 14 -2 q6 -3 11 2 q-5 5 -11 2 q-4 -2 -14 -2',gold,.55);
  side+=dot(241,b,1.1,blue);
  return side+group('translate(506 0) scale(-1 1)',side)+star(253,b,5.7,blue)+star(253,b,3.05,'#FAD58C');
}
function folioNote() {
  // A miniature fictional note with an open oval for Word's PAGE field.
  const ink='#234C80', light='#DEEAF7', paper='#FFFEF7';
  let body='<rect x=".6" y=".6" width="62.8" height="24.8" rx="1.1" fill="'+paper+'" stroke="'+ink+'" stroke-width=".83"/>';
  body+='<rect x="1.9" y="1.9" width="60.2" height="22.2" rx=".55" fill="'+light+'" stroke="'+gold+'" stroke-width=".48"/>';
  let side=line('M31 3 H7 Q7 7 3 7 V19 Q7 19 7 23 H31',ink,.5);
  for(let j=0;j<19;j++) {
    const y=4+j;
    side+=line('M7 '+y+' q4 -1.8 8 0 t8 0 t8 0','#7396C0',.27);
  }
  for(const y of [4.4,21.6]) {
    side+=dot(4.4,y,2.25,ink)+star(4.4,y,2,'#FBE2A5');
  }
  for(let j=0;j<6;j++)
    side+=guilloche(13,13,7.7,7.7,14,.207,j*Math.PI/3,ink,.35);
  side+=dot(13,13,5.95,paper)+dot(13,13,5.55,gold)+dot(13,13,4.88,ink);
  side+=line('M10.7 10.15 L13 13.1 15.3 10.15 M13 13.1 V16 M10.9 13.25 H15.1 M10.9 14.6 H15.1','#FFE2A1',.78);
  body+=side+group('translate(64 0) scale(-1 1)',side);
  for(let j=0;j<5;j++)
    body+=guilloche(32,13,10.65,10.55,24,.075,j*2*Math.PI/5,ink,.32);
  body+='<ellipse cx="32" cy="13" rx="9.48" ry="9.25" fill="'+paper+'" stroke="'+gold+'" stroke-width=".72"/>';
  return body;
}
Promise.all([
  save('github',24,24,8,git),
  save('web',24,24,8,globe),
  save('rule-left',94,9,12,rule(false)),
  save('rule-right',94,9,12,rule(true)),
  save('abstract-en',506,172,7,abstractFrame(172)),
  save('abstract-zh',506,154,7,abstractFrame(154)),
  save('folio-note',64,26,16,folioNote())
]).catch(error=>{console.error(error);process.exitCode=1});
