// Optional report export: SVG is the canonical figure and needs no Node dependencies.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const sharp = require('sharp');
const [source, output] = process.argv.slice(2);
if (!source || !output || fs.existsSync(output)) throw new Error('Expected SVG and a new PNG path');
const digest = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
sharp(source, {density: 144}).png().toFile(output).then(info => {
  const record = {at: new Date().toISOString(), run_id: path.basename(path.dirname(source)),
    source: path.basename(source), svg_sha256: digest(source), png_sha256: digest(output),
    renderer_sha256: digest(__filename), sharp: sharp.versions.sharp, density: 144, ...info};
  fs.writeFileSync(output+'.json', JSON.stringify(record,null,2)+'\n', {flag:'wx'});
  console.log(`${info.width} × ${info.height} PNG exported.`);
}).catch(err => {console.error(err); process.exitCode=1;});
