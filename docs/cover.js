// Decorative cover. The parameterized wire surface has no price axis.
// The thin traces and change bars at its edges follow the archived daily series.
(() => {
  const sheet = document.querySelector('#surface');
  const traces = document.querySelector('#traces');
  const button = document.querySelector('#motion');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  if (!sheet?.getContext || !window.STUDY_DATA) return;
  const ctx = sheet.getContext('2d');
  const fx = traces.getContext('2d');
  const paths = [];
  let width, height, scale, mobile, animation, time = 0, last;
  let inside = true, playing = !reduced.matches;
  const colors = ['75,207,255','109,144,255','74,245,224'];
  const clamp = v => Math.min(1, Math.max(0,v));
  const bell = (x, c, s) => Math.exp(-((x-c)**2)/(s*s));
  const rgba = (c,a) => 'rgba('+c+','+clamp(a)+')';
  function halo(c,x,y,r,color,alpha) {
    const g=c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,rgba(color,alpha)); g.addColorStop(1,rgba(color,0));
    c.fillStyle=g; c.fillRect(x-r,y-r,2*r,2*r);
  }
  function stroke(c,pts,color,size) {
    c.beginPath(); pts.forEach(([x,y],i)=>i ? c.lineTo(x,y) : c.moveTo(x,y));
    c.strokeStyle=color; c.lineWidth=size; c.stroke();
  }
  function surface(x,z) {
    const base = .945 + z*.24 + Math.sin(x*13-4*z)*.027;
    const left = .44*bell(x, .065-.14*z,.124)*bell(z,.26,.52)
      + .19*bell(x,.235-.17*z,.123)*bell(z,.64,.39);
    const right = .54*bell(x,.944+.09*z,.115)*bell(z,.33,.47)
      + .25*bell(x,.754+.18*z,.13)*bell(z,.73,.51);
    const ripples = .035*Math.sin(26*x-8*z) + .021*Math.sin(42*x+9*z) + .013*Math.cos(52*x-4*z);
    return base - (mobile?.55:1)*(left+right) - ripples*(mobile?.48:1);
  }
  function mesh() {
    const n = Math.round(width / (mobile?4:6));
    const offsets=Array.from({length: n+1},()=>[]);
    for(let j=0;j<=60;j++) {
      const z=j/60;
      const pts=[];
      for(let k=0;k<=n;k++) {
        const s= k/n, x=(s-.5)*(1.07+.36*z)+.5;
        const y=surface(x,z);
        const pt=[x*width,y*height];
        pts.push(pt); offsets[k].push(pt);
      }
      const fade = bell(z,.35,.6);
      const g = ctx.createLinearGradient(0,0,width,0);
      g.addColorStop(0,rgba('110,169,255',.49*fade));
      g.addColorStop(.25,rgba('65,124,255',.72*fade));
      g.addColorStop(.5,rgba('88,162,252',.32*fade));
      g.addColorStop(.75,rgba('48,165,249',.65*fade));
      g.addColorStop(1,rgba('61,211,254',.58*fade));
      stroke(ctx,pts,g,j%5===0?.95:.55);
      if(j%2===0) {
        for(let s=0;s<=n;s+=2) {
          const [x,y]=pts[s];
          ctx.fillStyle=rgba('117,218,255',fade*(s%10===0?.85:.51));
          ctx.fillRect(x-.75,y-.75,1.5,1.5);
        }
      }
    }
    for(const line of offsets) stroke(ctx,line,rgba('99,180,255',.25),.54);
  }
  function quotePath(nav,side,index) {
    const units=mobile?45:74, span=width*(mobile?.52:.475);
    const from=side===1?nav.length-units:0;
    const points=nav.slice(from,from+units);
    const lo=Math.min(...points),hi=Math.max(...points);
    const coords=points.map((v,i)=>{
      const u=i/(points.length-1), f=side===1?1-u:u;
      const x=side===1 ? width-f*span : f*span;
      const y=(mobile?.8:.54)+.079*index+(mobile?.2:.42)*f+(mobile?.16:.29)*(.5-(v-lo)/(hi-lo))+.026*Math.sin(f*16+index);
      return [x,y*height];
    });
    const col = side===1?colors[index===0?0:1]:colors[index===0?1:0];
    const g=ctx.createLinearGradient(side===1?width:0,0,side===1?width-span:span,0);
    const opacity= index===0?.83:.42;
    g.addColorStop(0,rgba(col,opacity));g.addColorStop(.40,rgba(col,opacity*.8));g.addColorStop(.95,rgba(col,0));
    if(index===0) {
      for(let i=1;i<coords.length;i++) {
        const [x,y]=coords[i], y0=coords[i-1][1];
        const alpha=clamp(1-1.4*(side===1?width-x:x)/span);
        const tint = points[i]>points[i-1]?'76,220,255':'105,133,255';
        const bw=Math.min(5,span/units*.54);
        ctx.fillStyle=rgba(tint,alpha*.64);
        ctx.fillRect(x-bw/2,Math.min(y,y0)+height*.083,bw,Math.max(1,Math.abs(y-y0)));
        ctx.fillStyle=rgba(tint,alpha*.13);
        ctx.fillRect(x-bw/2,height-4-Math.abs(points[i]-points[i-1])/17,bw,100);
      }
    }
    stroke(ctx,coords,g,index===0?1.35:.9);
    paths.push({coords,col,side,index});
  }
  function draw() {
    width=sheet.clientWidth; height=sheet.clientHeight; mobile=width<740;
    if(!width||!height) return;
    scale=Math.min(2,devicePixelRatio||1);
    [sheet,traces].forEach(canvas=>{
      canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
      canvas.getContext('2d').setTransform(scale,0,0,scale,0,0);
    });
    paths.length=0;
    const step=mobile?38:56;
    for(let x=width/2%step;x<width;x+=step) {
      for(let y=height%step;y<height;y+=step) {
        const edge=Math.abs(x/width-.5)*2;
        const a=.025+.10*edge**3;
        ctx.fillStyle=rgba('135,183,254',a);
        ctx.fillRect(x,y,.6,step);ctx.fillRect(x,y,step,.6);
        if((Math.round((x-width/2)/step)+(height-y)/step)%3===0) {
          ctx.fillStyle=rgba('165,207,255',a*2.7);
          ctx.fillRect(x-2.5,y,5,.85);ctx.fillRect(x,y-2.5,.85,5);
        }
      }
    }
    halo(ctx,width*.03,height*.7,height*.55,'32,87,248',.27);
    halo(ctx,width*.98,height*.66,height*.58,'0,165,255',.20);
    const {frozen,benchmark}=window.STUDY_DATA;
    quotePath(benchmark.nav,-1,1);quotePath(frozen[0].nav,1,1);
    quotePath(frozen[0].nav,-1,0);quotePath(benchmark.nav,1,0);
    mesh();
    frame();
  }
  function frame() {
    fx.clearRect(0,0,width,height);
    for(const {coords,col,index,side} of paths) {
      const q=(time/13600 + (side===1?.82:.12) + index*.36)%1;
      const position=q*(coords.length-1),k=Math.floor(position);
      const [x0,y0]=coords[k], [x1,y1]=coords[k+1];
      const x=x0+(x1-x0)*(position-k),y=y0+(y1-y0)*(position-k);
      const alpha=clamp(1-(side===1?width-x:x)/(width*.36))*(index===0?1:.67);
      if(alpha<.03)continue;
      const trail=coords.slice(Math.max(0,k-9),k+1).concat([[x,y]]);
      const g=fx.createLinearGradient(trail[0][0],0,x+.1,0);
      g.addColorStop(0,rgba(col,0)); g.addColorStop(1,rgba('187,245,255',alpha));stroke(fx,trail,g,1.65);
      halo(fx,x,y,18,col,.65*alpha);
      fx.fillStyle=rgba('227,254,255',alpha);fx.beginPath();fx.arc(x,y,2.8,0,Math.PI*2);fx.fill();
    }
    for(let k=0;k<10;k++) {
      const z=(time/17000+k*.173)%1;
      const x=(.029+(k%5)*.091)+.04*Math.cos(3*z+k);
      const a=k%2===0?x:1-x;
      const y=surface(a,z);
      const l=Math.sin(z*Math.PI);
      halo(fx,a*width,y*height,10,colors[0],.46*l);
      fx.fillStyle=rgba('180,237,255',l);
      fx.beginPath();fx.arc(a*width,y*height,1.75,0,2*Math.PI);fx.fill();
    }
  }
  function tick(t) {
    if(last===undefined) last=t;
    if(t-last>=40) {time+=Math.min(100,t-last);last=t;frame();}
    animation=requestAnimationFrame(tick);
  }
  function update() {
    cancelAnimationFrame(animation);last=undefined;
    if(inside&&playing&&!document.hidden) animation=requestAnimationFrame(tick);
    button.querySelector('use').setAttribute('href',playing?'#i-pause':'#i-play');
    button.setAttribute('aria-label',(playing?'Pause':'Play')+' cover animation');
  }
  button.addEventListener('click',()=>{playing=!playing;update()});
  reduced.addEventListener('change',()=>{playing=!reduced.matches;update()});
  document.addEventListener('visibilitychange',update);
  new IntersectionObserver(entries=>{inside=entries[0].isIntersecting;update()}).observe(sheet);
  new ResizeObserver(draw).observe(sheet);
  draw();update();
})();
