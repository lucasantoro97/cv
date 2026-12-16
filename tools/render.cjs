// Renders static/uploads/resume.pdf and assets/media/sharing.jpg from the site itself.
// Input: pdfsite/ (hugo --environment cvpdf -d pdfsite). Output: out/. Needs playwright-core and a Chromium.
const {chromium}=require('playwright-core');const fs=require('fs');const path=require('path');
(async()=>{
 const root=process.env.PLAYWRIGHT_BROWSERS_PATH||process.env.HOME+'/.cache/ms-playwright';const d=fs.readdirSync(root).filter(x=>x.startsWith('chromium_headless_shell')).sort().pop();
 const walk=p=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(p,e.name)):[path.join(p,e.name)]);
 const exe=walk(path.join(root,d)).find(f=>/\/(headless_shell|chrome-headless-shell)$/.test(f));
 const b=await chromium.launch({executablePath:exe,args:['--no-sandbox']});const B='https://lucasantoro97.github.io/cv/';
 const c=await b.newContext({colorScheme:'light',viewport:{width:1200,height:630}});
 await c.route('**/*',r=>{const u=r.request().url().split(/[?#]/)[0];if(!u.startsWith(B))return r.abort();let f='pdfsite/'+decodeURIComponent(u.slice(B.length));if(f.endsWith('/'))f+='index.html';
  if(!fs.existsSync(f))return r.fulfill({status:404,body:''});const t={html:'text/html',css:'text/css',woff2:'font/woff2',png:'image/png',jpg:'image/jpeg',webp:'image/webp'}[f.split('.').pop()]||'application/octet-stream';r.fulfill({body:fs.readFileSync(f),contentType:t,headers:{'access-control-allow-origin':'*'}})});
 const p=await c.newPage();await p.goto(B+'experience/');await p.evaluate(()=>document.fonts.ready);
 await p.evaluate(()=>{document.title='Curriculum vitae, Luca Santoro'});
 fs.mkdirSync('out',{recursive:true});
 await p.pdf({path:'out/resume.pdf',preferCSSPageSize:true,printBackground:true,tagged:true,outline:true,displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:`<div style="font:8px sans-serif;color:#555;width:100%;padding:0 16mm;display:flex;justify-content:space-between"><span>Luca Santoro, curriculum vitae, ${new Date().toLocaleDateString('en-GB',{month:'long',year:'numeric'})}</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`});
 await p.goto(B);const im=await p.evaluate(()=>document.querySelector('.portrait').src);
 await p.setContent(`<base href="${B}"><style>
 @font-face{font-family:S;src:url(${B}fonts/source-serif-4-latin-wght-normal.woff2);font-weight:200 900}@font-face{font-family:T;src:url(${B}fonts/source-sans-3-latin-wght-normal.woff2);font-weight:200 900}
 body{margin:0;width:1200px;height:630px;background:#fff;color:#1a1d29;display:grid;grid-template-columns:1fr 504px;overflow:hidden}
 .b{position:absolute;inset:0 0 auto 0;height:14px;background:linear-gradient(90deg,#15063b,#4b0a7d 18%,#8c1d6b 36%,#cf3d3d 55%,#f08022 74%,#fbc93a 90%,#fff3b0)}
 .t{padding:0 50px 0 72px;align-self:center}h1{font:600 84px/1.05 S;margin:0;letter-spacing:-.012em}p{font:400 33px/1.4 T;margin:28px 0 0;color:#3c4153}img{width:504px;height:630px;object-fit:cover;display:block}</style>
 <div class=t><h1>Luca<br>Santoro</h1><p>Assistant Professor,<br>Politecnico di Torino</p><p>Thermography, weld inspection and machine learning</p></div><img src="${im}"><div class=b></div>`);
 await p.waitForLoadState('networkidle');await p.evaluate(()=>document.fonts.ready);await p.waitForTimeout(300);
 await p.screenshot({path:'out/sharing.jpg',type:'jpeg',quality:88});await b.close();
})().catch(e=>{console.error(e);process.exit(1)});
