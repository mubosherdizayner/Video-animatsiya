// node render.cjs still t1,t2.. [width]  |  node render.cjs full [workers]
const {chromium}=require('playwright'),fs=require('fs'),http=require('http'),path=require('path'),{spawn,execFileSync}=require('child_process');
const FPS=30,DUR=21,out=path.join(__dirname,'out');fs.mkdirSync(out,{recursive:true});
const srv=http.createServer((q,r)=>{const f=path.join(__dirname,decodeURIComponent(q.url.split('?')[0]));if(!fs.existsSync(f)||fs.statSync(f).isDirectory()){r.writeHead(404);return r.end()}r.writeHead(200,{'content-type':f.endsWith('.js')?'text/javascript':'text/html'});fs.createReadStream(f).pipe(r)});
async function page(w){const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});const p=await b.newPage();p.setDefaultTimeout(600000);p.on('pageerror',e=>console.log('ERR',e.message));p.on('console',m=>{if(m.type()=='error')console.log(m.text().slice(0,900))});
 await p.goto(`http://localhost:${srv.address().port}/index.html?w=${w}`);await p.waitForFunction('window.ready');return{b,p}}
const shot=async(p,t)=>Buffer.from((await p.evaluate(t=>{renderAt(t);return grab()},t)).split(',')[1],'base64');
srv.listen(0,async()=>{const[,,mode,a,w]=process.argv;
 if(mode=='still'){const{b,p}=await page(+w||540);for(const t of a.split(',')){const s=Date.now();fs.writeFileSync(`${out}/s_${(+t).toFixed(2).padStart(5,'0')}.jpg`,await shot(p,+t));console.log(t,Date.now()-s,'ms')}await b.close()}
 else{// one segment per 15 frames, resumable
  const N=FPS*DUR,q=[];for(let i=0;i<N;i+=15)q.push(i);const segs=[...q],W=+a||4;
  await Promise.all([...Array(W)].map(async()=>{const{b,p}=await page(1080);for(let i;(i=q.shift())!==undefined;){const f=`${out}/seg_${String(i).padStart(4,'0')}.mp4`;if(fs.existsSync(f))continue;
    const ff=spawn('ffmpeg',['-y','-v','error','-f','image2pipe','-c:v','mjpeg','-r',FPS,'-i','-','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','14','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',f+'.tmp.mp4'],{stdio:['pipe','inherit','inherit']});
    for(let k=i;k<Math.min(N,i+15);k++)ff.stdin.write(await shot(p,k/FPS));ff.stdin.end();await new Promise(r=>ff.on('close',r));fs.renameSync(f+'.tmp.mp4',f);console.log('seg',i,'/',N)}await b.close()}));
  fs.writeFileSync(`${out}/list.txt`,segs.map(i=>`file seg_${String(i).padStart(4,'0')}.mp4`).join('\n'));
  execFileSync('ffmpeg',['-y','-v','error','-f','concat','-i',`${out}/list.txt`,'-c','copy',`${out}/video.mp4`]);console.log('DONE')}
 srv.close()});
