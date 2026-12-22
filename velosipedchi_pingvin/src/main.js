import * as T from 'three';
import {V,ss,lerp,clamp,rng,mesh,noise} from './util.js';
import {penguin,chick,fish,bicycle,R} from './actors.js';
import {build,igloo} from './world.js';
const Q=new URLSearchParams(location.search),W=+(Q.get('w')||1080),HH=W*16/9;
const rd=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});rd.setSize(W,HH);rd.shadowMap.enabled=true;rd.shadowMap.type=T.PCFSoftShadowMap;rd.toneMapping=T.NeutralToneMapping;rd.toneMappingExposure=1.0;document.body.append(rd.domElement);
const S=new T.Scene(),cam=new T.PerspectiveCamera(34,9/16,.1,600);
const DAY={top:'#2f7fe0',mid:'#8cc8f7',hor:'#ffe3c4',glow:'#ffc890'},EVE={top:'#3b4fb0',mid:'#e58ab0',hor:'#ffc37a',glow:'#ff9a4a'};
const SPD=4.1,roll=x=>.22*Math.sin(x*.33)+.08*Math.sin(x*.9+1);
const RIV=[.35,7.4];
const jumpG=x=>x<-9?0:x<.35?1.25*Math.pow((x+9)/9.35,2.2):x<7.4?0:.75*(1-ss(7.4,13,x));
const scenes=[
 {a:0,b:4,seed:3,x0:8,sun:V(-.45,.62,.75),pal:DAY,ground:roll,trees:120,side:.97,clear:(x,z)=>z>0&&z<11},
 {a:4,b:7,seed:11,x0:8,sun:V(.35,.6,.65),pal:DAY,ground:roll,trees:130,side:.5},
 {a:7,b:10,seed:21,x0:2,sun:V(-.5,.6,.7),pal:DAY,ground:x=>.5*roll(x),trees:100,side:.96,clear:(x,z)=>z>0||(Math.abs(x-4)<3.5&&z>-12)},
 {a:10,b:14,seed:33,x0:3,sun:V(-.5,.6,.75),pal:DAY,ground:jumpG,river:RIV,trees:90,side:1,clear:(x,z)=>z>-4.5},
 {a:14,b:18,seed:47,x0:8,sun:V(.45,.5,.6),pal:DAY,ground:x=>.5*roll(x),trees:130,side:.5},
 {a:18,b:21,seed:58,x0:22,sun:V(1,.15,-.09),pal:EVE,low:1,ground:x=>.6*roll(x),trees:150,side:.5}];
export const DUR=21;
const sunL=new T.DirectionalLight('#fff0d6',3.1);sunL.castShadow=true;sunL.shadow.mapSize.set(4096,4096);sunL.shadow.radius=5;sunL.shadow.bias=-.0004;sunL.shadow.normalBias=.02;
Object.assign(sunL.shadow.camera,{left:-11,right:11,top:11,bottom:-11,near:1,far:80});S.add(sunL,sunL.target);
const hemi=new T.HemisphereLight('#a9ccff','#dfe8ff',1.55);S.add(hemi);const rim=new T.DirectionalLight('#ffd9b0',1.1);S.add(rim,rim.target);
S.fog=new T.Fog('#fbe2cf',35,210);
// small environment for glossy reflections
{const e=new T.Scene(),m=new T.Mesh(new T.SphereGeometry(10,32,24),new T.ShaderMaterial({side:T.BackSide,vertexShader:'varying vec3 p;void main(){p=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec3 p;void main(){float y=normalize(p).y;vec3 c=y>0.?mix(vec3(1.,.9,.8),vec3(.35,.6,1.),smoothstep(0.,.6,y)):vec3(.8,.87,1.);gl_FragColor=vec4(c,1.);}'}));e.add(m);
 const l=new T.Mesh(new T.SphereGeometry(1.6,16,12),new T.MeshBasicMaterial({color:new T.Color(9,8,6.5)}));l.position.set(-3,6,5);e.add(l);S.environment=new T.PMREMGenerator(rd).fromScene(e,.02).texture;S.environmentIntensity=.35}
const rig=new T.Group(),bike=bicycle(),pg=penguin();rig.add(bike,pg);S.add(rig);pg.position.set(-.33,1.05,0);
const ck=chick();bike.basket.add(ck);const fishes=[['#4fb4e8',-.07,-.1,.25],['#ff8fa8',.02,.08,-.15],['#57cfa8',.1,-.03,.1]].map(([c,x,z,r])=>{const f=fish(c);f.position.set(x,.3,z);f.rotation.set(.3*r,r*3,-1.45+r);f.r0=f.rotation.z;bike.basket.add(f);return f});
const mf=fish('#ff8fa8');ck.beak.add(mf);mf.scale.setScalar(.62);mf.position.set(.085,-.035,0);mf.rotation.y=Math.PI/2;
let crowd=null;function mkCrowd(H){crowd=[];const cs=['#ff9f1c','#2ec4b6','#9b5de5'];[[2.6,-1.95,1.0],[4.0,-2.2,1.12],[5.4,-1.95,.92]].forEach(([x,z,s],i)=>{const p=penguin({scarf:cs[i],hat:i==1?'#ff5d73':null,tail:false});p.scale.setScalar(s*.95);p.b=[x,H(x,z),z,s*.95];crowd.push(p)});
 [[3.3,-1.55],[4.75,-1.6]].forEach(([x,z],i)=>{const c=chick();c.b=[x,H(x,z),z,1.1];c.ck=1;crowd.push(c)});return crowd}
// powder kicked up by wheels
const PN=260,pp=new Float32Array(PN*3),pc=new Float32Array(PN*3),pgm=new T.BufferGeometry();pgm.setAttribute('position',new T.BufferAttribute(pp,3));let puffs;
const track=new T.Mesh(new T.BufferGeometry(),new T.MeshStandardMaterial({color:'#93b4dc',roughness:.9,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2}));track.receiveShadow=true;track.frustumCulled=false;S.add(track);
const built={};let cur=-1;
function use(i){if(cur==i)return;for(const k in built)built[k].visible=false;const s=scenes[i];if(!built[i]){const g=built[i]=build(s);S.add(g);
  if(i==2){mkCrowd(g.H).forEach(p=>g.add(p));const ig=igloo();ig.position.set(4.2,g.H(4.2,-7)-.1,-7.2);ig.scale.setScalar(1.25);g.add(ig)}
  if(i==3){const m=new T.MeshPhysicalMaterial({color:'#9fe2ff',roughness:.3,emissive:'#2a9fd0',emissiveIntensity:.2});const sh=new T.Shape();sh.moveTo(-6,-.3);for(let k=0;k<=30;k++){const x=lerp(-6,.35,k/30);sh.lineTo(x,jumpG(x)-.055)}sh.lineTo(.35,-1.5);sh.lineTo(-6,-1.5);const o=mesh(new T.ExtrudeGeometry(sh,{depth:2.5,bevelEnabled:true,bevelSize:.05,bevelThickness:.05,bevelSegments:4,curveSegments:1}),m,0,0,-1.25);g.add(o)}
  // tyre-track ribbon
  const P=[],ix=[];let n=0;for(let x=s.x0-40;x<s.x0+40;x+=.12,n++){for(const z of[-.035,.035])P.push(x,g.H(x,z)+.008,z);if(n)ix.push(n*2-2,n*2-1,n*2,n*2,n*2-1,n*2+1)}const G=g.trk=new T.BufferGeometry();G.setAttribute('position',new T.Float32BufferAttribute(P,3));G.setIndex(ix);G.computeVertexNormals();
  if(!puffs){puffs=new T.Points(pgm,new T.ShaderMaterial({transparent:true,depthWrite:false,uniforms:{h:{value:HH}},vertexShader:'attribute vec3 k;varying float a;uniform float h;void main(){a=k.y;vec4 m=modelViewMatrix*vec4(position,1.);gl_PointSize=k.x*h*1.6/-m.z;gl_Position=projectionMatrix*m;}',fragmentShader:'varying float a;void main(){float r=length(gl_PointCoord-.5)*2.;gl_FragColor=vec4(1.,1.,1.,a*smoothstep(1.,.1,r));}'}));pgm.setAttribute('k',new T.BufferAttribute(pc,3));puffs.frustumCulled=false;S.add(puffs)}}
 built[i].visible=true;cur=i;track.geometry=built[i].trk}
// jump time-warp: normal -> slow in air -> normal
const JX=(()=>{const N=400,a=[-4.3];for(let i=1;i<=N;i++){const t=i/N*4,x=a[i-1];const sp=x<0?lerp(4.6,5.2,ss(-6,0,x)):x<7.6?lerp(5.2,2.6,ss(.2,1.6,x))+ss(5.8,7.6,x)*2.6:4.6;a.push(x+sp*4/N)}return t=>{const k=clamp(t/4)*N,i=Math.min(N-1,Math.floor(k));return lerp(a[i],a[i+1],k-i)}})();
const airY=x=>{const u=(x-.35)/7.6;return 1.25+(.72-1.25)*u+4*1.35*u*(1-u)};
function place(i,u,t){// -> x,y,pitch,air
 if(i==3){const x=JX(u);const yb=q=>q>.35&&q<7.95?airY(q):jumpG(q);const av=(yb(x-.65)+yb(x+.65))/2+.02*ss(-3,-1,x)*(1-ss(0,1,x)),y=lerp(av,yb(x),ss(-.2,.8,x)*(1-ss(7.95,8.6,x)));let p=x<-.3?Math.atan2(yb(x+.65)-yb(x-.65),1.3):x<7.95?lerp(.3,-.22,ss(-.3,7.9,x)):lerp(-.22,Math.atan2(yb(x+.65)-yb(x-.65),1.3),ss(7.95,8.6,x));return{x,y,p,air:ss(.1,.8,x)*(1-ss(7.2,7.95,x)),land:x>7.95?(x-7.95)/4.6:-1}}
 const x=[-1,-1,-3.4,0,-1,3][i]+SPD*u,g=scenes[i].ground;return{x,y:(g(x-.65)+g(x+.65))/2,p:Math.atan2(g(x+.65)-g(x-.65),1.3),air:0,land:-1}}
const blinkAt=(t,L)=>L.reduce((m,b)=>Math.max(m,1-clamp(Math.abs(t-b)/.09)),0);
const cp=V(0,0,0),ct=V(0,0,0);
window.renderAt=t=>{t=Math.min(t,DUR-1e-4);const i=scenes.findIndex(s=>t<s.b),s=scenes[i],u=t-s.a,L=s.b-s.a;use(i);const wd=built[i];
 const P=place(i,u,t),ca=(i==3?Math.min(P.x,.8)+Math.max(0,P.x-7.95):P.x)*1.05;
 const bump=.012*Math.sin(P.x*9)*(1-P.air),land=P.land>=0?Math.exp(-P.land*5)*Math.cos(P.land*16):0;
 rig.position.set(P.x,P.y+bump,0);const wob=(.035*Math.sin(ca)+(P.land>=0?Math.exp(-P.land*2.2)*.14*Math.sin(P.land*13):0))*(1-P.air);rig.rotation.set(wob,-wob*.5,P.p);
 const feet=bike.drive(P.x+(P.air?0:0),ca).map(f=>f.sub(pg.position));
 const grip=[V(.24,1.22,.44),V(.24,1.22,-.44)].map(f=>f.sub(pg.position));
 let po={lean:.3+.05*Math.sin(ca*2),tw:.05*Math.sin(ca),hands:grip,feet,open:.18,blink:0,yaw:0,pitch:-.02+.03*Math.sin(ca*2),roll:.05*Math.sin(ca),wind:1,squash:land*.1};
 // --- acting
 let pop=0,basketShake=0,cy={};
 if(i==0){po.yaw=-.95*ss(1.5,2,u)*(1-ss(3.2,3.7,u))-.25;po.open=.2+.5*ss(1.6,2,u)*(1-ss(3.2,3.6,u));po.blink=blinkAt(u,[.9,2.6]);po.brow=-.2}
 if(i==1){const w=ss(.9,1.25,u)*(1-ss(2.45,2.8,u));const h=V(.3,1.25+.0,.95);h.y+=.12*Math.sin(u*15);h.z+=.12*Math.sin(u*15+.5);po.hands=[grip[0].clone().lerp(h,w),grip[1]];po.elbow=[V(-.08,-.1,.16).lerp(V(.05,-.02,.06),w),V(-.08,-.1,-.16)];po.open=.2+.55*w;po.yaw=-.25*w;po.roll+=.16*w;po.blink=blinkAt(u,[.5,1.9]);if(u<.8)bike.bell.position.y=1.2+.012*Math.abs(Math.sin(u*40))}
 if(i==2){po.yaw=1.1*ss(.6,1,u)*(1-ss(2.3,2.7,u));po.open=.6;const w=ss(.8,1.1,u)*(1-ss(2.2,2.5,u));const h=V(.15,1.3+.1*Math.sin(u*16),-.9);po.hands=[grip[0],grip[1].clone().lerp(h,w)]}
 if(i==3){po.shock=P.air*.8;po.open=.18+.8*P.air;po.lean=lerp(po.lean,.05,P.air);const f=.16*Math.sin(u*13);for(const[j,sg]of[[0,1],[1,-1]])po.hands[j]=grip[j].clone().lerp(V(-.42,.72+f,sg*1.1),P.air);po.elbow=[1,-1].map(sg=>V(-.08,-.1,sg*.16).lerp(V(0,.06,sg*.06),P.air));
  po.feet=feet.map((q,j)=>q.clone().add(V(j?-.12:.3,j?.0:.05,(j?-1:1)*.2).multiplyScalar(P.air)));po.yaw=-.5*P.air;po.wind=1;po.brow=.35*P.air;if(P.land<0&&P.x<.3){po.lean+=.14;po.brow=-.45}}
 if(i==4){basketShake=ss(.4,.6,u)*(1-ss(1.25,1.35,u));pop=ss(1.3,1.42,u)*(1+.35*Math.exp(-Math.max(0,u-1.42)*5)*Math.sin(Math.max(0,u-1.42)*18));
  const sh=ss(1.35,1.5,u)*(1-ss(2.5,2.8,u));po.pitch+=-.42*ss(.5,.8,u)*(1-ss(2.5,2.85,u));po.shock=sh;po.open=lerp(.15,1,sh)+.5*ss(2.7,3,u);po.brow=.4*sh;po.lean+=.06*ss(.5,.8,u)-.2*sh;po.blink=blinkAt(u,[.3,2.05,2.25,3.3]);
  po.yaw=-.3*ss(2.8,3.1,u);po.roll+=.2*ss(2.8,3.1,u);cy={yaw:Math.PI*0+ .9*ss(1.7,1.9,u)*(1-ss(2.15,2.35,u))-.2*ss(2.35,2.6,u),blink:blinkAt(u,[1.9,2.9]),wing:.5+.7*Math.abs(Math.sin(u*9))*ss(1.4,1.6,u),roll:-.2*ss(2.7,3,u)}}
 if(i==5){pop=1;cy={yaw:Math.PI*.0,wing:.8+.6*Math.abs(Math.sin(u*9))};const w=ss(.5,.9,u);po.hands=[grip[0],grip[1]];const h=V(-.05,1.35+.1*Math.sin(u*13),.8);po.hands[0]=grip[0].clone().lerp(h,w);po.open=.4}
 pg.position.set(-.33,1.05-land*.06+P.air*.12,0);pg.pose(t,po);
 pg.head.pom&&(pg.head.pom.position.x=-.05-.02*Math.sin(t*14));
 bike.basket.rotation.set(basketShake*.14*Math.sin(u*47),0,basketShake*.12*Math.sin(u*39)+.03*Math.sin(P.x*6));bike.basket.position.y=.98+basketShake*.03*Math.abs(Math.sin(u*40));
 (i==5?pg.head:bike.basket).add(ck);ck.position.x=i==5?-.1:0;ck.visible=pop>.02;pg.head.pom.visible=i!=5;ck.position.y=i==5?.72:-.12+.38*pop;ck.pose({open:0,...cy});mf.visible=ck.visible;
 fishes.forEach((f,j)=>{f.visible=!(i>=4&&j==1&&pop>.02);f.position.y=.3+P.air*(.42+.2*j)*1+basketShake*.05*Math.abs(Math.sin(u*31+j*2));f.rotation.z=f.r0+.08*Math.sin(t*9+j*2)+P.air*(j-1)*.9;f.position.z=pop>.02?(j==0?-.15:.15):[-.1,.08,-.03][j];f.scale.setScalar(.85);f.position.x=pop>.02?-.09:[-.07,.02,.1][j]+P.air*[-.12,.28,.62][j]});
 if(i==2)crowd.forEach((p,j)=>{const[x,y,z,sc]=p.b,ph=u*9+j*1.7,j0=Math.abs(Math.sin(ph))*.24;p.position.set(x,y+j0+(p.ck?.2:0),z);const yaw=-Math.atan2(0.4-z,P.x-x);p.rotation.y=clamp(yaw,-2.5,-.6);
  if(p.ck)p.pose({wing:.6+.9*Math.abs(Math.sin(ph)),open:.5});else{p.position.y+=.36*sc;const a=.1*Math.sin(ph*2);p.pose(u,{leg:.24,open:.5+.3*Math.sin(ph),hands:[V(.1,1.32+a,.72),V(.1,1.32-a,-.72)],elbow:[V(0,0,.12),V(0,0,-.12)],feet:[V(.04,-.32,.17),V(.04,-.32,-.17)],squash:.05*Math.cos(ph*2),blink:blinkAt(u,[.7+j*.4])})}});
 // powder
 {const r=rng(77+i);let sp=i==3?[...Array(PN)].map((_,k)=>0):0;for(let k=0;k<PN;k++){const life=.55+r()*.4,ph=r(),sd=r(),a=r(),b=r(),c=r();let n=Math.floor(u/life+ph),age=(u/life+ph-n)*life,t0=u-age,al=.55;let q;
   if(i==3&&P.land>=0&&k<170){let tl=0;for(let z=0;z<4;z+=.02)if(JX(z)>7.95){tl=z;break}age=u-tl;const f=age/1.0;q=place(3,tl);const an=a*6.283,v=1.2+b*2.2;pp.set([q.x+(sd-.5)*1.4+Math.cos(an)*v*age+1.5*age,q.y+.05+(1+c*2.4)*age-3.2*age*age,Math.sin(an)*v*age],k*3);pc.set([.18+.4*f,clamp(1-f)*.75,0],k*3);continue}
   q=place(i,Math.max(t0,-1));const f=age/life;if(q.air>.02||(i==3&&q.x>-0.5&&q.x<7.9))al=0;pp.set([q.x-.72-(.3+a)*age*1.1,q.y+.05+(.5+b*1.3)*age-1.4*age*age,(sd-.5)*.16+(c-.5)*1.1*age],k*3);pc.set([.05+.2*f,al*(1-f),0],k*3)}
  pgm.attributes.position.needsUpdate=true;pgm.attributes.k.needsUpdate=true}
 track.geometry.setDrawRange(0,Math.max(0,Math.floor((P.x-.66-(s.x0-40))/.12))*6);
 // --- cameras
 const x=P.x,y=lerp(P.y,s.ground(x),.0);let fov=34;
 if(i==0){const k=ss(.2,3.6,u);cp.set(x+lerp(2.9,1.2,k),y+lerp(1.9,1.55,k),lerp(4.5,8.6,k));ct.set(x+lerp(.12,.05,k),y+lerp(1.72,1.35,k),0)}
 if(i==1){const k=u/L;cp.set(x+lerp(5.8,4.9,k),y+lerp(.55,1.0,k),lerp(2.6,1.2,k));ct.set(x+.1,y+1.38,.05)}
 if(i==2){const k=u/L;cp.set(lerp(4.0,4.4,k),lerp(1.9,1.6,k),8.3);ct.set(lerp(4.0,4.4,k),1.6,-1.5);fov=37}
 if(i==3){const k=ss(.6,2,u)*(1-ss(3,3.8,u));cp.set(x+lerp(2.6,1.3,k),lerp(1.5,y*.55+.3,k)+.25,lerp(8.4,8.8,k));ct.set(x+.25,lerp(y+1.3,y*.9+1.25,k),0);fov=36;const sk=P.land>=0?Math.exp(-P.land*6)*.09:0;cp.y+=sk*Math.sin(u*70);ct.y+=sk*Math.sin(u*63)}
 if(i==4){const k=ss(1.1,1.5,u);cp.set(x+lerp(5.0,4.4,k),y+lerp(1.75,1.95,k),lerp(2.7,2.3,k));ct.set(x+.2,y+lerp(1.55,1.62,k),0);fov=30}
 if(i==5){const k=ss(0,L,u);cp.set(x-lerp(6.4,9.6,k),y+lerp(2.1,3.0,k),lerp(1.3,.9,k));ct.set(x+2,y+lerp(1.95,2.1,k),0);fov=38}
 cp.y=Math.max(cp.y,wd.H(cp.x,cp.z)+.3);cam.fov=fov;cam.position.copy(cp);cam.lookAt(ct);cam.updateProjectionMatrix();
 const eve=i==5,sd=s.sun.clone().normalize();if(eve)sd.set(.9,.42,-.35).normalize();sunL.position.set(x,1,0).addScaledVector(sd,35);sunL.target.position.set(x,1,0);sunL.color.set(eve?'#ffb070':'#ffefd2');sunL.intensity=eve?3.4:3.0;
 hemi.color.set(eve?'#b7a8f0':'#9fc6ff');hemi.groundColor.set(eve?'#f0c0d0':'#dbe7ff');hemi.intensity=eve?2.4:1.5;rim.position.set(x-sd.x*10,5,-sd.z*12);rim.target.position.set(x,1.4,0);S.fog.color.set(eve?'#f7b08c':'#d9e6f7');S.fog.far=eve?200:230;
 wd.flakes(t,cp);rd.render(S,cam)};
window.grab=(q)=>rd.domElement.toDataURL('image/jpeg',q||.96);
window.ready=true;
