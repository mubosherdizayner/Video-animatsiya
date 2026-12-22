import * as T from 'three';
import {V,ss,lerp,clamp,paint,warp,mesh,rod,Limb,bumpTex,noise} from './util.js';
const C=h=>new T.Color(h);
const std=(color,o={})=>new T.MeshPhysicalMaterial({color,roughness:.55,...o});
const fur=()=>std('#fff',{vertexColors:true,roughness:.7,sheen:.5,sheenRoughness:.5,sheenColor:C('#7f9fd8'),bumpMap:bumpTex('fur',6,6),bumpScale:.6});
const NAVY=C('#1c2c50'),WHITE=C('#fffaf0'),GREY=C('#8794ab');
const orange=std('#ff8a12',{roughness:.4,clearcoat:.3});
const black=std('#0b0a10',{roughness:.06,clearcoat:1,clearcoatRoughness:.03});
const shine=new T.MeshBasicMaterial({color:'#fff'}), iris=new T.MeshBasicMaterial({color:'#7a4a2c'});
const pink=new T.MeshStandardMaterial({color:'#ff8d8d',roughness:.9,transparent:true,opacity:.6,depthWrite:false});
const dir=(yaw,p)=>V(Math.cos(p)*Math.cos(yaw),Math.sin(p),Math.cos(p)*Math.sin(yaw));
const knit=(c,rx,ry)=>std(c,{roughness:.9,bumpMap:bumpTex('knit',rx,ry),bumpScale:3,sheen:.6,sheenColor:C('#fff')});
function eye(R,yaw,pitch,r){const e=new T.Group(),d=dir(yaw,pitch);e.position.copy(d).multiplyScalar(R);e.quaternion.setFromUnitVectors(V(1,0,0),d);
 const i=new T.Group();e.add(i);const b=mesh(new T.SphereGeometry(r,32,24),black);b.scale.set(.42,1.18,1);b.castShadow=false;i.add(b);
 const ir=mesh(new T.SphereGeometry(r*.62,24,16),iris,r*.2,-r*.42,0);ir.scale.set(.42,.7,1);ir.castShadow=false;i.add(ir);
 const h=mesh(new T.SphereGeometry(r*.3,16,12),shine,r*.36,r*.45,r*.28);h.scale.x=.4;h.castShadow=false;i.add(h);
 const h2=mesh(new T.SphereGeometry(r*.13,12,8),shine,r*.42,-r*.35,-r*.3);h2.scale.x=.4;h2.castShadow=false;i.add(h2);e.inner=i;return e}
function headGeo(R,dark,eyR){const E=[dir(.5,.16),dir(-.5,.16)],ch=dir(0,-.45);
 return paint(warp(new T.SphereGeometry(R,150,110),v=>{v.z*=1.05;v.y*=.95}),(v,k)=>{const n=v.clone().normalize();
  const d=Math.min(n.angleTo(E[0]),n.angleTo(E[1]),n.angleTo(ch)-.18);k.copy(dark).lerp(WHITE,1-ss(eyR-.02,eyR+.02,d))})}
function beak(s){const g=new T.Group(),mk=(sy)=>{const m=mesh(warp(new T.SphereGeometry(1,32,24),v=>{const t=(v.x+1)/2;v.z*=lerp(1,.35,t*t);v.y=v.y*lerp(1,.4,t)-(t*t)*.25*(sy>0?1:.0)}),orange);return m};
 const u=mk(1),l=mk(-1);u.scale.set(.17*s,.07*s,.12*s);l.scale.set(.13*s,.045*s,.095*s);u.position.set(.05*s,.02*s,0);
 const lp=new T.Group();lp.add(l);l.position.set(.04*s,-.015*s,0);g.add(u,lp);
 const mouth=mesh(new T.SphereGeometry(.09*s,20,14),std('#8d2438'),.01*s,-.01*s,0);mouth.scale.set(.9,.5,.9);g.add(mouth);g.low=lp;return g}
export function penguin({scarf='#e8263a',hat='#ffc21a',tail=true}={}){
 const g=new T.Group(),torso=new T.Group();g.add(torso);const fm=fur();
 const prof=y=>{const a=Math.sqrt(Math.max(0,1-y*y));return a*(1-.17*y-.1*y*y)};
 const body=mesh(paint(warp(new T.SphereGeometry(1,140,110),v=>{const r=Math.hypot(v.x,v.z)||1e-6,k=prof(v.y)/r;v.x*=k*.5;v.z*=k*.5;v.y*=.62}),(v,k)=>{
   let a=Math.abs(Math.atan2(v.z,v.x)),lim=1.0-.25*ss(.1,.55,v.y)+.1*Math.sin(v.y*3);lim*=ss(-.6,-.3,v.y);k.copy(NAVY).lerp(WHITE,1-ss(lim-.03,lim+.03,a))}),fm,0,.42,0);torso.add(body);
 const tl=mesh(new T.ConeGeometry(.16,.4,24),std('#1c2c50',{roughness:.7}),-.48,.0,0);tl.scale.z=1.2;tl.rotation.z=1.9;torso.add(tl);
 const head=new T.Group();head.position.set(.05,1.2,0);torso.add(head);
 head.add(mesh(headGeo(.43,NAVY,.5),fm));
 const eyes=[eye(.415,.47,.14,.105),eye(.415,-.47,.14,.105)];head.add(...eyes);
 for(const s of[1,-1]){const d=dir(s*.8,-.2),c=mesh(new T.CircleGeometry(.075,24),pink);c.position.copy(d).multiplyScalar(.447);c.quaternion.setFromUnitVectors(V(0,0,1),d);c.castShadow=false;head.add(c)}
 const brow=[1,-1].map(s=>{const b=mesh(new T.CapsuleGeometry(.017,.09,6,12),std('#1c2c50'));const d=dir(s*.45,.47);b.position.copy(d).multiplyScalar(.425);b.rotation.x=Math.PI/2;head.add(b);b.s=s;b.y0=b.position.y;return b});
 const bk=beak(1.15);bk.position.set(.42,-.06,0);head.add(bk);
 if(hat){const hm=knit(hat,14,5),h=mesh(new T.SphereGeometry(.455,64,32,0,7,0,1.12),hm);h.scale.set(1,1.12,1.05);h.position.y=.0;
  const rim=mesh(new T.TorusGeometry(.4,.062,20,72),knit('#ffffff',30,2),0,.2,0);rim.rotation.x=Math.PI/2;rim.scale.set(1.02,1.07,1.25);
  const pom=mesh(warp(new T.IcosahedronGeometry(.13,24),v=>v.multiplyScalar(.82+.36*noise(v.x*70+50+v.y*31,v.z*70+50+v.y*47))),std('#fff',{roughness:1}),0,.6,0);
  const hg=new T.Group();hg.add(h,rim,pom);hg.rotation.z=.2;hg.position.set(-.03,.02,0);head.add(hg);head.pom=pom}
 const sm=scarf&&knit(scarf,26,3);let tails=[];
 if(scarf){const t=mesh(new T.TorusGeometry(.32,.095,24,72),sm,.03,.86,0);t.rotation.x=Math.PI/2;t.scale.z=.95;torso.add(t);
  if(tail)for(let i=0;i<2;i++){const m=knit(scarf,2,10);const L=new Limb(m,t=>.12*(1+.12*t)*(t>.995?.6:1),()=>.028,44,12);tails.push(L);g.add(L.o)}}
 const fl=std('#22345e',{roughness:.7,sheen:.4,sheenColor:C('#7f9fd8')});
 const arms=[1,-1].map(s=>{const L=new Limb(fl,t=>.135*Math.sqrt(clamp(1.02-Math.pow(t,3.2)))*(.75+.25*Math.sin(t*3.1)),t=>.065*Math.sqrt(clamp(1.02-t*t*t)));g.add(L.o);return L});
 const legs=[1,-1].map(()=>{const L=new Limb(fl,t=>lerp(.19,.075,ss(0,.85,t)),t=>lerp(.17,.07,ss(0,.85,t)));g.add(L.o);return L});
 const feet=[1,-1].map(()=>{const f=new T.Group();for(const a of[-.38,0,.38]){const o=mesh(new T.SphereGeometry(1,24,16),orange);o.scale.set(.15,.045,.06);o.position.set(.1*Math.cos(a),0,.1*Math.sin(a)*1.3);o.rotation.y=-a;f.add(o)}
   const h=mesh(new T.SphereGeometry(.075,20,14),orange);h.scale.y=.75;f.add(h);g.add(f);return f});
 g.pose=(t,p)=>{const q={lean:0,yaw:0,pitch:0,roll:0,blink:0,shock:0,open:.15,brow:0,tw:0,squash:0,wind:1,...p};
  torso.rotation.set(q.tw,0,-q.lean);torso.scale.set(1+q.squash*.5,1-q.squash,1+q.squash*.5);head.rotation.set(q.roll,q.yaw,q.pitch+q.lean*.8,'YZX');torso.updateMatrix();
  for(const e of eyes){const s=1+q.shock*.3;e.inner.scale.set(1,s*lerp(1,.1,q.blink),s)}
  brow.forEach(b=>{b.position.y=b.y0+q.shock*.012;b.rotation.y=0;b.rotation.x=Math.PI/2+b.s*q.brow});
  bk.low.rotation.z=-q.open*.9;
  [1,-1].forEach((s,i)=>{const sh=V(.03,.68,s*.3).applyMatrix4(torso.matrix),h=q.hands[i],e=q.elbow?.[i]??V(-.08,-.1,s*.16);
   const mid=sh.clone().lerp(h,.5).add(e);arms[i].set([sh,mid,h]);
   const hip=V(0,.06,s*.2),f=q.feet[i],D=f.clone().sub(hip),L=q.leg??.46,l=Math.min(D.length(),2*L-.001),k=Math.sqrt(L*L-l*l/4);
   const n=V(-D.y,D.x,0).normalize();const kn=hip.clone().lerp(f,.5).addScaledVector(n,k);kn.z+=s*.05;legs[i].set([hip,kn,f.clone().add(V(-.01,.03,0))]);
   feet[i].position.copy(f);feet[i].rotation.z=q.toe?.[i]??0});
  const nk=V(-.27,.88,.08).applyMatrix4(torso.matrix);
  tails.forEach((L,i)=>{const P=[],len=i?.95:1.25;for(let k=0;k<=8;k++){const u=k/8,A=u*.24*q.wind,ph=t*11-u*6+i*1.3;
    P.push(V(nk.x-u*len*(.55+.45*q.wind),nk.y-u*u*(.55-.4*q.wind)+Math.sin(ph)*A*.75-i*.1*u,nk.z+(i?-.2:0)+Math.sin(ph*.8+1)*A*.7))}L.set(P)});
 };g.head=head;g.torso=torso;return g}
export function chick(){const g=new T.Group(),fm=fur();
 const b=mesh(paint(new T.SphereGeometry(.2,60,40),(v,k)=>k.copy(GREY).lerp(C('#dfe5ee'),ss(.0,.12,v.x))),fm,0,0,0);b.scale.y=1.2;g.add(b);
 const h=new T.Group();h.position.y=.32;g.add(h);h.add(mesh(headGeo(.215,C('#2a3352'),.56),fm));
 const E=[eye(.205,.5,.1,.06),eye(.205,-.5,.1,.06)];h.add(...E);const bk=beak(.5);bk.position.set(.205,-.03,0);h.add(bk);
 for(let i=0;i<3;i++){const f=rod(V(0,.2,0),V(-.06+i*.05,.31,(i-1)*.04),.014,std('#2a3352'),.004);h.add(f)}
 for(const s of[1,-1]){const d=dir(s*.85,-.22),c=mesh(new T.CircleGeometry(.04,20),pink);c.position.copy(d).multiplyScalar(.226);c.quaternion.setFromUnitVectors(V(0,0,1),d);c.castShadow=false;h.add(c)}
 const w=[1,-1].map(s=>{const p=new T.Group();p.position.set(0,.1,s*.17);const m=mesh(new T.SphereGeometry(.1,24,16),std('#6f7c95',{roughness:.8}),0,-.08,0);m.scale.set(.6,1.2,.3);p.add(m);g.add(p);return p});
 g.head=h;g.beak=bk;g.pose=({yaw=0,pitch=0,roll=0,blink=0,open=0,wing=0})=>{h.rotation.set(roll,yaw,pitch,'YZX');E.forEach(e=>e.inner.scale.y=lerp(1,.1,blink));bk.low.rotation.z=-open;w.forEach((p,i)=>p.rotation.x=(i?1:-1)*(.3+wing))};
 return g}
export function fish(c='#4fb4e8'){const g=new T.Group(),m=std(c,{roughness:.22,metalness:.25,clearcoat:.8,vertexColors:true}),k0=C('#fff');
 const b=mesh(paint(warp(new T.SphereGeometry(1,48,32),v=>{const t=(v.x+1)/2;v.y*=.36*lerp(.45,1.1,t);v.z*=.2*lerp(.4,1.1,t)}),(v,k)=>k.set('#fff').multiplyScalar(lerp(1.6,.8,ss(-.25,.2,v.y)))),m);b.scale.setScalar(.22);g.add(b);
 for(const s of[1,-1]){const f=mesh(new T.SphereGeometry(.1,20,12),std(c,{roughness:.3}),-.27,s*.055,0);f.scale.set(1,.48,.18);f.rotation.z=-s*.75;g.add(f);
  g.add(mesh(new T.SphereGeometry(.022,12,10),shine,.13,.025,s*.038),mesh(new T.SphereGeometry(.013,10,8),black,.137,.026,s*.054))}
 const d=mesh(new T.SphereGeometry(.07,16,10),std(c,{roughness:.3}),0,.08,0);d.scale.set(1.2,.6,.15);g.add(d);return g}
export const R=.42;
export function bicycle(){const g=new T.Group();
 const paintM=std('#10b5b0',{roughness:.22,clearcoat:1,clearcoatRoughness:.08}),chrome=std('#dfe6ee',{metalness:.9,roughness:.22}),tyre=std('#2b2b33',{roughness:.85}),cream=std('#fff1d6',{roughness:.5}),brown=std('#8a4a23',{roughness:.5}),red=std('#ff4a3d',{roughness:.3,clearcoat:1});
 const RW=V(-.66,R,0),FW=V(.68,R,0),BB=V(-.1,.4,0),ST=V(-.32,.86,0),HT=V(.42,.98,0),HB=V(.47,.8,0);
 const wheel=p=>{const w=new T.Group();w.position.copy(p);w.add(mesh(new T.TorusGeometry(R-.045,.047,20,80),tyre),mesh(new T.TorusGeometry(R-.095,.02,12,80),cream));
  for(let i=0;i<6;i++){const a=i*Math.PI/3;w.add(rod(V(0,0,0),V(Math.cos(a)*(R-.1),Math.sin(a)*(R-.1),0),.009,chrome))}
  const h=mesh(new T.CylinderGeometry(.045,.045,.12,24),chrome);h.rotation.x=Math.PI/2;w.add(h);
  const rf=mesh(new T.SphereGeometry(.035,16,12),red,.2,0,0);rf.scale.z=.5;w.add(rf);return w};
 const rw=wheel(RW),fw=wheel(FW);g.add(rw,fw);
 g.add(rod(BB,ST,.036,paintM),rod(BB,HB,.042,paintM),rod(V(-.27,.76,0),HT,.036,paintM),rod(ST,V(-.34,.96,0),.025,chrome),rod(HB,HT,.045,paintM));
 for(const s of[.075,-.075]){g.add(rod(V(RW.x,RW.y,s),V(BB.x,BB.y,s*.5),.022,paintM),rod(V(RW.x,RW.y,s),V(-.29,.8,s*.5),.022,paintM),rod(V(FW.x,FW.y,s),V(.5,.83,s*.8),.024,paintM))}
 g.add(rod(V(.5,.83,-.07),V(.5,.83,.07),.028,paintM));
 for(const w of[RW,FW]){const f=mesh(new T.TorusGeometry(R+.035,.03,10,48,2.0),paintM,w.x,w.y,0);f.scale.z=2;f.rotation.z=w==RW?.95:.75;g.add(f)}
 for(const p of [BB,HT,HB,V(-.27,.76,0)])g.add(mesh(new T.SphereGeometry(.05,20,14),paintM,p.x,p.y,p.z));
 const seat=mesh(warp(new T.SphereGeometry(1,40,24),v=>{v.z*=lerp(1,.35,(v.x+1)/2)}),brown,-.34,.99,0);seat.scale.set(.24,.065,.17);g.add(seat);
 g.add(rod(HT,V(.4,1.16,0),.026,chrome));
 const bar=new Limb(chrome,()=>.022,()=>.022,40,12);bar.set([V(.24,1.19,-.42),V(.34,1.2,-.36),V(.43,1.17,-.16),V(.41,1.16,0),V(.43,1.17,.16),V(.34,1.2,.36),V(.24,1.19,.42)],V(0,1,0));g.add(bar.o);
 for(const s of[1,-1])g.add(rod(V(.32,1.2,s*.37),V(.2,1.19,s*.45),.036,brown));
 const bell=mesh(new T.SphereGeometry(.055,24,12,0,7,0,1.6),std('#ffcf3a',{metalness:.8,roughness:.2}),.41,1.2,.2);g.add(bell);g.bell=bell;
 const lamp=mesh(new T.SphereGeometry(.06,24,16),std('#fff3b8',{emissive:'#ffd870',emissiveIntensity:.8}),.66,.86,0);g.add(lamp);
 // basket
 const bs=new T.Group();bs.position.set(.72,.98,0);g.add(bs);const wv=std('#d79a52',{roughness:.8,bumpMap:bumpTex('weave',7,3),bumpScale:5,side:T.DoubleSide});
 const wall=mesh(new T.CylinderGeometry(.25,.2,.27,48,1,true),wv,0,.13,0);wall.scale.z=1.15;const bot=mesh(new T.CylinderGeometry(.2,.2,.02,40),wv);bot.scale.z=1.15;
 const lip=mesh(new T.TorusGeometry(.25,.026,14,60),std('#b9763a',{roughness:.7}),0,.27,0);lip.rotation.x=Math.PI/2;lip.scale.y=1.15;bs.add(wall,bot,lip,rod(V(-.2,.1,0),V(-.32,.1,0),.02,chrome));g.basket=bs;
 // crank
 const ck=new T.Group();ck.position.copy(BB);g.add(ck);const ring=mesh(new T.TorusGeometry(.105,.016,10,48),chrome,0,0,.06);ck.add(ring);const CR=.155;
 for(const s of[1,-1])ck.add(rod(V(0,0,s*.09),V(s*CR,0,s*.1),.017,chrome));for(let i=0;i<5;i++)ck.add(rod(V(0,0,.06),V(.1*Math.cos(i*1.257),.1*Math.sin(i*1.257),.06),.01,chrome));
 const ped=[1,-1].map(s=>{const p=mesh(new T.BoxGeometry(.15,.03,.12),tyre);g.add(p);return p});
 for(const s of[1,-1])g.add(rod(V(BB.x,BB.y+s*.105,.06),V(RW.x,RW.y+s*.05,.06),.009,tyre));
 g.drive=(d,ca)=>{rw.rotation.z=fw.rotation.z=-d/R;ck.rotation.z=-ca;return[1,-1].map((s,i)=>{const p=V(BB.x+s*CR*Math.cos(ca),BB.y-s*CR*Math.sin(ca),s*.18);ped[i].position.copy(p);return p.add(V(-.03,.055,0))})};
 return g}
