import * as T from 'three';
import {V,ss,lerp,clamp,rng,noise,fbm,paint,warp,mesh} from './util.js';
const C=h=>new T.Color(h);
const vs=`varying vec3 d;void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`;
export function sky(sun,pal){const m=new T.ShaderMaterial({side:T.BackSide,depthWrite:false,fog:false,uniforms:{s:{value:sun.clone().normalize()},a:{value:C(pal.top)},b:{value:C(pal.mid)},c:{value:C(pal.hor)},g:{value:C(pal.glow)}},vertexShader:vs,
 fragmentShader:`varying vec3 d;uniform vec3 s,a,b,c,g;
 float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5);}float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
 float fb(vec2 p){float v=0.,k=.5;for(int i=0;i<5;i++){v+=k*n(p);p=p*2.03+7.;k*=.5;}return v;}
 void main(){vec3 v=normalize(d);float y=max(v.y,0.);vec3 o=mix(c,b,smoothstep(0.,.22,y));o=mix(o,a,smoothstep(.15,.65,y));
 float k=max(dot(v,s),0.);o+=g*(pow(k,6.)*.28+pow(k,60.)*.5);o=mix(o,vec3(1.,.95,.78)*1.3,smoothstep(.9975,.9982,k));
 vec2 q=vec2(atan(v.z,v.x)*3.2,v.y*9.);float cl=smoothstep(.52,.74,fb(q+3.))*smoothstep(.03,.14,y)*(1.-smoothstep(.35,.6,y));o=mix(o,mix(vec3(1.,.93,.9),g+vec3(.35),pow(k,3.)*.6),cl*.8);
 gl_FragColor=vec4(o,1.);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 }`});const o=new T.Mesh(new T.SphereGeometry(400,48,32),m);o.frustumCulled=false;return o}
function tree(r){const g=new T.Group(),h=2.6+r()*2,n=5,gm=new T.MeshStandardMaterial({vertexColors:true,roughness:.9});
 const tr=mesh(new T.CylinderGeometry(.12,.17,.8,12),new T.MeshStandardMaterial({color:'#6b4027'}),0,.35,0);g.add(tr);
 const c1=C('#1f7f6b'),c2=C('#0f5a57'),sn=C('#f6f9ff'),sd=r()*50;
 for(let i=0;i<n;i++){const u=i/n,rad=lerp(1.05,.36,u)*h/3.6,hh=h*.36,y=.55+u*h*.78;
  const c=warp(new T.ConeGeometry(rad,hh,60,14),v=>{const a=Math.atan2(v.z,v.x),q=1-(v.y/hh+.5),s=1+.13*Math.sin(a*9+i*2)*q+.1*(noise(a*3+sd+20,i*5)-.5);v.x*=s;v.z*=s;v.y-=.16*q*q*(1+Math.sin(a*9+i*2)*.5)});
  paint(c,v=>0);paint(c,(v,k)=>{const q=1-(v.y/hh+.5),a=Math.atan2(v.z,v.x);k.copy(c2).lerp(c1,q);k.lerp(sn,1-ss(.5,.62,q+.18*Math.sin(a*9+i*2)*.6+.25*(noise(a*4+sd+20,q*3+i)-.5)))});
  const o=mesh(c,gm,0,y,0);g.add(o)}return g}
function mountain(r){const h=22+r()*24,w=h*1.05,sd=r()*90,g=new T.PlaneGeometry(w*2,w*2,110,110);g.rotateX(-Math.PI/2);
 warp(g,v=>{const d=Math.hypot(v.x,v.z)/w,rd=1-Math.abs(2*fbm(v.x*.07+sd+40,v.z*.07+sd+40,5)-1);v.y=Math.max(-2,h*Math.pow(clamp(1-d),1.15)*(.55+.62*rd)-1)});
 const nr=g.attributes.normal,rk=C('#6a7cae'),sn=C('#f3f6ff');paint(g,(v,k,i)=>{k.copy(rk).lerp(sn,ss(.5,.72,nr.getY(i)+.25*(fbm(v.x*.2+50,v.z*.2+50)-.5)+.12*v.y/h))});
 return new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.95}))}
export function igloo(){const g=new T.Group(),m=new T.MeshPhysicalMaterial({color:'#eaf4ff',roughness:.6});const r=rng(4);
 for(let j=0;j<6;j++){const p=j/6*1.45,rr=Math.cos(p)*1.5,n=Math.max(5,Math.round(rr*9));for(let i=0;i<n;i++){const a=(i+(j%2)*.5)/n*Math.PI*2;const b=mesh(new T.BoxGeometry(.3,.4,rr*6.28/n*.95),m);b.position.set(Math.cos(a)*rr,.2+Math.sin(p)*1.5,Math.sin(a)*rr);b.rotation.set(0,-a,p,'YXZ');g.add(b)}}
 const dm=mesh(new T.SphereGeometry(1.45,40,24,0,7,0,1.57),m);g.add(dm);
 const t=mesh(new T.TorusGeometry(.55,.2,14,32,Math.PI),m,0,0,1.55);g.add(t);const h=mesh(new T.CircleGeometry(.5,32,0,Math.PI),new T.MeshBasicMaterial({color:'#ffb454'}),0,0,1.56);h.castShadow=false;g.add(h);return g}
export function build(sc){// sc:{seed,x0,sun,pal,ground(x),river}
 const g=new T.Group(),r=rng(sc.seed),X=sc.x0;
 const H=(x,z)=>{const s=ss(1.3,4,Math.abs(z));let y=sc.ground(x)+.07*s+s*(1.1*fbm(x*.16+90+sc.seed,z*.16+90)-.4)+Math.pow(Math.max(0,Math.abs(z)-7),1.25)*.09;
  if(sc.river){const c=(sc.river[0]+sc.river[1])/2,hw=(sc.river[1]-sc.river[0])/2+(Math.abs(z)>1.6?.5*(noise(z*.7+30,3)-.3):0),e=Math.abs(x-c);y=lerp(-2.4,y,ss(hw-.25,hw+.12,e))}return y};
 g.H=H;
 const nx=520,nz=190,P=[],ix=[];const zz=j=>{const u=j/nz*2-1;return Math.sign(u)*(Math.abs(u)*9+Math.pow(Math.abs(u),3)*70)};
 const xx=i=>{const u=i/nx*2-1;return X+u*28+Math.pow(u,3)*70};
 for(let i=0;i<=nx;i++)for(let j=0;j<=nz;j++){const x=xx(i),z=zz(j);P.push(x,H(x,z),z);if(i<nx&&j<nz){const a=i*(nz+1)+j,b=a+nz+1;ix.push(a,a+1,b,b,a+1,b+1)}}
 const G=new T.BufferGeometry();G.setAttribute('position',new T.Float32BufferAttribute(P,3));G.setIndex(ix);G.computeVertexNormals();
 const sn=C('#f5f8ff'),pa=C('#c6dcf3'),ice=C('#6fc3e6');paint(G,(v,k)=>{const e=1.0+.22*(noise(v.x*1.1+70,v.z>0?3:9)-.5);k.copy(pa).lerp(sn,ss(e-.12,e+.18,Math.abs(v.z)));k.multiplyScalar(.95+.09*fbm(v.x*2+99,v.z*2+99,3));if(sc.river&&v.y<-.35)k.lerp(ice,.85)});
 const gm=new T.MeshPhysicalMaterial({vertexColors:true,roughness:.8,sheen:.3,sheenColor:C('#cfe0ff')});const gr=new T.Mesh(G,gm);gr.receiveShadow=true;gr.castShadow=!!sc.river;g.add(gr);
 if(sc.river){const w=new T.Mesh(new T.PlaneGeometry(sc.river[1]-sc.river[0]+4,160,30,300),new T.MeshPhysicalMaterial({color:'#0a6fae',emissive:'#0a7fb0',emissiveIntensity:.45,roughness:.4,envMapIntensity:.5}));w.rotation.x=-Math.PI/2;w.position.set((sc.river[0]+sc.river[1])/2,-.95,0);w.receiveShadow=true;g.add(w);
  for(let i=0;i<26;i++){const f=mesh(new T.CylinderGeometry(.25+r()*.55,.3+r()*.5,.18,7),new T.MeshStandardMaterial({color:'#f2f9ff',roughness:.7}),lerp(sc.river[0]+1,sc.river[1]-1,r()),-.93,-r()*34+5);f.rotation.y=r()*6;g.add(f)}}
 const T0=[];for(let i=0;i<7;i++)T0.push(tree(r));
 for(let i=0;i<sc.trees;i++){const x=X+(r()*2-1)*46,z=(r()<sc.side?-1:1)*(3.6+Math.pow(r(),1.5)*26);if(sc.river&&x>sc.river[0]-1.5&&x<sc.river[1]+1.5)continue;if(sc.clear&&sc.clear(x,z))continue;const t=T0[i%7].clone();t.position.set(x,H(x,z)-.12,z);t.rotation.y=r()*6;t.scale.setScalar(.75+r()*.6);g.add(t)}
 for(let i=0;i<60;i++){const s=(r()<.5?-1:1),x=X+(r()*2-1)*28,z=s*(1.7+r()*3);if(sc.river&&x>sc.river[0]-1&&x<sc.river[1]+1)continue;if(sc.clear&&sc.clear(x,z))continue;const q=.1+r()*.22,o=mesh(warp(new T.SphereGeometry(1,20,14),v=>v.multiplyScalar(.9+.2*noise(v.x*2+9+i,v.z*2+9))),new T.MeshStandardMaterial({color:'#f3f7ff',roughness:.85}),x,H(x,z),z);o.scale.set(q*1.5,q,q*1.2);g.add(o)}
 const M=[mountain(r),mountain(r),mountain(r)];for(let i=0;i<26;i++){const a=i/26*6.283+r()*.15,d=105+r()*40,m=M[i%3].clone();if(sc.low){const e=Math.abs(Math.atan2(Math.sin(a+.09),Math.cos(a+.09)));m.scale.y=lerp(.22,1,ss(.15,.75,e))}m.position.set(X+Math.cos(a)*d,-3,Math.sin(a)*d);m.rotation.y=r()*6;g.add(m)}
 g.add(Object.assign(sky(sc.sun,sc.pal)));g.children.at(-1).position.set(X,-6,0);
 // falling snow
 const N=900,fp=new Float32Array(N*3),b=[];for(let i=0;i<N;i++)b.push([r()*26,r()*12,r()*26,r()*6,.5+r()*.7]);const fg=new T.BufferGeometry();fg.setAttribute('position',new T.BufferAttribute(fp,3));
 const cv=document.createElement('canvas');cv.width=cv.height=32;const c2=cv.getContext('2d'),gd=c2.createRadialGradient(16,16,0,16,16,16);gd.addColorStop(0,'#fff');gd.addColorStop(.5,'#ffffffcc');gd.addColorStop(1,'#fff0');c2.fillStyle=gd;c2.fillRect(0,0,32,32);
 const fl=new T.Points(fg,new T.PointsMaterial({map:new T.CanvasTexture(cv),size:.075,transparent:true,opacity:.9,depthWrite:false,fog:false}));fl.frustumCulled=false;g.add(fl);const md=(a,n)=>((a%n)+n)%n;
 g.flakes=(t,c)=>{b.forEach((q,i)=>{fp[i*3]=c.x-13+md(q[0]-c.x-t*1.1+Math.sin(t+q[3])*.3,26);fp[i*3+1]=c.y-6+md(q[1]-c.y-t*q[4],12);fp[i*3+2]=c.z-13+md(q[2]-c.z+Math.cos(t*.8+q[3])*.3,26)});fg.attributes.position.needsUpdate=true};
 g.puffMap=cv;return g}
