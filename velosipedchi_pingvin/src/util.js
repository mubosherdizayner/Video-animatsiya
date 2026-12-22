import * as T from 'three';
export const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
export const ss=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
export const lerp=(a,b,k)=>a+(b-a)*k;
export const V=(x,y,z)=>new T.Vector3(x,y,z);
export const rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const h2=(x,y)=>{let n=Math.imul(x,374761393)+Math.imul(y,668265263)|0;n=Math.imul(n^n>>>13,1274126177);return((n^n>>>16)>>>0)/4294967296};
export const noise=(x,y)=>{const i=Math.floor(x),j=Math.floor(y);let a=x-i,b=y-j;a=a*a*(3-2*a);b=b*b*(3-2*b);
 return lerp(lerp(h2(i,j),h2(i+1,j),a),lerp(h2(i,j+1),h2(i+1,j+1),a),b)};
export const fbm=(x,y,o=4)=>{let s=0,a=.5;for(let i=0;i<o;i++){s+=a*noise(x,y);x=x*2.03+17;y=y*2.03+9;a*=.5}return s};
// colour a geometry per vertex
export function paint(g,f){const p=g.attributes.position,c=new Float32Array(p.count*3),k=new T.Color(),v=V(0,0,0);
 for(let i=0;i<p.count;i++){v.fromBufferAttribute(p,i);f(v,k,i);c.set([k.r,k.g,k.b],i*3)}
 g.setAttribute('color',new T.BufferAttribute(c,3));return g}
export function warp(g,f){const p=g.attributes.position,v=V(0,0,0);for(let i=0;i<p.count;i++){v.fromBufferAttribute(p,i);f(v);p.setXYZ(i,v.x,v.y,v.z)}g.computeVertexNormals();return g}
export const mesh=(g,m,x=0,y=0,z=0)=>{const o=new T.Mesh(g,m);o.position.set(x,y,z);o.castShadow=o.receiveShadow=true;return o};
export function rod(a,b,r,m,r2=r){const d=b.clone().sub(a),o=mesh(new T.CylinderGeometry(r2,r,d.length(),20),m);
 o.position.copy(a).addScaledVector(d,.5);o.quaternion.setFromUnitVectors(V(0,1,0),d.normalize());return o}
// deformable limb following a curve; wid/thk(t) = half sizes
export class Limb{
 constructor(mat,wid,thk,n=28,m=18){this.n=n;this.m=m;this.wid=wid;this.thk=thk;const g=this.g=new T.BufferGeometry(),N=(n+1)*(m+1);
  this.p=new Float32Array(N*3);const uv=new Float32Array(N*2),ix=[];
  for(let i=0;i<=n;i++)for(let j=0;j<=m;j++){uv.set([j/m,i/n],(i*(m+1)+j)*2);if(i<n&&j<m){const a=i*(m+1)+j,b=a+m+1;ix.push(a,a+1,b,b,a+1,b+1)}}
  g.setAttribute('position',new T.BufferAttribute(this.p,3));g.setAttribute('uv',new T.BufferAttribute(uv,2));g.setIndex(ix);
  this.o=mesh(g,mat);this.o.frustumCulled=false}
 set(pts,ref=V(0,0,1)){const c=new T.CatmullRomCurve3(pts,false,'centripetal'),{n,m,p}=this;
  for(let i=0;i<=n;i++){const t=i/n,q=c.getPoint(t),T0=c.getTangent(t),N=new T.Vector3().crossVectors(T0,ref).normalize(),B=new T.Vector3().crossVectors(N,T0);
   const w=this.wid(t),h=this.thk(t);
   for(let j=0;j<=m;j++){const a=j/m*Math.PI*2,x=Math.cos(a)*w,y=Math.sin(a)*h,k=(i*(m+1)+j)*3;
    p[k]=q.x+N.x*x+B.x*y;p[k+1]=q.y+N.y*x+B.y*y;p[k+2]=q.z+N.z*x+B.z*y}}
  this.g.attributes.position.needsUpdate=true;this.g.computeVertexNormals()}
}
export function bumpTex(kind,rx,ry){const c=document.createElement('canvas');c.width=c.height=128;const x=c.getContext('2d'),r=rng(5);
 x.fillStyle='#777';x.fillRect(0,0,128,128);
 if(kind=='knit'){for(let i=0;i<4;i++)for(let j=-1;j<5;j++)for(const s of[-1,1]){x.save();x.translate(i*32+16+s*7.5,j*32+16);x.rotate(s*-.5);
   const g=x.createRadialGradient(0,0,1,0,0,17);g.addColorStop(0,'#fff');g.addColorStop(1,'#222');x.fillStyle=g;x.beginPath();x.ellipse(0,0,7.5,18,0,0,7);x.fill();x.restore()}}
 else if(kind=='weave'){for(let i=0;i<4;i++)for(let j=0;j<4;j++){const o=(i+j)%2,g=o?x.createLinearGradient(i*32,0,i*32+32,0):x.createLinearGradient(0,j*32,0,j*32+32);g.addColorStop(0,'#111');g.addColorStop(.5,'#fff');g.addColorStop(1,'#111');x.fillStyle=g;x.fillRect(i*32,j*32,32,32)}}
 else for(let i=0;i<2600;i++){x.strokeStyle=r()>.5?'#aaa':'#444';const a=r()*128,b=r()*128;x.beginPath();x.moveTo(a,b);x.lineTo(a+r()*4-2,b+7);x.stroke()}
 const t=new T.CanvasTexture(c);t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(rx,ry);t.anisotropy=4;return t}
