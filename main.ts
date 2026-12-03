import{existsSync as E,mkdirSync as D,readdirSync as R,readFileSync as F,writeFileSync as W}from'node:fs';
import{join as J}from'node:path';
const G=Float64Array,I=Int32Array,U=Uint8Array,{min:mn,max:Y,abs:ab,log:lg,exp:X0,ceil:ce,imul:im}=Math,P2=2**256,I2=2**-256,
SC=[[.6,.025,40,300,35,10,10,0,0,0,1,0,0,950,1,85e3],[.5,.03,999,260,25,8,8,0,0,0,0,0,0,0,0,65e3],[.55,.022,35,300,35,10,10,.1,1,1,1,0,0,1100,1,75e3],[.55,.022,35,300,35,10,11,0,0,0,1,.7,2674,1400,1,75e3],[.55,.022,35,300,35,10,11,0,0,0,1,.7,1337,1200,0,75e3],[.45,.02,35,300,38,10,9,0,0,1,0,0,0,1200,1,75e3]],
dn=(s,i)=>{let h=(s^im(i+1,2654435761))>>>0;h^=h>>>16;h=im(h,2246822519)>>>0;h^=h>>>13;return h/4294967295*2-1;},
sg=u=>1/(1+X0(-mn(8,Y(-8,u)))),
sv=X=>{
let L=X.trim().split(/\r?\n/),[w,h]=L[0].split(/\s+/).map(Number),t=h+w,n=w*h,C=[],K=new I(t);
for(let i=0;i<t;i++){let s=L[1+i].trim(),c=!s||s==='0'?[]:s.split(/\s+/).map(Number),m=c.length?c.length-1:0;C[i]=c;for(let x of c)m+=x;K[i]=Y(0,(i<h?w:h)-m);}
let m=Y(w,h),m1=m+1,ds=((m>>1)+3)*m1,gf=()=>new G(n),dy=c=>[c/w|0,h+c%w],w0=new G(m),z1=new I(m1),s1=new I(m1),p1=new G(m1),sf=new G(ds),sb=new G(ds),y0=new G(m),y1=new G(m),lb=new U(m),lo=new U(m),eb=new G(m),lp=new G(m),iq=new U(t),qk=new G(t),lu=new I(t),
rd=(g,l,z)=>{let r=l<h,q=r?w:h,s=r?1:w,u=0;for(let i=0,p=r?l*w:l-h;i<q;i++,p+=s){let v=g[p];if(z)lb[i]=v;if(!v)u++;}return u;},
uk=g=>{let u=0;for(let i=0;i<n;i++)if(!g[i])u++;return u;},
pr=(a,b)=>{if(z1[b]!==z1[a])return 0;let v=p1[b]/p1[a];for(let j=s1[b]-s1[a];j>0;j--)v*=I2;return v;},
dp=(A,q,c,ex,md)=>{
let k=c.length;if(!k){let e=1;for(let i=0;i<q;i++){if(A[i]===1)return 0;if(md===2)lo[i]=2;else if(md&&ex&&!A[i])e*=1-sg(ex[i]);}if(md===1)y0.fill(e,0,q),y1.fill(0,0,q);return e>0?e:0;}
let ml=k-1;for(let v of c){if(v<=0)return 0;ml+=v;}if(ml>q)return 0;
z1[0]=s1[0]=0;p1[0]=1;
for(let i=0;i<q;i++){let v=A[i],a,b;if(v===1)a=0,b=1;else if(v===2)a=1,b=0;else if(!ex)a=b=1;else b=sg(ex[i]),a=1-b;w0[i]=a;if(!b)z1[i+1]=z1[i]+1,s1[i+1]=s1[i],p1[i+1]=p1[i];else{let z=p1[i]*b,o=s1[i];if(z<1e-100)z*=P2,o++;z1[i+1]=z1[i];s1[i+1]=o;p1[i+1]=z;}}
let V=q+1,kr=k*V;sf[0]=1;for(let i=1;i<=q;i++)sf[i]=sf[i-1]*w0[i-1];
for(let j=1;j<=k;j++){let B=c[j-1],r=j*V,p0=r-V;sf[r]=0;for(let i=1;i<=q;i++){let a=sf[r+i-1]*w0[i-1],s=i-B;if(s>=0&&z1[i]===z1[s]){let z=pr(s,i);a+=j===1?sf[s]*z:s?sf[p0+s-1]*w0[s-1]*z:0;}sf[r+i]=a;}}
let Z=sf[kr+q];if(!(Z>0&&md))return Z;
sb[kr+q]=1;for(let i=q-1;i>=0;i--)sb[kr+i]=sb[kr+i+1]*w0[i];
for(let j=k-1;j>=0;j--){let B=c[j],r=j*V,nr=r+V;sb[r+q]=0;for(let i=q-1;i>=0;i--){let a=w0[i]*sb[r+i+1],e=i+B;if(e<=q&&z1[e]===z1[i]){let z=pr(i,e);a+=j===k-1?z*sb[kr+e]:e<q?z*w0[e]*sb[nr+e+1]:0;}sb[r+i]=a;}}
y0.fill(0,0,q);y1.fill(0,0,q);
for(let i=0;i<q;i++)if(w0[i]){let s=0;for(let j=0;j<=k;j++)s+=sf[j*V+i]*sb[j*V+i+1];y0[i]=w0[i]*s;}
for(let j=0;j<k;j++){let B=c[j],r=j*V,nr=r+V;for(let s=0;s+B<=q;s++){let e=s+B;if(z1[e]!==z1[s])continue;let L0=j?s?sf[r+s-1]*w0[s-1]:0:sf[s],R0=j<k-1?e<q?w0[e]*sb[nr+e+1]:0:sb[kr+e];if(L0&&R0){let z=L0*pr(s,e)*R0;if(z>0)for(let i=s;i<e;i++)y1[i]+=z;}}}
if(md===2)for(let i=0;i<q;i++){let f=y1[i]>0,e=y0[i]>0;if(!f&&!e)return 0;lo[i]=f&&e?0:f?1:2;}
return Z;},
vf=g=>{for(let l=0;l<t;l++)if(rd(g,l,1)||!dp(lb,l<h?w:h,C[l],0,0))return 0;return 1;},
wk=0,mx=n<=900?15e4:6e4+80*n,bd=0,bg=new U(n),bb=0,
ub=(g,b=0)=>{let d=n-uk(g);if(d>bd)bd=d,bg.set(g),b?(bb||(bb=gf()),bb.set(b)):bb=0;else if(d===bd&&b&&!bb)bb=gf(),bb.set(b);},
ls=(g,lm,id)=>{
iq.fill(0);let qc=0,pu=l=>{if(!iq[l])iq[l]=1,qk[l]=(rd(g,l,0)*65536+K[l])*65536+l,qc++;};
if(!id)for(let l=0;l<t;l++)pu(l);else for(let l of id)pu(l);
while(qc>0){
let bi=0,bk=1/0;for(let i=0;i<t;i++)if(iq[i]&&qk[i]<bk)bk=qk[i],bi=i;
iq[bi]=0;qc--;let r=bi<h,q=r?w:h,u=rd(g,bi,1);
if(!u){if(!dp(lb,q,C[bi],0,0))return 2;continue;}
if(wk>=lm)return 3;wk++;
if(!dp(lb,q,C[bi],0,2))return 2;
for(let i=0,p=r?bi*w:bi-h,s=r?1:w,o=r?h:0;i<q;i++,p+=s)if(lo[i]!==lb[i])g[p]=lo[i],pu(o+i);}
return uk(g)?1:vf(g)?0:2;},
mv=g=>{
let bl=-1,bt=1/0,bu=1/0,fc=0;
for(let l=0;l<t;l++){let u=rd(g,l,1);if(!u)continue;fc++;let z=dp(lb,l<h?w:h,C[l],0,0);if(!(z>0))return wk+=(fc+3)>>2,0;if(z<bt||(z===bt&&(u<bu||(u===bu&&l<bl))))bt=z,bu=u,bl=l;}
wk+=(fc+3)>>2;if(bl<0)return 0;
let r=bl<h,q=r?w:h;rd(g,bl,1);wk++;let zl=dp(lb,q,C[bl],0,1);if(!(zl>0))return 0;
for(let i=0;i<q;i++)lp[i]=y1[i]/zl;
let bc=-1,bs=-1,bv=1;
for(let i=0;i<q;i++){let c=r?bl*w+i:i*w+bl-h;if(g[c])continue;
let ol=r?h+i:i,op=r?bl:bl-h;rd(g,ol,1);wk++;
let zo=dp(lb,r?h:w,C[ol],0,1);if(!(zo>0))return 0;
let pl=lp[i],po=y1[op]/zo;pl=pl<1e-9?1e-9:pl>1-1e-9?1-1e-9:pl;po=po<1e-9?1e-9:po>1-1e-9?1-1e-9:po;
let od=pl*po/((1-pl)*(1-po)),sc=od>=1?od:1/od;
if(sc>bs||(sc===bs&&c<bc))bs=sc,bc=c,bv=od>=1?1:2;}
return[bc,bv];},
pb=(g,lm,M)=>{
if(!M){let r0=ls(g,lm,0);if(!r0||r0===3)return ub(g),r0;if(r0!==1)return r0;ub(g);}
for(let go=1;go;){
go=0;lu.fill(0);let cs=[];
for(let i=0;i<n;i++)if(!g[i])lu[i/w|0]++,lu[h+i%w]++,cs.push(i);
if(!cs.length)break;
cs.sort((a,b)=>{let ya=a/w|0,xa=a%w,yb=b/w|0,xb=b%w;return lu[ya]+lu[h+xa]-lu[yb]-lu[h+xb]||(M?0:mn(lu[ya],lu[h+xa])-mn(lu[yb],lu[h+xb]))||a-b;});
let ch=0,f=0,H=M?mn(cs.length,25):cs.length;
for(let j=0;j<H&&(!M||wk<lm);j++){
let c=cs[j];if(g[c])continue;
if(!M&&wk>=lm)return 3;
let dt=dy(c),g1=g.slice();g1[c]=1;let r1=ls(g1,lm,dt);
if(!r1)return g.set(g1),ub(g),0;
if(r1===3)return 3;
if(M&&r1===2){g[c]=2;let r2=ls(g,lm,dt);if(!r2)return ub(g),0;if(r2>=2)return r2;f=1;continue;}
let g2=g.slice();g2[c]=2;let r2=ls(g2,lm,dt);
if(r2===3)return 3;
if(!r2)return g.set(g2),ub(g),0;
if(r1===2&&r2===2)return 2;
if(r1===2){g.set(g2);if(M){f=1;continue;}ub(g);ch=1;}
else if(r2===2){g.set(g1);if(M){f=1;continue;}ub(g);ch=1;}
else{
let di=[];for(let i=0;i<n;i++)if(!g[i]&&g1[i]&&g1[i]===g2[i])g[i]=g1[i],di.push(i/w|0,h+i%w);
if(di.length){let r=ls(g,lm,di);if(!r)return ub(g),0;if(r>=2)return!M&&r===3&&ub(g),r;if(M)f=1;else ub(g),ch=1;}}}
if(M)return f?4:1;
if(ch)go=1;}
return 1;},
s2=(g,lm,pc)=>{
let r0=pb(g,mn(lm,wk+pc),0);if(!r0||r0===2)return r0;if(wk>=lm)return 3;
let df=(u0,lc)=>{
if(wk>=lm)return 3;
if(lc>=0){let s=ls(u0,lm,dy(lc));if(!s)return g.set(u0),ub(g),0;if(s>=2)return s;ub(u0);}
let b=mv(u0);if(!b)return 2;
let[c,fv]=b;for(let v of[fv,3-fv]){if(wk>=lm)return 3;let nx=u0.slice();nx[c]=v;let e=df(nx,c);if(!e||e===3)return e;}
return 2;};
return df(g,-1);},
bp=ig=>{
let rb=(cp,fi)=>{for(let ci=fi;ci>=0&&wk<mx;ci--){let cg=cp[ci].slice(),r=s2(cg,mn(mx,wk+5e4),4e4);if(!r)return cg;if(r===3)break;}return 0;};
for(let[d,fr,C0,ho,ii,ri,cl,gm,cf,rv,ms,ns,sd,mp,tp,B0]of SC){
if(wk>=mx)break;
let sl=mn(mx,wk+B0),g=ig.slice(),M=[gf(),gf()],RW=[gf(),gf()],bf=gf(),rf=gf(),cp=[];
if(ns>0)for(let i=0;i<n;i++)if(!g[i])M[0][i]=ns*dn(sd,i),M[1][i]=ns*dn(sd+997,i);
for(let rn=0;wk<sl;rn++){
let u=uk(g);if(!u){if(vf(g))return ub(g),g;let r=rb(cp,cp.length-1);if(r)return r;break;}
if(u>ho&&u<=360&&cp.length<6)cp.push(g.slice());
if(u<=ho){let r=s2(g,mn(mx,wk+65e3),5e4);if(!r)return g;let rq=rb(cp,cp.length-1);if(rq)return rq;break;}
let mi=rn?ri:ii,cd=0;
for(let it=0;it<mi&&wk<sl;it++){
let md=0,gs=gm*(it/Y(1,mi-1)),
px=ax=>{
let Q=ax?w:h,q=ax?h:w,st=ax?w:1,os=ax?h:0,a0=rv?Q-1:0,a1=rv?-1:Q,da=rv?-1:1;
for(let j=a0;j!==a1;j+=da){
let b=ax?j:j*w,u1=0;
for(let i=0,p=b;i<q;i++,p+=st){let v=g[p];lb[i]=v;eb[i]=M[1-ax][p]+gs*rf[p];if(!v)u1++;}
if(!u1)continue;if(wk>=sl)break;wk++;
if(!(dp(lb,q,C[os+j],eb,1)>0))return 0;
for(let i=0,p=b;i<q;i++,p+=st){if(lb[i])continue;let a=y1[i],z=y0[i];if(a<=0&&z<=0)return 0;
let uc=a<=0?-50:z<=0?50:lg(a)-lg(z)-eb[i],rw=uc>cl?cl:uc<-cl?-cl:uc,om=M[ax][p],nm=d*rw+(1-d)*om,df=ab(nm-om);
RW[ax][p]=uc;if(df>md)md=df;M[ax][p]=nm;if(ax&&gm>0)rf[p]=M[0][p]+nm;}}
return 1;};
if(cf?!px(1)||wk>=sl||!px(0):!px(0)||wk>=sl||!px(1)){if(wk<sl)cd=1;break;}
if(md<1e-4)break;}
let uc=[];for(let i=0;i<n;i++)if(!g[i])bf[i]=(ms||cl>8)?RW[0][i]+RW[1][i]:M[0][i]+M[1][i],uc.push(i);else bf[i]=g[i]===1?8:-8;
ub(g,bf);
if(cd){let r=rb(cp,cp.length-1);if(r)return r;break;}
if(wk>=sl)break;
if(mp&&u<=mp&&!(rn%3)){let p=pb(g,sl,1);if(!p)return g;if(p===2){let rq=rb(cp,cp.length-1);if(rq)return rq;break;}if(p===3||wk>=sl){ub(g,bf);break;}if(p===4){ub(g,bf);continue;}}
uc.sort((a,b)=>{if(ms){let x=mn(ab(RW[0][a]),ab(RW[1][a])),y=mn(ab(RW[0][b]),ab(RW[1][b]));if(y!==x)return y-x;}return ab(bf[b])-ab(bf[a])||a-b;});
let pg=g.slice(),C1=tp?u>2400?C0:u>1e3?mn(C0,20):mn(C0,12):C0,f1=tp&&u<=2400?.014:fr,ba=Y(1,mn(C1,ce(uc.length*f1))),dc=k=>{let dt=[];for(let j=0;j<k;j++){let c=uc[j];g[c]=bf[c]>=0?1:2;dt.push(c/w|0,h+c%w);}return ls(g,sl,dt);},r=dc(ba);
if(!r)return ub(g),g;
if(r===2){g.set(pg);let hf=ba>>1;r=hf>=1?dc(hf):2;if(!r)return ub(g),g;if(r===2){let rq=rb(cp,cp.length-1);if(rq)return rq;break;}}
if(r===3){ub(g,bf);break;}
ub(g,bf);}}
return 0;},
fb=()=>{
let o=bg.slice();if(!uk(o))return o;
if(bb){for(let i=0;i<n;i++)if(!o[i])o[i]=bb[i]>=0?1:2;return o;}
let sc=gf();
for(let l=0;l<t;l++){if(!rd(o,l,1))continue;let r=l<h,q=r?w:h,Z=dp(lb,q,C[l],0,1);if(!(Z>0))continue;for(let i=0;i<q;i++)if(!lb[i])sc[r?l*w+i:i*w+l-h]+=y1[i]/Z-.5;}
for(let i=0;i<n;i++)if(!o[i])o[i]=sc[i]>0?1:2;
return o;},
g=new U(n),r1=ls(g,mx,0);
if(!r1)return g;
if(r1>=2)return ub(g),fb();
ub(g);
if(uk(g)<=350)return!s2(g,mx,6e4)?g:fb();
if(n<=900){let g2=g.slice(),r2=s2(g2,mn(mx,wk+15e4),5e4);if(!r2)return g2;if(r2===2||uk(g2)<=350)return fb();mx=Y(mx,wk+12e4);return bp(g2)||fb();}
return bp(g)||fb();},
e0=process.env,A0=e0.MAKEFUN_INPUT_DIR??'/input',A1=e0.MAKEFUN_OUTPUT_DIR??'/output';
for(let id of R(A0,{withFileTypes:!0}).filter(d=>d.isDirectory()).map(d=>d.name).sort((a,b)=>a<b?-1:a>b?1:0)){
let pp=J(A0,id,'puzzle.txt');if(!E(pp))continue;
let X=F(pp,'utf8'),[W0]=X.trim().split(/\r?\n/)[0].split(/\s+/).map(Number),g=sv(X),s='';
for(let i=0;i<g.length;i++)s+=(g[i]===1?'#':'.')+((i+1)%W0?'':'\n');
D(J(A1,id),{recursive:!0});W(J(A1,id,'solution.txt'),s,'utf8');}
