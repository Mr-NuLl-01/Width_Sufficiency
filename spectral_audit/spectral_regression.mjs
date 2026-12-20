// Independent finite-table regression; no training and no source-paper proof code.
// Run: node spectral_regression.mjs
const alpha = 199/200, beta = 98/99;
function gs(prob, seed, d) {
  const basis = [], n = prob.length;
  const inner = (a,b) => a.reduce((s,x,i) => s+x*b[i]*prob[i],0);
  const unit = Array(n).fill(1);
  const src = [seed, ...Array.from({length:n},(_,j) => Array.from({length:n},(_,i) => +(i===j)))];
  for (const raw of src) {
    let a = raw.map(x => x-inner(raw,unit));
    for (const b of basis) {
      const c = inner(a,b);
      a = a.map((x,i) => x-c*b[i]);
    }
    const l = Math.sqrt(inner(a,a));
    if (l>1e-9) basis.push(a.map(x => x/l));
    if (basis.length===d) break;
  }
  return basis;
}
function evaluate(z,M,K,part=null) {
  const d=z[0].length,n=M*K;
  const ma=Array.from({length:M},()=>Array(d).fill(0)), mb=Array.from({length:K},()=>Array(d).fill(0));
  const mean=Array(d).fill(0), groups=new Map(), cov=Array.from({length:d},()=>Array(d).fill(0));
  let whitenError=0;
  for (let i=0;i<n;i++) {
    const a=Math.floor(i/K), b=i%K;
    for(let j=0;j<d;j++) {
      ma[a][j]+=z[i][j]/K; mb[b][j]+=z[i][j]/M; mean[j]+=z[i][j]/n;
      for(let k=0;k<d;k++) cov[j][k]+=z[i][j]*z[i][k]/n;
    }
  }
  for(let j=0;j<d;j++) {
    whitenError=Math.max(whitenError,Math.abs(mean[j]));
    for(let k=0;k<d;k++) whitenError=Math.max(whitenError,Math.abs(cov[j][k]-(j===k?1:0)));
  }
  for(let i=0;i<n;i++) {
    const a=Math.floor(i/K), b=i%K;
    // Test tables have separations far above the 1e-11 decimal grouping cutoff.
    const h=part?part[i]:z[i].map(x=>x.toFixed(11)).join(",");
    if(!groups.has(h)) groups.set(h,{cnt:Array(K).fill(0),summ:Array(d).fill(0),num:0});
    const g=groups.get(h); g.num++; g.cnt[b]++;
    for (let j=0;j<d;j++) {
      g.summ[j]+=alpha*beta*z[i][j]+alpha*(1-beta)*ma[a][j]+(1-alpha)*beta*mb[b][j]+(1-alpha)*(1-beta)*mean[j];
    }
  }
  let smean=0,num=0;
  for(const g of groups.values()) { smean+=g.summ.reduce((l,x)=>l+x*x,0)/g.num/n/d; num+=Math.max(...g.cnt); }
  return {S:cov.reduce((s0,v,i)=>s0+v[i],0)/d-smean,q:num-M,whitenError,distinct:groups.size};
}
const check=(x,k)=>{if(!x) throw Error(k);};
const M=6,K=4,n=M*K;
const A=Array.from({length:M},(_,i)=>i), B=Array.from({length:K},(_,i)=>i);
const AA=gs(A.map(()=>1/M),A,M-1), BB=gs(B.map(()=>1/K),B,K-1);
const I=AA.flatMap(u=>BB.map(v=>A.flatMap(a=>B.map(b=>u[a]*v[b]))));
const da=AA.map(u=>A.flatMap(a=>B.map(()=>u[a]))), db=BB.map(v=>A.flatMap(()=>B.map(b=>v[b])));
const basis=da.concat(db,I), ev=Array(M-1).fill(alpha).concat(Array(K-1).fill(beta),Array((M-1)*(K-1)).fill(alpha*beta));
let spectralMaxError=0,whitenMaxError=0, thresholds=[];
for(let d=1;d<n;d++) {
  const z=Array.from({length:n},(_,i)=>basis.slice(0,d).map(v=>v[i]));
  const out=evaluate(z,M,K), opt=1-ev.slice(0,d).reduce((s,c)=>s+c*c,0)/d;
  spectralMaxError=Math.max(spectralMaxError,Math.abs(opt-out.S)); whitenMaxError=Math.max(whitenMaxError,out.whitenError);
  check(out.q===(d<M?0:M*(K-1)),"threshold");
  if([M-1,M,M+K-2,n-1].includes(d)) thresholds.push({d,S:out.S,q:out.q});
}
const transitionGrid=[];
for (let r=1;r<=K-1;r++) {
  for(let m=r+1;m<=K;m++) {
    // Partition B into m nonempty groups, then include a contrast separating every group.
    const block=B.map(b=>Math.min(b,m-1)), pp=Array(m).fill(0);
    for(const b of block) pp[b]+=1/K;
    const Ub=gs(pp,Array.from({length:m},(_,i)=>i),r);
    const Z=A.flatMap(a=>B.map(b=>AA.map(u=>u[a]).concat(Ub.map(u=>u[block[b]]))));
    const out=evaluate(Z,M,K);
    const d=M-1+r, expected=1-((M-1)*alpha**2+r*beta**2)/d;
    check(out.q===M*(m-1)&&Math.abs(out.S-expected)<1e-12,"Bayes grid of exact minimizers");
    transitionGrid.push({d,currentClassGroups:m,nextClass:1/K+beta*out.q/(M*K),loss:out.S});
  }
}
let gridChecks=0,maxGapError=0,gridWhitenError=0;
for(let d=2;d<=M-2;d++) {
  const H=A.map(a=>Math.max(0,a-1)), hp=[2/M,...Array(M-2).fill(1/M)];
  const U=gs(hp,Array.from({length:M-1},(_,i)=>i),d), LL=[U[1],U[0],...U.slice(2)];
  const kappa=alpha**2*(1-beta**2), desired=.91*kappa/d;
  for(let q=0;q<=M*(K-1);q++) {
    const G=[], part=[];
    if(q<=1) {
      for(const a of A) for(const b of B) {
        const v=a<2?(a===0?1:-1)*(b<K/2?1:-1):0;
        G.push(v);
        part.push(a<2?("collapsed"+v+(q===1&&a===0&&b===0?"x":"")):("row"+a));
      }
    } else {
      let remaining=q-2;
      for(const a of A) for(const b of B) {
        const v=a<2?(a===0?1:-1)*(b===0?K-1:-1):0; G.push(v);
        let selective = a<2 && b===0;
        if(!selective && b!==1 && remaining>0) { remaining--; selective=true; }
        part.push("row"+a+"c"+(selective?b:1));
      }
      check(remaining===0,"allocated prescribed singleton count");
    }
    const cells=[...new Set(part)], raw=part.map((s,i)=>G[i]+1e-5*cells.indexOf(s));
    const means=Array(M-1).fill(0);
    for(let i=0;i<n;i++) {const h=H[Math.floor(i/K)];means[h]+=raw[i]/(n*hp[h]);}
    let v=raw.map((x,i)=>x-means[H[Math.floor(i/K)]]);
    const norm=Math.sqrt(v.reduce((s,x)=>s+x*x,0)/n);
    v=v.map(x=>x/norm);
    const c=evaluate(v.map(x=>[x]),M,K,part).S-(1-alpha**2);
    const t=Math.sqrt(d*desired/c); check(t<1&&t>0,"admissible mixing");
    const z=Array.from({length:n},(_,i)=>{
      const h=H[Math.floor(i/K)];
      return [Math.sqrt(1-t*t)*LL[0][h]+t*v[i],...LL.slice(1).map(u=>u[h])];
    });
    const out=evaluate(z,M,K);
    check(out.q===q&&out.distinct===M+q,"Bayes partition "+q+" "+out.q);
    maxGapError=Math.max(maxGapError,Math.abs(out.S-(1-alpha**2+desired)));
    gridWhitenError=Math.max(gridWhitenError,out.whitenError); gridChecks++;
  }
}
function perm(xs) {return xs.length?xs.flatMap((x,i)=>perm(xs.filter((_,j)=>i!==j)).map(s=>[x,...s])):[[]];}
const endpointM=4,endpointK=3,endpointD=endpointM-1, rank=Array.from({length:endpointM},(_,i)=>i);
const us=gs(rank.map(()=>1/endpointM),rank,endpointD), ps=perm(rank), p0=ps[0];
let minPositive=1,cases=0;
for(const p1 of ps) for(const p2 of ps) {
  const p=[p0,p1,p2], z=Array.from({length:endpointM*endpointK},(_,i)=>us.map(u=>u[p[i%endpointK][Math.floor(i/endpointK)]]));
  const ans=evaluate(z,endpointM,endpointK); check(ans.q===0,"chance");
  const e=ans.S-(1-alpha**2); if(e>1e-10) minPositive=Math.min(minPositive,e);
  cases++;
}
const chanceTheorem=(m,k)=>alpha**2/(m-1)*(1-(1-(1-beta)*4*(k-1)/(k*k))**2);
const endpoint={M:endpointM,K:endpointK,cases,minPositiveByExhaustiveEnumeration:minPositive,
  theoremPrediction:chanceTheorem(endpointM,endpointK),originalPrediction:chanceTheorem(10000,100)};
check(Math.abs(minPositive-endpoint.theoremPrediction)<1e-13,"chance minimum");
check(spectralMaxError<=1e-12&&whitenMaxError<=1e-12&&maxGapError<=1e-12&&gridWhitenError<=1e-12,"finite-sum regression tolerance");
console.log(JSON.stringify({status:"PASS",model:{M,K,alpha,beta},dValidated:n-1,spectralMaxError,whitenMaxError,
thresholds,transitionGrid,gridChecks,maxGapError,gridWhitenError,gridEpsilonTimesD:.91*alpha**2*(1-beta**2),endpoint},null,2));
