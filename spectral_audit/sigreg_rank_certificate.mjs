// BigInt certificate for fixed M=10,000, N=128, exact expected Haar-projected SIGReg.
// No training, optimizer, symbolic package, or floating-point comparisons.
// Run: node sigreg_rank_certificate.mjs
const Q=(n,d=1n)=>[BigInt(n),BigInt(d)];
const add=(a,b)=>[a[0]*b[1]+a[1]*b[0],a[1]*b[1]];
const sub=(a,b)=>[a[0]*b[1]-a[1]*b[0],a[1]*b[1]];
const mul=(a,b)=>[a[0]*b[0],a[1]*b[1]];
const div=(a,b)=>[a[0]*b[1],a[1]*b[0]];
const lt=(a,b)=>a[0]*b[1]<b[0]*a[1];
const pow=(a,k)=>[a[0]**BigInt(k),a[1]**BigInt(k)];
const floor=(n,d)=>n/d;        // All calls use n>=0 and d>0.
const ceil=(n,d)=>(n+d-1n)/d;
const assert=(p,s)=>{if(!p)throw Error(s);};
const scale=10n**15n, powScale=10n**190n, intScale=10n**23n;
const dnum=(x,b=16,up=false)=>{const k=10n**BigInt(b),v=(up?ceil:floor)(x[0]*k,x[1]), s=v.toString().padStart(b+1,"0");return s.slice(0,-b)+"."+s.slice(-b);};
const interval=(lo,hi)=>({lo:dnum(lo),hi:dnum(hi,16,true)});
function analyticExp(x,n){
  let u=Q(1),s=u;
  for(let i=1;i<=n;i++){u=div(mul(u,x),Q(i));s=add(s,u);}
  const g=div(x,Q(n+2));assert(lt(g,Q(1)),"exp remainder ratio");
  return [s,add(s,div(div(mul(x,u),Q(n+1)),sub(Q(1),g)))];
}
function gaussianBoxes(variance){
  const ret=[];
  for(let j=0;j<=8;j++){
    const e=analyticExp(mul(Q(25*j*j,128),variance),38);
    ret.push([floor(e[1][1]*scale,e[1][0]),ceil(e[0][1]*scale,e[0][0])]);
  }
  return ret;
}
const p=gaussianBoxes(Q(1));
const hier=j=>((j===0||j===8)?Q(5,8):Q(5,4));
const t=j=>Q(5*j,8);
const N=128,M=10000,alpha=Q(199,200),lambda=Q(1,20),c=Q(19,40);
const rankMultiplier=mul(lambda,Q(N*N,N-1));
function comparator(variance,up,antithetic=false){
  const cloud=gaussianBoxes(variance);let balance=Q(0);
  // The t=0 score is exactly zero; exclude it before completing the square.
  for(let j=1;j<=8;j++){
    const lo=Q(p[j][0],scale),hi=Q(p[j][1],scale),glo=Q(cloud[j][0],scale),ghi=Q(cloud[j][1],scale);
    const dlo=sub(glo,mul(Q(N,N-1),hi)),dhi=sub(ghi,mul(Q(N,N-1),lo));
    const l2=pow(dlo,2),u2=pow(dhi,2);
    let sq=up?(lt(l2,u2)?u2:l2):(lt(l2,u2)?l2:u2);
    if(!up && !lt(Q(0),dlo) && !lt(dhi,Q(0)))sq=Q(0);
    const varianceFactor=sub(Q(1),pow(up?glo:ghi,2));
    const term=add(sq,mul(Q(1,M),antithetic?pow(varianceFactor,2):varianceFactor));
    balance=add(balance,mul(mul(hier(j),up?hi:lo),term));
  }
  return add(mul(mul(mul(c,sub(Q(1),alpha)),antithetic?Q(1):Q(M-1,M)),variance),mul(mul(lambda,Q(N-1)),balance));
}
const chosenVariance=Q(983,1000);
const wLo=comparator(chosenVariance,false,true),wHi=comparator(chosenVariance,true,true);
function powerScaled(n,d,k,up){
  const rd=up?ceil:floor;
  let cur=rd(n*powScale,d),out=powScale;
  for(let a=k;a>0;a>>=1){
    if(a&1)out=rd(out*cur,powScale);
    if(a>1)cur=rd(cur*cur,powScale);
  }
  return out;
}
function prefactor(d,r){
  let v=Q(r);
  for(let i=1;i<=r/2;i++) v=mul(v,Q(d/2-i,d*i));
  return v;
}
function bridge(d,r,mesh,sTop,up){
  assert(d%2===0&&r%2===0&&2<=r&&r<=d-4,"even d/r and continuous density-at-edge");
  const C=prefactor(d,r),h=(d-r)/2-1,D=BigInt(d),J=BigInt(mesh);
  const rd=up?ceil:floor;
  const W=Array.from({length:9},(_,j)=>mul(hier(j),Q(p[j][up?1:0],scale)));
  function densityX(xNum,xDen,yNum=xNum,yDen=xDen){
    const ytop=D*yDen*yDen-yNum*yNum;
    if(ytop<=0n||xNum<=0n) return 0n;
    const ep=powerScaled(ytop,D*yDen*yDen,h,up),rExp=BigInt(r-1);
    return rd(scale*C[0]*xNum**rExp*ep,C[1]*xDen**rExp*powScale);
  }
  function weightDen(j,x){
    return rd(x*W[j][0]*8n,W[j][1]*BigInt(5*j));
  }
  const ns=mesh*sTop;
  let rolling=Array(9).fill(0n), total=0n;
  const dif=Array.from({length:9},()=>Array(9).fill(0n));
  for(let j=1;j<=8;j++)for(let k=j+1;k<=8;k++){
    const z=up?p[j][1]-p[k][0]:p[j][0]-p[k][1];
    dif[j][k]=z<=0n?0n:z*z;
  }
  for(let i=0;i<ns;i++){
    const l=8n*BigInt(i),z=l+8n, aa=Array(9).fill(0n);
    for(let j=1;j<=8;j++){
      const de=BigInt(5*j)*J, next=densityX(z,de), old=rolling[j];
      rolling[j]=next;
      let m=up?(old>next?old:next):(old<next?old:next);
      if(up&&l*l*BigInt(d-3)<de*de*BigInt(d*(r-1))&&de*de*BigInt(d*(r-1))<z*z*BigInt(d-3)){
        const stricter=densityX(z,de,l,de);
        if(stricter>m)m=stricter;
      }
      aa[j]=weightDen(j,m);
    }
    let num=0n,den=0n;
    for(let j=1;j<=8;j++){
      den+=aa[j];
      for(let k=j+1;k<=8;k++) num+=aa[j]*aa[k]*dif[j][k];
    }
    if(den>0n) total+=rd(num*intScale,den*scale**3n*J);
  }
  let output=Q(total,intScale);
  if(up){
    // For s>sTop, choose common approximation 0: Y <= sum a_j*p_j^2.
    // The radial beta tail is a finite binomial sum for these even dimensions.
    const n=d/2-1,a=r/2;
    for(let j=1;j<=8;j++){
      const tj=t(j),z=div(pow(Q(sTop),2),mul(Q(d),pow(tj,2)));
      if(!lt(z,Q(1)))continue;
      let bin=1n,tailNum=0n;
      for(let k=0;k<a;k++){
        tailNum += bin * z[0]**BigInt(k) * (z[1]-z[0])**BigInt(n-k);
        bin=bin*BigInt(n-k)/BigInt(k+1);
      }
      const tail=Q(ceil(tailNum*intScale,z[1]**BigInt(n)),intScale);
      const top=Q(p[j][1],scale);
      output=add(output,mul(mul(hier(j),pow(top,3)),tail));
    }
  }
  return mul(output,rankMultiplier);
}
function residualVariance(lower,rw,d){
  // (sqrt(lower)-sqrt(rw))^2 >= (lower-rw)^2/(4*lower).
  // W=sum_j w_j*t_j^2 < 171/50 (Chen v1, Appendix A).
  const average=div(pow(sub(lower,rw),2),mul(mul(mul(Q(4),lower),mul(lambda,Q(N-1))),Q(171,50)));
  return {variancePerCoordinateLower:dnum(average,20),
    covarianceTailTraceLower:dnum(mul(Q(d),average),20)};
}
function rank40TwoNodeAudit(){
  const d=1000,r=40,C=prefactor(d,r),h=(d-r)/2-1;
  const psLo=[Q(45,100),Q(17,100)], nodes=[Q(5,4),Q(15,8)];
  const phi=(x)=>mul(C,mul(pow(x,r-1),pow(sub(Q(1),div(pow(x,2),Q(d))),h)));
  const g=(s,j)=>div(mul(mul(Q(5,4),psLo[j]),phi(div(s,nodes[j]))),nodes[j]);
  const minis=[];
  for(let u=34;u<43;u++){
    const l=Q(u,4),v=Q(u+1,4);
    const a=lt(g(l,0),g(v,0))?g(l,0):g(v,0),b=lt(g(l,1),g(v,1))?g(l,1):g(v,1);
    const low=div(mul(a,b),mul(Q(4),add(a,b)));
    minis.push(floor(low[0]*1000000n,low[1]));
  }
  assert(lt(Q(457,1000),Q(p[2][0],scale))&&lt(Q(17,100),Q(p[3][0],scale))&&lt(Q(p[3][1],scale),Q(173,1000)),"bounds on Gaussian targets");
  let wt=Q(0);
  for(let j=0;j<=8;j++){const x=Q(25*j*j,128),u=add(add(Q(1),x),add(div(pow(x,2),Q(2)),div(pow(x,3),Q(6))));wt=add(wt,div(hier(j),u));}
  assert(lt(wt,Q(131,50)),"coarse weight cap");
  const lo=mul(mul(rankMultiplier,pow(Q(7,25),2)),Q(minis.reduce((a,b)=>a+b,0n),1000000n)),
    hi=add(mul(c,sub(Q(1),alpha)),mul(mul(lambda,Q(131,50)),add(Q(1,127),Q(127,10000))));
  assert(lt(hi,lo),"strict separation");
  return {ambient:d,rankAtMostExcluded:r,cellsInMillionths:minis.map(String),penaltyGapLower:dnum(lo),comparatorGapUpper:dnum(hi,16,true),...residualVariance(lo,wHi,d),status:"PASS"};
}
const audits=[{d:100,excluded:40,ceilingTest:42,mesh:128},
  {d:512,excluded:60,ceilingTest:62,mesh:256},
  {d:1000,excluded:64,ceilingTest:66,mesh:256},
  {d:4096,excluded:68,ceilingTest:70,mesh:256}];
const rows=[];
for(const {d,excluded,ceilingTest,mesh} of audits){
  const lower=bridge(d,excluded,mesh,50,false),upper=bridge(d,ceilingTest,mesh,50,true);
  const strict=lt(wHi,lower),methodCeiling=lt(upper,wLo);
  assert(strict,"rank lower bound at d="+d);
  assert(methodCeiling,"relaxation ceiling with this comparator at d="+d+" upper="+dnum(upper)+" witness="+dnum(wLo));
  rows.push({d,excluded,minimumCovarianceRank:excluded+1,ceilingTest,mesh,
    excludedRankPenaltyGapLower:dnum(lower),
    higherRankRelaxationGapUpper:dnum(upper,16,true),
    ...residualVariance(lower,wHi,d),strictCertificate:strict,
    comparatorCannotSeparateAtCeilingTestUsingThisRelaxation:methodCeiling});
}
console.log(JSON.stringify({status:"PASS",fixedParameters:{M,N,alpha:"199/200",beta:"98/99",lambda:"1/20"},
  witnessVariance:"983/1000",witnessSampling:"M/2 independent N(0,vI) draws with their antipodes",witnessGap:interval(wLo,wHi),
  unpairedSameVarianceControl:interval(comparator(chosenVariance,false),comparator(chosenVariance,true)),
  unpairedUnitVarianceControl:interval(comparator(Q(1),false),comparator(Q(1),true)),twoNodeCrossCheck:rank40TwoNodeAudit(),allPositiveNodes:rows,
  interpretation:"Upper bounds on the scalar-function relaxation do not bound actual optimal covariance rank."},null,2));
