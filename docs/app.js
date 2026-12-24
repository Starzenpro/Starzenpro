const servers={"cargo":"https://starzenpro-cargosense.streamlit.app/","payops":"https://starzenpro-payops.streamlit.app/","models":"https://starzenpro-ml-platform.streamlit.app/","telecom":"https://starzenpro-telecom.streamlit.app/","fraud":"https://starzenpro-fraud.streamlit.app/","banking":"https://starzenpro-spark.streamlit.app/"};
const summaries={"cargo":"Extract shipment details from a bill of lading and estimate delay risk with XGBoost.","payops":"Match payments to a ledger, review an exception and inspect the audit trail.","models":"Serve an Iris prediction, then check for drift against 150 reference samples.","telecom":"Reload three PostgreSQL feeds and check that repeat imports never double-count revenue.","fraud":"Change the distance and amount of a simulated purchase to see how a random forest scores it.","banking":"Trace duplicate transactions, repair two data errors and rerun the Spark checks."};
const projects={
 cargo:['CargoSense AI','Logistics','Extract shipping details, search a customs guide and check an invoice against its route average.','cargosense-ai'],
 models:['ML Model Deployment','MLOps','Classify an Iris sample and watch what happens when the input distribution shifts.','ml-model-deployment'],
 telecom:['Telecom Data Pipeline','Data engineering','Change a subscription, replay a load and inspect recurring revenue and quarantined records.','data-engineering-pipeline'],
 payops:['PayOps Agent Mesh','Operations','Match a bank statement with a ledger and resolve an exception in the sample batch.','-PayOps-Agent-Mesh'],
 fraud:['AI Fraud Detector','Machine learning','Explore how a trained random forest scores a simulated card purchase.','ai-fraud-detector'],
 banking:['Banking Data Pipeline','PySpark','Deduplicate transactions, join account records and repair two quality issues.','nedbank-de-challenge']
};
const $=id=>document.getElementById(id);
function display(tag,value,detail,rows,heading='Breakdown'){
 const box=$('results');box.replaceChildren();
 for(const [type,text] of [['small',tag],['strong',value],['p',detail],['h2',heading]]){
  const el=document.createElement(type);el.textContent=text;box.append(el)
 }
 for(const [k,v] of rows){
  const r=document.createElement('div'),b=document.createElement('b');r.className='row';
  b.textContent=v;r.append(String(k),b);box.append(r)
 }
}
function number(label,id,value,min=0,max=1e6,step='any'){
 return '<label>'+label+'<input required type="number" id="'+id+'" value="'+value+'" min="'+min+'" max="'+max+'" step="'+step+'"></label>'
}
const num=k=>Number($(k).value);
function form(fields,action,run,extra=''){
 $('control').innerHTML='<form>'+fields+'<button>'+action+'</button></form>'+extra+'<button class="alt" id="reset">Reset example</button>';
 $('control').querySelector('form').onsubmit=e=>{e.preventDefault();run()};
 $('reset').onclick=render;run()
}
function forest(trees,x){
 let sum;
 for(let t of trees){
  while(t.length===4)t=Math.fround(x[t[0]])<=t[1]?t[2]:t[3];
  if(!sum)sum=t.map(()=>0);
  t.forEach((v,i)=>sum[i]+=v/trees.length)
 }
 return sum
}
const pct=x=>(100*x).toFixed(1)+'%';
const iris=x=>forest(data.iris,x);
const cls=a=>a.indexOf(Math.max(...a));
const counts=rows=>rows.reduce((a,r)=>{a[cls(iris(r))]++;return a},[0,0,0]);
const ref=counts(data.rows);
const demos={
 fraud(){
  form(number('Purchase amount (USD)','amount',1250)+number('Distance from home (km)','distance',650)+number('Purchase / median ratio','ratio',5)+'<p class="tip">Try setting all three values to 1. The online purchase uses a new retailer, no chip or PIN and a fixed 20 km since the last transaction.</p>','Score transaction',()=>{
   let score=forest(data.fraud,[num('amount'),num('distance'),20,num('ratio'),0,0,0,1])[1];
   display('Model score',pct(score),'Illustrative score from the exported model. Unsuitable for real payment decisions.',[['Risk band',score>=.8?'High':score>=.5?'Medium':'Low'],['Decision trees',data.fraud.length],['Synthetic training rows','6,000'],['High risk threshold','80%']],'Random forest')
  })
 },
 models(){
  form(['Sepal length','Sepal width','Petal length','Petal width'].map((l,i)=>number(l+' (cm)','f'+i,[5.1,3.5,1.4,.2][i],0,20)).join('')+'<label>Monitoring shift (cm)<output id="shiftVal">0</output><input id="shift" type="range" min="0" max="10" step=".1" value="0"></label><p class="tip">Move the slider to shift all 150 reference rows. The single prediction uses only the four measurements above.</p>','Predict and monitor',()=>{
   const names=['Setosa','Versicolor','Virginica'],probs=iris([0,1,2,3].map(i=>num('f'+i))),shift=num('shift'),sample=data.rows.map(r=>r.map(v=>v+shift)),seen=counts(sample);
   let dist=ref.reduce((s,v,i)=>s+Math.abs(v-seen[i]),0)/300;
   let ks=Math.max(...[0,1,2,3].map(i=>Math.max(...data.rows.map(r=>data.rows.filter(x=>x[i]<=r[i]&&x[i]+shift>r[i]).length/150))));
   display('Predicted species',names[cls(probs)],'Model v1 · '+data.iris.length+' decision trees. Compare baseline and shifted class counts below.',[...names.map((n,i)=>[n,ref[i]+' → '+seen[i]]),['Max feature KS distance',ks.toFixed(3)],['Feature drift ≥ 0.25',ks>=.25?'Detected':'Within range'],['Prediction shift (TV)',dist.toFixed(3)],['Prediction drift ≥ 0.20',dist>=.20?'Detected':'Within range']],'Monitoring window')
  });$('shift').oninput=()=>{$('shiftVal').textContent=$('shift').value}
 },
 cargo(){
  form('<label>Sample bill of lading<textarea id="doc" maxlength="1500">B/L Number: SYN-49281\nVessel: Pacific Cedar\nPort of Loading: Durban\nPort of Discharge: Rotterdam</textarea></label>'+number('Invoice amount','fee',1720)+number('Route average','avg',1000)+number('Standard deviation','sd',150,.01)+'<label>Search the customs playbook<input type="search" id="q" value="required documents" maxlength="80"></label>','Review shipment',()=>{
   let z=(num('fee')-num('avg'))/num('sd'),keys=$('q').value.toLowerCase().match(/[a-z0-9]+/g)||[];
   let docs=data.guide.split('\n\n').slice(1).map(t=>[t,keys.filter(k=>t.toLowerCase().includes(k)).length]).sort((a,b)=>b[1]-a[1]);
   display('Invoice deviation',z.toFixed(2)+' σ',Math.abs(z)>2.5?'Review this invoice against the route baseline.':'Within the route threshold.', ['B/L Number','Vessel','Port of Loading','Port of Discharge'].map(k=>[k,$('doc').value.split('\n').find(l=>l.toLowerCase().startsWith(k.toLowerCase()+':'))?.slice(k.length+1).trim()||'Missing']),'Extracted fields');
   const h=document.createElement('h2'),p=document.createElement('p');h.textContent='Customs playbook';p.textContent=docs[0][1]?docs[0][0]:'No matching passage. Try demurrage or inspection.';$('results').append(h,p)
  })
 },
 payops(){
  let reviewed=false;
  function run(){
   const l=new Map(data.ledger.map(x=>[x.reference,Number(x.amount)]));l.set('BATCH-4471',num('ledger'));
   const issues=[];let count=0;
   for(const r of data.bank){
    const key=r.reference,v=l.get(key),gap=Math.round(r.amount*100)-Math.round(v*100);
    if(v===undefined)issues.push([key,'Bank only']);else if(Math.abs(gap)>1)issues.push([key,'Δ $'+(gap/100).toFixed(2)]);else count++;
    l.delete(key)
   }
   for(const key of l.keys())issues.push([key,'Ledger only']);
   display('Matched references',count+' of '+(count+issues.length),issues.length+' exceptions · '+(reviewed?'Review recorded in this tab':'Awaiting sample review'),issues,'Exception queue');
  }
  form('<p>Compare eight bank entries with seven ledger entries by reference. The statement shows $2,310.55 for BATCH-4471.</p>'+number('Ledger amount for BATCH-4471 (USD)','ledger',2296.10,0,1e6,.01)+'<p class="tip">Correct the ledger amount and reconcile again. A difference of up to one cent is accepted.</p>','Reconcile batch',()=>{reviewed=false;run()},'<button id="review" class="alt">Mark exceptions reviewed</button>');
  $('review').onclick=()=>{if($('ledger').reportValidity()){reviewed=true;run()}};$('ledger').oninput=()=>{$('review').disabled=true};$('control').querySelector('form').addEventListener('submit',()=>{$('review').disabled=false})
 },
 telecom(){
  let runs=0;const table=new Map();
  form(number('S001 monthly fee','fee',80.5,0,1e5,.01)+'<label>Service S004<select id="active"><option value="">Inactive</option><option value="1">Active</option></select></label><p>Replay the same seven records twice. Each service ID is updated in place. Activate S004 to add a customer.</p>','Run load',()=>{
   runs++;const rows=data.subs.map(x=>({...x}));rows[0].monthly_fee=num('fee');rows[3].active=!!$('active').value;
   const bad=[];for(const r of rows){
    if(rows.filter(v=>v.service_id===r.service_id).length>1)bad.push([r.service_id+' · '+r.customer_id,'Duplicate ID']);
    else if(r.monthly_fee<0)bad.push([r.service_id,'Negative fee']);else table.set(r.service_id,r)
   }
   const active=[...table.values()].filter(r=>r.active);
   display('Monthly recurring revenue',active.reduce((s,r)=>s+r.monthly_fee,0).toFixed(2),'Synthetic units · '+runs+' load(s) this session',[['Stored subscriptions',table.size],['Active customers',new Set(active.map(r=>r.customer_id)).size],['Rejected rows',bad.length],...bad],'Load quality')
  })
 },
 banking(){
  form('<p>Five source rows include one duplicate, one missing account and one malformed date. Repair the records and rerun the stages.</p><label>Account for t2<select id="acct"><option>unknown</option><option>acc_001</option><option>acc_002</option></select></label><label>Date for t3<select id="date"><option>invalid</option><option>2025-01-04</option></select></label>','Run pipeline',()=>{
   let tx=[...new Map(data.tx.map(r=>[r.transaction_id,{...r}])).values()];
   tx[2].account_id=$('acct').value;tx[3].transaction_date=$('date').value;
   let rows=tx.map(r=>[r.transaction_id,!data.accounts.some(a=>a.account_id===r.account_id)?'Orphaned account':r.transaction_date==='invalid'?'Invalid date':'Valid']);
   display('Quality flags',rows.filter(r=>r[1]!=='Valid').length+' of '+rows.length,'Flagged rows remain available for review.',[['Bronze · source rows',data.tx.length],['Silver · unique IDs',tx.length],['Gold · transaction facts',rows.length],...rows],'Pipeline stages')
  })
 }
};
function gallery(){
 const icons={
  cargo:'M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
  models:'M2 12h5l3-9 4 18 3-9h5',
  telecom:'M4 20v-4m5 4v-8m6 8V8m5 12V4',
  payops:'M3 7h18l-4-4m4 4-4 4M21 17H3l4 4m-4-4 4-4',
  banking:'M3 7l9-5 9 5H3zM5 10v8m7-8v8m7-8v8M2 21h20',
  fraud:'M12 2L4 5v6q0 7 8 11 8-4 8-11V5zM8 12l3 3 5-6'
 };
 const cards=['cargo','models','telecom','payops','banking','fraud'].map(key=>{
  const [name,tag,,repo]=projects[key];
  return `<article class="card">
    <div class="meta"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[key]}"/></svg><small>${tag}</small></div>
    <h3>${name}</h3><p>${summaries[key]}</p>
    <div class="actions">
     <a class="live" aria-label="Open live app for ${name}" href="${servers[key]}">Live app ↗</a>
     <a aria-label="Browser demo for ${name}" href="#${key}">Browser demo</a>
     <a aria-label="Source code for ${name}" href="https://github.com/Starzenpro/${repo}">Code ↗</a>
    </div>
   </article>`
 }).join('');
 return `<header class="hero">
   <h1>Katleho King Tsilete<span>.</span></h1>
   <div class="fields"><span>AI Engineering</span> <i>•</i> <span>Platform Engineering</span> <i>•</i> <span>Data Engineering</span></div>
   <a href="https://www.linkedin.com/company/nayabo-solutions/">Founder &amp; Principal Consultant at Nayabo Solutions ↗</a>
  </header>
  <div class="wrap work">
   <h2>Selected projects</h2>
   <p>Try a live Python app or run the browser demo instantly. Use sample data only.</p>
   <div class="grid">${cards}</div>
  </div>`
}
function render(){
 let id=location.hash.slice(1),a=$('app');window.scrollTo(0,0);
 a.className=Object.hasOwn(projects,id)?'wrap demo':'';
 if(!a.className){
  document.title='Katleho King Tsilete · AI, Platform & Data Engineering';
  a.innerHTML=gallery();
  return
 }
 let [name,tag,desc,repo]=projects[id];document.title=name+' · Katleho King Tsilete';
 a.innerHTML='<div class="line"><a href="./">← All demos</a><a href="'+servers[id]+'">Open live Python app ↗</a><a href="https://github.com/Starzenpro/'+repo+'">Project on GitHub ↗</a></div><small>'+tag+' / Browser demo</small><h1>'+name+'</h1><p>'+desc+'</p><div class="split"><article id="control"></article><section aria-live="polite" id="results"></section></div><p class="tip">Inputs stay in this tab. Use sample data only. This browser edition runs locally in JavaScript. The linked repository contains the full application and setup instructions.</p>';
 demos[id]()
}
window.addEventListener('hashchange',render);render()
