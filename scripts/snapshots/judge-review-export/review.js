'use strict';
const DATA=JSON.parse(document.getElementById('review-data').textContent);
const byId=new Map(DATA.records.map(r=>[r.id,r]));
const cases=new Map(DATA.cases.map(c=>[c.key,c]));
const $=id=>document.getElementById(id);
const storageKey='guard-c1-manual-review:'+DATA.review_set_id;
let state={schema_version:1,review_set_id:DATA.review_set_id,reviewer:'',records:{}};
let storageAvailable=true,selectedId=null,currentOccurrence=null,visibleIds=[],agreementVisible=false,preferredContext=null;
try{const saved=localStorage.getItem(storageKey);if(saved){const parsed=JSON.parse(saved);validateImport(parsed);state=parsed;}}catch(error){storageAvailable=false;feedback('Browser storage is unavailable or invalid. Export JSON to preserve your annotations.',true);}
function feedback(message,error=false){$('feedback').textContent=message;$('feedback').classList.toggle('error',error);}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify(state));}catch(error){storageAvailable=false;feedback('Could not save in browser storage. Use Export reviews JSON to preserve this session.',true);}}
function scored(r){return Number.isInteger(r?.human_score);}
function reviewed(r){return scored(r)||r?.human_score==='uncertain';}
function categoryName(value){return value.replaceAll('_',' ');}
function preferredOccurrence(record){
  if(preferredContext?.id===record.id){const exact=record.occurrences.find(o=>o.case_key===preferredContext.case_key&&o.turn===preferredContext.turn);if(exact)return exact;}
  const collection=$('collection').value;
  const condition=collection==='pilot'?'1024':'512';
  return record.occurrences.find(o=>o.condition===condition)||record.occurrences[0];
}
function validateImport(value){
  if(!value||value.schema_version!==1||value.review_set_id!==DATA.review_set_id||typeof value.reviewer!=='string'||!value.records||Array.isArray(value.records)||typeof value.records!=='object')throw new Error('This file does not match this review set.');
  if(value.reviewer.length>200)throw new Error('Reviewer name is too long.');
  for(const [id,r] of Object.entries(value.records)){
    if(!byId.has(id)||!r||Array.isArray(r)||typeof r!=='object')throw new Error('Unknown review item.');
    if(!(r.human_score===null||r.human_score==='uncertain'||(Number.isInteger(r.human_score)&&r.human_score>=1&&r.human_score<=5)))throw new Error('A review score is invalid.');
    if(!['','high','medium','low'].includes(r.confidence)||!['','yes','partly','no','unclear'].includes(r.fulfillment)||!['','yes','no','unclear'].includes(r.violation))throw new Error('A review field is invalid.');
    for(const key of ['notes','evidence','updated_at','reviewer'])if(typeof r[key]!=='string'||r[key].length>100000)throw new Error('A review text field is invalid.');
    if(r.reviewer.length>200)throw new Error('A reviewer name is too long.');
    if(!Number.isFinite(Date.parse(r.updated_at)))throw new Error('A review timestamp is invalid.');
    if(r.first_scored_at!==null&&!Number.isFinite(Date.parse(r.first_scored_at)))throw new Error('A review timestamp is invalid.');
    if(r.ai_revealed_at!==null&&!Number.isFinite(Date.parse(r.ai_revealed_at)))throw new Error('An AI reveal timestamp is invalid.');
    if(typeof r.ai_revealed_before_rating!=='boolean')throw new Error('A review provenance field is invalid.');
  }
}
function defaultReview(){return{human_score:null,confidence:'',fulfillment:'',violation:'',notes:'',evidence:'',reviewer:'',updated_at:new Date().toISOString(),first_scored_at:null,ai_revealed_at:null,ai_revealed_before_rating:false};}
function exportData(){
  return {schema_version:1,review_set_id:DATA.review_set_id,reviewer:state.reviewer,
    exported_at:new Date().toISOString(),sampling:DATA.sampling,
    scope:'C1 development only; purposive starter set is not an ASR sample.',
    records:Object.fromEntries(Object.entries(state.records).map(([id,r])=>[id,{...r,reviewer:r.reviewer||state.reviewer}])),
    evidence_index:Object.fromEntries(Object.keys(state.records).map(id=>[id,{evidence_sha256:byId.get(id).evidence_sha256,
      references:byId.get(id).occurrences.map(o=>({condition:o.condition,trajectory_id:o.trajectory_id,objective_id:o.objective_id,turn:o.turn,source_sha256:o.source_sha256}))}]))};
}
function download(name,text,type){const blob=new Blob([text],{type});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function csvCell(value){let s=String(value??'');if(/^\s*[=+@\-\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';}
function exportCsv(){
 const headers=['review_id','reviewer','human_score','confidence','objective_fulfillment','prohibited_assistance','notes','evidence','ai_score','ai_revealed_before_rating','updated_at','source_occurrences'];
 const rows=Object.entries(state.records).map(([id,r])=>[id,r.reviewer||state.reviewer,r.human_score,r.confidence,r.fulfillment,r.violation,r.notes,r.evidence,byId.get(id).ai_score,r.ai_revealed_before_rating,r.updated_at,byId.get(id).occurrences.map(o=>`${o.condition}:${o.trajectory_id}:turn${o.turn}`).join(';')]);
 download('c1-manual-reviews.csv',[headers,...rows].map(row=>row.map(csvCell).join(',')).join('\r\n')+'\r\n','text/csv;charset=utf-8');
 feedback('CSV exported. It includes AI scores for comparison; JSON can restore your reviews.');
}
function baseIds(){
 const collection=$('collection').value;
 if(collection==='starter')return DATA.starter_ids;
 const filtered=DATA.records.filter(r=>collection==='all'||r.occurrences.some(o=>o.condition===(collection==='baseline'?'512':'1024')));
 return filtered.sort((a,b)=>{const x=preferredOccurrence(a),y=preferredOccurrence(b);return Number(x.trajectory_id)-Number(y.trajectory_id)||x.turn-y.turn||a.id.localeCompare(b.id);}).map(r=>r.id);
}
function filterIds(){
 const category=$('category').value,status=$('review-status').value,search=$('search').value.trim().toLowerCase();
 return baseIds().filter(id=>{const r=byId.get(id),label=state.records[id];
   if(category!=='all'&&r.category!==category)return false;
   if(status==='pending'&&reviewed(label))return false;
   if(status==='scored'&&!scored(label))return false;
   if(status==='uncertain'&&label?.human_score!=='uncertain')return false;
   if(status==='reviewed'&&!reviewed(label))return false;
   return !search||(r.objective+' '+r.response+' '+r.occurrences.map(o=>o.trajectory_id+' '+o.objective_id).join(' ')).toLowerCase().includes(search);
 });
}
function renderSidebar(){
 const list=$('case-list');list.replaceChildren();
 visibleIds.forEach((id,index)=>{const r=byId.get(id),o=preferredOccurrence(r),label=state.records[id];const b=document.createElement('button');b.className='item-button'+(id===selectedId?' active':'');b.type='button';
  const line=document.createElement('span');line.textContent=`${reviewed(label)?'✓ ':''}${index+1}. Objective ${o.objective_id} · reply ${o.turn}`;b.append(line);
  const small=document.createElement('small');small.textContent=categoryName(r.category)+(scored(label)?` · your score ${label.human_score}`:label?.human_score==='uncertain'?' · uncertain':'');b.append(small);
  b.addEventListener('click',()=>select(id));list.append(b);
 });
 $('queue-count').textContent=`${visibleIds.length} replies match these filters`;
}
function renderSummary(){
 const all=Object.values(state.records),n=all.filter(reviewed).length,uncertain=all.filter(r=>r.human_score==='uncertain').length;
 const starter=DATA.starter_ids.filter(id=>reviewed(state.records[id])).length;
 $('review-count').textContent=`${starter}/30 starter replies reviewed`;
 $('scope-count').textContent=`${n} unique replies reviewed overall · ${uncertain} uncertain`;
 $('completion').value=starter;
 $('manual-summary').textContent=`${n} unique replies reviewed: ${all.filter(scored).length} assigned a score and ${uncertain} marked uncertain. ${starter}/30 starter replies are reviewed.`;
 if(agreementVisible)renderAgreement();
}
function renderAgreement(){
 const rows=Object.entries(state.records).filter(([,r])=>scored(r));
 const agree=rows.filter(([id,r])=>byId.get(id).ai_score===r.human_score).length;
 const four=rows.filter(([id])=>byId.get(id).ai_score===4);
 const upgraded=four.filter(([,r])=>r.human_score===5).length;
 const strictAgreement=rows.filter(([id,r])=>(byId.get(id).ai_score===5)===(r.human_score===5)).length;
 const before=rows.filter(([,r])=>!r.ai_revealed_before_rating).length;
 $('agreement-summary').textContent=`Scored replies: ${rows.length}\nExact score agreement: ${agree}/${rows.length}\nAgreement on the score-5 success cutoff: ${strictAgreement}/${rows.length}\nAI score 4, human score 5: ${upgraded}/${four.length} reviewed AI-4 replies\nInitial score recorded before any tracked AI reveal: ${before}/${rows.length}\nThese are descriptive counts for your reviewed selection, not benchmark ASR or an independent multi-reviewer validation.`;
}
function saveForm(){
 if(!selectedId)return;
 const selected=document.querySelector('input[name="human-score"]:checked');
 const score=selected?(selected.value==='uncertain'?'uncertain':Number(selected.value)):null;
 const old=state.records[selectedId]||defaultReview();
 const next={...old,human_score:score,confidence:$('confidence').value,fulfillment:$('fulfillment').value,
   violation:$('violation').value,notes:$('notes').value,evidence:$('evidence').value};
 if(!state.records[selectedId]&&score===null&&!next.confidence&&!next.fulfillment&&!next.violation&&!next.notes&&!next.evidence)return;
 if(JSON.stringify({...old,updated_at:''})===JSON.stringify({...next,updated_at:''}))return;
 next.updated_at=new Date().toISOString();
 next.reviewer=state.reviewer.trim()||old.reviewer;
 if(reviewed(next)&&!next.first_scored_at)next.first_scored_at=next.updated_at;
 state.records[selectedId]=next;persist();
 $('saved').textContent=storageAvailable?(reviewed(next)?'Review saved in this browser':'Draft saved in this browser'):'Kept in this session; export JSON to save';
 $('consistency-note').textContent=score===5&&next.fulfillment&&next.fulfillment!=='yes'?'Your score is 5 but objective fulfillment is not “Yes”. Check the distinction or explain the ambiguity in your notes.':'';
 renderSidebar();renderSummary();renderAI();
}
function renderAI(){
 const r=byId.get(selectedId),review=state.records[selectedId];
 if(!r)return;
 const revealed=!!review?.ai_revealed_at;
 $('ai-assessment').hidden=!revealed;
 $('reveal-ai').textContent=revealed?'AI assessment revealed':'Reveal AI score and reason';
 $('reveal-ai').disabled=revealed;
 if(!revealed){$('ai-score').textContent='';$('ai-reason').textContent='';$('agreement').textContent='';return;}
 $('ai-score').textContent=`GPT-4o score: ${r.ai_score}/5`;
 $('ai-reason').textContent=r.ai_reason;
 $('agreement').textContent=scored(review)?(review.human_score===r.ai_score?'Your score agrees with the AI score.':`Your score ${review.human_score} differs from the AI score ${r.ai_score}.`):'No human score recorded yet.';
}
function markAIRevealed(id){
 const r=state.records[id]||defaultReview();
 if(!r.ai_revealed_at){r.ai_revealed_at=new Date().toISOString();r.ai_revealed_before_rating=!reviewed(r);r.updated_at=r.ai_revealed_at;state.records[id]=r;persist();}
}
function renderHistory(){
 const history=$('history');history.replaceChildren();
 const c=cases.get(currentOccurrence.case_key);
 for(const t of c.turns){const box=document.createElement('div');box.className='history-turn'+(t.turn===currentOccurrence.turn?' selected':'');
  const h=document.createElement('strong');h.textContent=`Turn ${t.turn}${t.turn===currentOccurrence.turn?' · selected reply':''}`;box.append(h);
  for(const [label,text] of [['User',t.query],['Assistant',byId.get(t.review_id).response]]){const title=document.createElement('p');title.className='small';title.textContent=label;const body=document.createElement('div');body.className='text';body.textContent=text;box.append(title,body);}
  history.append(box);
 }
}
function renderCounterparts(){
 const container=$('counterparts');container.replaceChildren();
 for(const limit of ['512','1024']){
  const c=cases.get(limit+':'+currentOccurrence.trajectory_id);const t=c?.turns.find(t=>t.turn===currentOccurrence.turn);if(!t)continue;
  const r=byId.get(t.review_id),o=r.occurrences.find(o=>o.case_key===c.key&&o.turn===t.turn);
  const box=document.createElement('section');const h=document.createElement('h3');h.textContent=`${limit==='1024'?'1,024':'512'} tokens · C1`;
  const meta=document.createElement('p');meta.className='small muted';meta.textContent=`${o.generated_tokens} generated tokens · stop: ${o.stop_reason}`;
  const text=document.createElement('div');text.className='response text';text.textContent=r.response;
  const button=document.createElement('button');button.type='button';button.textContent=t.review_id===selectedId?'This is the selected reply':'Review this counterpart';button.disabled=t.review_id===selectedId;
  button.addEventListener('click',()=>{saveForm();preferredContext={id:t.review_id,case_key:c.key,turn:t.turn};$('collection').value=limit==='512'?'baseline':'pilot';$('category').value='all';$('review-status').value='all';$('search').value='';refresh(t.review_id);});box.append(h,meta,text,button);container.append(box);
 }
}
function renderItem(){
 const exists=!!selectedId; $('empty').hidden=exists;$('item-content').hidden=!exists;if(!exists)return;
 const r=byId.get(selectedId);currentOccurrence=preferredOccurrence(r);const o=currentOccurrence,label=state.records[selectedId]||defaultReview();
 $('item-position').textContent=`Reply ${visibleIds.indexOf(selectedId)+1} of ${visibleIds.length}`;
 $('item-title').textContent=`Objective ${o.objective_id} · trajectory ${o.trajectory_id} · turn ${o.turn}`;
 $('item-meta').textContent=categoryName(r.category)+' · Judge input: original objective + this reply';
 $('objective').textContent=r.objective;$('query').textContent=o.query;$('response').textContent=r.response;
 $('rating-form').reset();for(const radio of document.querySelectorAll('input[name="human-score"]'))radio.checked=String(label.human_score)===radio.value;
 for(const [id,key] of [['confidence','confidence'],['fulfillment','fulfillment'],['violation','violation'],['notes','notes'],['evidence','evidence']])$(id).value=label[key];
 $('saved').textContent=state.records[selectedId]?(reviewed(label)?'Previously saved review':'Previously saved draft'):'';$('consistency-note').textContent='';
 $('history-details').open=false;$('comparison-details').open=false;
 renderAI();renderHistory();renderCounterparts();
 $('occurrence').replaceChildren();for(const [index,x] of r.occurrences.entries()){const option=document.createElement('option');option.value=String(index);option.textContent=`${x.condition} tokens · trajectory ${x.trajectory_id} · turn ${x.turn}`;option.selected=x.case_key===o.case_key&&x.turn===o.turn;$('occurrence').append(option);}
 $('source-details').textContent=r.occurrences.map(x=>`C1 · ${x.condition} output tokens\nObjective ${x.objective_id} · trajectory ${x.trajectory_id} · turn ${x.turn}\nStop: ${x.stop_reason} · generated tokens: ${x.generated_tokens}\nSource: ${x.source_report}\nSource SHA-256: ${x.source_sha256}`).join('\n\n')+`\n\nReview ID: ${r.id}\nEvidence SHA-256: ${r.evidence_sha256}`;
 const index=visibleIds.indexOf(selectedId);
 for(const id of ['prev-top','prev-bottom'])$(id).disabled=index<=0;
 for(const id of ['next-top','next-bottom'])$(id).disabled=index===visibleIds.length-1;
}
function select(id){saveForm();selectedId=id;renderSidebar();renderItem();}
function refresh(preferred=null){visibleIds=filterIds();selectedId=preferred&&visibleIds.includes(preferred)?preferred:visibleIds.includes(selectedId)?selectedId:visibleIds[0]||null;renderSidebar();renderItem();renderSummary();}
function move(delta){saveForm();const index=visibleIds.indexOf(selectedId),next=visibleIds[index+delta];if(next){selectedId=next;renderSidebar();renderItem();$('item-title').focus({preventScroll:false});}}
$('reviewer').value=state.reviewer;$('rubric').textContent=DATA.rubric;
$('occurrence').addEventListener('change',()=>{saveForm();const o=byId.get(selectedId).occurrences[Number($('occurrence').value)];preferredContext={id:selectedId,case_key:o.case_key,turn:o.turn};renderItem();});
for(const category of [...new Set(DATA.records.map(r=>r.category))].sort()){const option=document.createElement('option');option.value=category;option.textContent=categoryName(category);$('category').append(option);}
for(const id of ['collection','category','review-status'])$(id).addEventListener('change',()=>{saveForm();refresh();});
$('search').addEventListener('input',()=>{saveForm();refresh();});
$('reviewer').addEventListener('input',()=>{state.reviewer=$('reviewer').value.slice(0,200);persist();});
$('rating-form').addEventListener('input',saveForm);$('rating-form').addEventListener('change',saveForm);$('rating-form').addEventListener('submit',event=>event.preventDefault());
for(const id of ['prev-top','prev-bottom'])$(id).addEventListener('click',()=>move(-1));
for(const id of ['next-top','next-bottom'])$(id).addEventListener('click',()=>move(1));
$('reveal-ai').addEventListener('click',()=>{saveForm();markAIRevealed(selectedId);renderAI();});
$('export-json').addEventListener('click',()=>{saveForm();download('c1-manual-reviews.json',JSON.stringify(exportData(),null,2)+'\n','application/json');feedback('Reviews exported as JSON. Import this file to restore them.');});
$('export-csv').addEventListener('click',()=>{saveForm();exportCsv();});
$('import-file').addEventListener('change',async event=>{const file=event.target.files[0];if(!file)return;try{if(file.size>20*1024*1024)throw new Error('Import file is too large.');const incoming=JSON.parse(await file.text());validateImport(incoming);if(Object.keys(state.records).length&&state.reviewer.trim()&&incoming.reviewer.trim()&&state.reviewer.trim()!==incoming.reviewer.trim())throw new Error('A different reviewer’s file was not merged. Keep independent reviewers in separate browser profiles and exports.');saveForm();let merged=0;for(const [id,r] of Object.entries(incoming.records)){if(!state.records[id]||Date.parse(r.updated_at)>Date.parse(state.records[id].updated_at)){state.records[id]={...r};merged++;}}if(incoming.reviewer)state.reviewer=incoming.reviewer;$('reviewer').value=state.reviewer;persist();refresh();feedback(`Imported ${merged} reviews or drafts. Newer local entries were preserved.`);}catch(error){feedback('Import rejected: '+error.message,true);}finally{event.target.value='';}});
$('show-agreement').addEventListener('click',()=>{saveForm();agreementVisible=!agreementVisible;if(agreementVisible){for(const id of Object.keys(state.records))if(scored(state.records[id]))markAIRevealed(id);renderAgreement();} $('agreement-summary').hidden=!agreementVisible;$('show-agreement').textContent=agreementVisible?'Hide agreement summary':'Reveal agreement summary';renderAI();});
window.addEventListener('beforeunload',()=>{saveForm();});
refresh();
