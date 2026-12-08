function parseCsvHeader(text){
  const firstLine = text.split(/\r?\n/).find(line => line.trim().length > 0) || '';
  const cols=[]; let cur=''; let inQuotes=false;
  for(let i=0;i<firstLine.length;i++){
    const ch=firstLine[i];
    if(ch==='"'){ inQuotes=!inQuotes; }
    else if(ch===',' && !inQuotes){ cols.push(cur.trim().replace(/^"|"$/g,'')); cur=''; }
    else cur+=ch;
  }
  if(cur.length) cols.push(cur.trim().replace(/^"|"$/g,''));
  return cols.filter(Boolean);
}
function fillSelect(sel, cols, includeNone=false){
  if(!sel) return;
  sel.innerHTML='';
  if(includeNone){ const opt=document.createElement('option'); opt.value='__none__'; opt.textContent='None'; sel.appendChild(opt); }
  cols.forEach(c=>{const opt=document.createElement('option'); opt.value=c; opt.textContent=c; sel.appendChild(opt);});
}
function addConstraintRow(cols=[]){
  const box=document.getElementById('constraintsBox'); if(!box) return;
  const row=document.createElement('div'); row.className='constraint-row';
  row.innerHTML=`
    <label>Column <select class="con-col"></select></label>
    <label>Operator <select class="con-op"><option>>=</option><option><=</option><option>></option><option><</option></select></label>
    <label>Threshold <input class="con-thr" type="number" step="any" value="0"></label>
    <label>Direction <select class="con-dir"><option value="max">higher better</option><option value="min">lower better</option></select></label>
    <label>Label <input class="con-label" placeholder="Shown in figures"></label>
    <button class="remove-btn" type="button">×</button>`;
  box.appendChild(row);
  const select=row.querySelector('.con-col'); fillSelect(select, cols.length?cols:window.__caprCols||[], false);
  row.querySelector('.remove-btn').addEventListener('click',()=>{row.remove(); updateConstraintsJson();});
  row.querySelectorAll('input,select').forEach(el=>el.addEventListener('input',updateConstraintsJson));
  updateConstraintsJson();
}
function updateConstraintsJson(){
  const rows=[...document.querySelectorAll('.constraint-row')];
  const data=rows.map(r=>{
    const col=r.querySelector('.con-col')?.value;
    const op=r.querySelector('.con-op')?.value;
    const threshold=r.querySelector('.con-thr')?.value;
    const direction=r.querySelector('.con-dir')?.value;
    const label=r.querySelector('.con-label')?.value || `${col} ${op} ${threshold}`;
    return {column:col, op, threshold, direction, label};
  }).filter(x=>x.column && x.threshold!=='' && x.threshold!==undefined);
  const hidden=document.getElementById('constraintsJson'); if(hidden) hidden.value=JSON.stringify(data);
}
function populateColumnPreview(cols){
  window.__caprCols=cols;
  ['nameCol','smilesCol'].forEach(id=>fillSelect(document.getElementById(id), cols, true));
  ['mainCol','auxCol'].forEach(id=>fillSelect(document.getElementById(id), cols, false));
  if(cols.includes('SMILES')) document.getElementById('smilesCol').value='SMILES';
  if(cols.includes('NAME')) document.getElementById('nameCol').value='NAME';
  const guessesMain=['Dv','density','Q','BDE','Tdec'];
  const guessesAux=['SAScore','SAS','SA_score'];
  const main=guessesMain.find(c=>cols.includes(c)); if(main) document.getElementById('mainCol').value=main;
  const aux=guessesAux.find(c=>cols.includes(c)); if(aux) document.getElementById('auxCol').value=aux;
  document.getElementById('mainLabel').value=document.getElementById('mainCol').value||'';
  document.getElementById('auxLabel').value=document.getElementById('auxCol').value||'';
  const preview=document.getElementById('columnPreview');
  if(preview){ preview.innerHTML=cols.map(c=>`<span>${c}</span>`).join(''); document.getElementById('previewPanel').style.display='block'; }
  document.querySelectorAll('.con-col').forEach(sel=>{const old=sel.value; fillSelect(sel, cols, false); if(cols.includes(old)) sel.value=old;});
}
document.addEventListener('DOMContentLoaded',()=>{
  const file=document.getElementById('csvFile');
  if(file){ file.addEventListener('change',()=>{
    const f=file.files[0]; if(!f) return;
    const reader=new FileReader();
    reader.onload=e=>populateColumnPreview(parseCsvHeader(e.target.result));
    reader.readAsText(f.slice(0, 4096));
  }); }
  const add=document.getElementById('addConstraint'); if(add) add.addEventListener('click',()=>addConstraintRow(window.__caprCols||[]));
  const form=document.getElementById('customForm'); if(form) form.addEventListener('submit', updateConstraintsJson);
});

function renderRunLog(logs){
  const box=document.getElementById('runLog'); if(!box) return;
  box.innerHTML=(logs||[]).map(row=>`<li><span>${row.time||''}</span>${row.message||''}</li>`).join('');
}
function renderPreviewFigures(figs){
  const panel=document.getElementById('livePreviewPanel');
  const grid=document.getElementById('livePreviewGrid');
  if(!panel||!grid) return;
  if(!figs||!figs.length){ panel.style.display='none'; return; }
  panel.style.display='block';
  grid.innerHTML=figs.map(f=>`
    <figure class="figure-card">
      <button class="image-button view-figure" type="button" data-img="${f.url}" data-title="${f.name}"><img src="${f.url}" alt="${f.name}"></button>
      <figcaption>${f.name}</figcaption>
      <button class="btn small view-figure" type="button" data-img="${f.url}" data-title="${f.name}">Display</button>
    </figure>`).join('');
  bindFigureModalButtons();
}
async function pollTask(taskId){
  try{
    const res=await fetch(`/api/task/${taskId}`, {cache:'no-store'});
    if(!res.ok) throw new Error('Task status request failed');
    const data=await res.json();
    const bar=document.getElementById('progressBar');
    const val=document.getElementById('progressValue');
    const msg=document.getElementById('progressMessage');
    const state=document.getElementById('taskState');
    const actions=document.getElementById('progressActions');
    const view=document.getElementById('viewResultsBtn');
    const err=document.getElementById('progressError');
    if(bar) bar.style.width=`${data.progress||0}%`;
    if(val) val.textContent=`${data.progress||0}%`;
    if(msg) msg.textContent=data.message||'';
    if(state){ state.textContent=data.state||''; state.dataset.state=data.state||''; }
    renderRunLog(data.logs||[]);
    if(data.state==='completed'){
      if(actions) actions.style.display='flex';
      if(view && data.results_url) view.href=data.results_url;
      renderPreviewFigures(data.preview_figures||[]);
      return;
    }
    if(data.state==='failed'){
      if(err){ err.style.display='block'; err.textContent=data.error||data.message||'Task failed'; }
      return;
    }
    setTimeout(()=>pollTask(taskId), 800);
  }catch(e){
    const msg=document.getElementById('progressMessage');
    if(msg) msg.textContent='Temporary status error; retrying...';
    setTimeout(()=>pollTask(taskId), 1400);
  }
}
function bindProgressPage(){
  const panel=document.querySelector('.progress-panel[data-task-id]');
  if(!panel) return;
  pollTask(panel.dataset.taskId);
  const btn=document.getElementById('refreshPreviewBtn');
  if(btn) btn.addEventListener('click',()=>pollTask(panel.dataset.taskId));
}
function openFigureModal(src,title){
  const modal=document.getElementById('figureModal');
  const img=document.getElementById('modalImage');
  const t=document.getElementById('modalTitle');
  if(!modal||!img) return;
  img.src=src; if(t) t.textContent=title||'Figure';
  modal.classList.add('show'); modal.setAttribute('aria-hidden','false');
}
function closeFigureModal(){
  const modal=document.getElementById('figureModal');
  if(!modal) return;
  modal.classList.remove('show'); modal.setAttribute('aria-hidden','true');
}
function bindFigureModalButtons(){
  document.querySelectorAll('.view-figure,.image-button').forEach(btn=>{
    if(btn.dataset.bound==='1') return;
    btn.dataset.bound='1';
    btn.addEventListener('click',()=>openFigureModal(btn.dataset.img, btn.dataset.title));
  });
  document.querySelectorAll('[data-close-modal]').forEach(btn=>{
    if(btn.dataset.bound==='1') return;
    btn.dataset.bound='1';
    btn.addEventListener('click',closeFigureModal);
  });
}
function bindFigureFilter(){
  const input=document.getElementById('figureFilter');
  const grid=document.getElementById('figureGrid');
  const tabs=[...document.querySelectorAll('.tab-btn[data-category]')];
  if(!grid) return;
  let currentCategory='all';
  function applyFilter(){
    const q=(input?.value||'').trim().toLowerCase();
    grid.querySelectorAll('.figure-card').forEach(card=>{
      const matchText=(card.dataset.name||'').includes(q);
      const matchCat=currentCategory==='all' || card.dataset.category===currentCategory;
      card.style.display=(matchText && matchCat)?'block':'none';
    });
  }
  if(input) input.addEventListener('input', applyFilter);
  tabs.forEach(btn=>btn.addEventListener('click',()=>{
    currentCategory=btn.dataset.category || 'all';
    tabs.forEach(b=>b.classList.toggle('active', b===btn));
    applyFilter();
  }));
  applyFilter();
}
document.addEventListener('DOMContentLoaded',()=>{
  bindProgressPage();
  bindFigureModalButtons();
  bindFigureFilter();
  document.addEventListener('keydown',e=>{ if(e.key==='Escape') closeFigureModal(); });
});
