(function(){
  const card = document.querySelector('.run-card');
  if(!card) return;
  const taskId = card.dataset.taskId;
  const fill = document.getElementById('progress-fill');
  const msg = document.getElementById('status-message');
  const txt = document.getElementById('progress-text');
  async function poll(){
    try{
      const r = await fetch(`/api/status/${taskId}`);
      const data = await r.json();
      const p = Math.max(0, Math.min(100, data.progress || 0));
      fill.style.width = `${p}%`;
      txt.textContent = `${p}%`;
      msg.textContent = data.message || 'Running...';
      if(data.status === 'completed'){
        window.location.href = `/results/${taskId}`;
        return;
      }
      if(data.status === 'failed'){
        msg.textContent = `Workflow failed: ${data.message}`;
        card.classList.add('failed');
        return;
      }
    } catch(e){
      msg.textContent = 'Waiting for status update...';
    }
    setTimeout(poll, 1800);
  }
  poll();
})();
