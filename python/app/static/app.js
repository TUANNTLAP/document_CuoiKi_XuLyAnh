let currentSession = null;

async function loadStatus() {
  try {
    const response = await fetch('/api/status');
    const data = await response.json();
    document.getElementById('appStatus').textContent =
      `Stitch ✓ · Restore ✓ · Depth fallback · Search fallback`;
  } catch (_) {
    document.getElementById('appStatus').textContent = 'Server offline';
  }
}

function card(url, label) {
  return `<div class="image-card"><img src="${url}" alt="${label}"><span>${label}</span></div>`;
}

document.getElementById('runPipeline').addEventListener('click', async () => {
  const files = document.getElementById('images').files;
  if (!files.length) {
    document.getElementById('pipelineMessage').textContent = 'Hãy chọn ít nhất một ảnh.';
    return;
  }
  if (files.length > 3) {
    document.getElementById('pipelineMessage').textContent = 'Chỉ hỗ trợ từ 1 đến 3 ảnh.';
    return;
  }

  const form = new FormData();
  [...files].forEach(file => form.append('images', file));
  form.append('reference', document.getElementById('reference').value);
  form.append('intensity', document.getElementById('intensity').value);
  const clean = document.getElementById('clean').files[0];
  if (clean) form.append('clean', clean);

  document.getElementById('pipelineMessage').textContent = 'Đang xử lý pipeline...';
  const response = await fetch('/api/pipeline', { method:'POST', body:form });
  const data = await response.json();
  if (!response.ok) {
    document.getElementById('pipelineMessage').textContent =
      `Lỗi [${data.error.code}]: ${data.error.message}`;
    document.getElementById('stitchBadge').textContent = 'Lỗi';
    return;
  }

  currentSession = data.session;
  document.getElementById('stitchBadge').textContent = data.stitch_status;
  document.getElementById('pipelineMessage').textContent = data.stitch_message;
  document.getElementById('stitchImages').innerHTML =
    card(data.images.panorama, 'Panorama') +
    card(data.images.warp_overlay, 'Warp overlay') +
    card(data.images.valid_mask, 'Valid mask');
  document.getElementById('restorationImages').innerHTML =
    card(data.images.restored_baseline, 'Baseline') +
    card(data.images.restored, 'Enhanced (NLM)');

  const metric = data.restoration.metrics;
  document.getElementById('metrics').textContent =
    metric.error ? `Không đo được: ${metric.error}` :
    Object.keys(metric).length ? JSON.stringify(metric, null, 2) :
    'Chưa có ảnh sạch; tải ảnh sạch để tính PSNR/SSIM.';

  document.getElementById('depthImages').innerHTML =
    card(data.images.depth_map, 'Depth map') +
    card(data.images.effect, 'Depth effect') +
    card(data.images.foreground_mask, 'Soft foreground') +
    card(data.images.object_edges, 'Object edges');

  document.getElementById('exportLink').href = `/api/export/${currentSession}`;
  document.getElementById('exportLink').textContent = 'Tải ZIP kết quả';
});

document.getElementById('intensity').addEventListener('input', event => {
  document.getElementById('intensityValue').textContent = `${event.target.value}%`;
});

document.getElementById('intensity').addEventListener('change', async event => {
  if (!currentSession) return;
  const response = await fetch('/api/effect', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session:currentSession, intensity:Number(event.target.value)})
  });
  if (!response.ok) return;
  const data = await response.json();
  document.getElementById('depthImages').innerHTML =
    card(document.querySelector('#depthImages img')?.src || '', 'Depth map') +
    card(`${data.effect}?v=${Date.now()}`, 'Depth effect') +
    card(document.querySelectorAll('#depthImages img')[2]?.src || '', 'Soft foreground') +
    card(document.querySelectorAll('#depthImages img')[3]?.src || '', 'Object edges');
});

async function runSearch() {
  const query = document.getElementById('query').value.trim();
  const response = await fetch('/api/search', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query, top_k:5})
  });
  const data = await response.json();
  if (!response.ok) {
    document.getElementById('searchMessage').textContent =
      `Lỗi [${data.error.code}]: ${data.error.message}`;
    document.getElementById('searchResults').innerHTML = '';
    return;
  }
  document.getElementById('searchMessage').textContent = data.method;
  document.getElementById('searchResults').innerHTML = data.results.map(item =>
    `<article class="search-card">
      <img src="${item.url}" alt="${item.caption_en}">
      <b>${item.caption_vi}</b>
      <span>${(item.score * 100).toFixed(1)}% · ${item.file}</span>
    </article>`
  ).join('');
}

document.getElementById('searchButton').addEventListener('click', runSearch);
document.getElementById('query').addEventListener('keydown', event => {
  if (event.key === 'Enter') runSearch();
});

loadStatus();
