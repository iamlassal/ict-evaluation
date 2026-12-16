const $ = id => document.getElementById(id);
const definitions = [
  ['human_approach', 'Human approach', '#79b9ef', 'Human visibly initiates an approach towards the handover.'],
  ['object_presented', 'Object presented', '#e9bb71', 'Giver makes the object accessible to the receiver.'],
  ['receiver_grasp', 'Receiver grasp', '#82d3a2', 'Receiver establishes a grasp, not merely contact.'],
  ['giver_release', 'Giver release', '#c1a3e8', 'Giver relinquishes its grasp of the object.'],
  ['object_drop', 'Object drop', '#f18f8c', 'Object undergoes an uncontrolled fall.'],
  ['transfer_completed', 'Transfer completed', '#75d0d7', 'Receiver establishes sole, stable control of the object.'],
];
const statuses = [
  ['unreviewed', 'Unreviewed'], ['occurred', 'Occurred'],
  ['not_occurred', 'Not occurred'], ['uncertain', 'Uncertain'],
  ['not_applicable', 'Not applicable'],
];
let trials = [], trial = null, annotation = null, images = [], frameNumbers = [], frame = 0;
let timer = null, busy = false, undo = [];
let pending = null, saving = null, saveError = false;
const canvas = $('frame'), ctx = canvas.getContext('2d');

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(await response.text());
  return response;
}
function saveStatus(message, error = false) {
  $('save-status').textContent = message;
  $('save-status').classList.toggle('error', error);
  $('retry').hidden = !error;
}
// Only one write at a time. If several edits occur while saving, retain the newest.
function queueSave() {
  pending = JSON.stringify(annotation);
  return save();
}
function save() {
  if (saving) return saving;
  saving = (async () => {
    saveError = false;
    while (pending !== null) {
      const data = pending;
      pending = null;
      saveStatus('Saving…');
      try {
        await request(`/api/trials/${encodeURIComponent(trial.id)}`, {
          method: 'PUT', headers: {'Content-Type': 'application/json'}, body: data,
        });
        const item = trials.find(t => t.id === trial.id);
        item.state = JSON.parse(data).state;
        renderTrials();
      } catch (error) {
        pending ??= data;
        saveError = true;
        saveStatus('Save failed: ' + error.message.trim(), true);
        break;
      }
    }
    if (!saveError) saveStatus('Saved');
  })().finally(() => { saving = null; });
  return saving;
}
async function flush() {
  if (saving) await saving;
  if (pending !== null && !saveError) await save();
  return pending === null;
}
$('retry').onclick = () => save();
window.addEventListener('beforeunload', e => {
  if (pending !== null || saving) { e.preventDefault(); e.returnValue = ''; }
});

function renderTrials() {
  const query = $('search').value.toLowerCase(), filter = $('filter').value;
  const list = $('trial-list');
  list.replaceChildren();
  $('progress').textContent = `${trials.filter(t => t.state === 'complete').length} / ${trials.length} completed`;
  for (const t of trials) {
    if (!t.id.toLowerCase().includes(query)) continue;
    if (filter === 'unfinished' && t.state === 'complete') continue;
    if (filter === 'complete' && t.state !== 'complete') continue;
    const button = document.createElement('button');
    button.className = 'trial' + (t.id === trial?.id ? ' active' : '');
    button.disabled = busy;
    button.textContent = t.id;
    const dot = document.createElement('span');
    dot.className = 'dot ' + t.state;
    dot.title = t.state.replaceAll('_', ' ');
    button.append(dot);
    button.onclick = () => openTrial(t.id);
    list.append(button);
  }
}
$('search').oninput = renderTrials;
$('filter').onchange = renderTrials;

function pause() {
  clearInterval(timer);
  timer = null;
  $('play').textContent = '▶ Play';
}
function showFrame(index) {
  if (!images.length) return;
  frame = Math.max(0, Math.min(images.length - 1, index));
  const img = images[frame];
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  $('seek').value = frame;
  $('frame-info').textContent = `Frame ${frameNumbers[frame]} / ${frameNumbers.at(-1)}`;
  $('time-info').textContent = `${(frameNumbers[frame] / trial.fps).toFixed(3)} s / ${(frameNumbers.at(-1) / trial.fps).toFixed(3)} s`;
}
function play() {
  if (!images.length || busy) return;
  if (frame === images.length - 1) showFrame(0);
  $('play').textContent = 'Ⅱ Pause';
  timer = setInterval(() => {
    if (frame === images.length - 1) pause();
    else showFrame(frame + 1);
  }, 1000 / (trial.fps * Number($('speed').value)));
}
function togglePlay() { if (timer !== null) pause(); else play(); }
function step(amount) {
  if (busy || !images.length) return;
  pause();
  showFrame(amount === 'first' ? 0 : amount === 'last' ? images.length - 1 : frame + Number(amount));
}
$('play').onclick = togglePlay;
$('speed').onchange = () => { if (timer !== null) { pause(); play(); } };
$('seek').oninput = () => { pause(); showFrame(Number($('seek').value)); };
document.querySelectorAll('[data-step]').forEach(b => b.onclick = () => step(b.dataset.step));

function setBusy(value) {
  busy = value;
  const disabled = value || !images.length;
  for (const el of document.querySelectorAll('.controls button, .controls select, #seek, #notes, #complete, #undo')) el.disabled = disabled;
  renderTrials();
  renderEvents();
}
async function openTrial(id) {
  if (busy) return;
  pause();
  setBusy(true);
  if (!await flush()) { setBusy(false); return; }
  images = []; frameNumbers = []; frame = 0; trial = null; annotation = null; undo = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('frame-info').textContent = $('time-info').textContent = '—';
  $('notes').value = '';
  $('seek').value = 0;
  $('trial-title').textContent = `Trial ${id}`;
  $('metadata').textContent = '';
  $('loading').textContent = 'Loading…';
  renderEvents();
  try {
    trial = await (await request(`/api/trials/${encodeURIComponent(id)}`)).json();
    annotation = trial.annotation;
    annotation.events ??= {};
    for (const [key] of definitions) annotation.events[key] ??= {status: 'unreviewed', frame: null};
    $('notes').value = annotation.notes || '';
    $('metadata').textContent = `${trial.task} · ${trial.robot} · ${trial.fps} FPS`;
    frameNumbers = trial.frames.map(name => Number(name.match(/\d+/)[0]));
    let loaded = 0;
    // Fetch all JPEGs and decode them before enabling the viewer. No streaming or custom cache.
    images = await Promise.all(trial.frames.map(async (_, index) => {
      const img = new Image();
      img.src = `/api/trials/${encodeURIComponent(id)}/frames/${index}`;
      await img.decode();
      $('loading').textContent = `Loading ${++loaded} / ${trial.frames.length}`;
      return img;
    }));
    canvas.width = images[0].naturalWidth;
    canvas.height = images[0].naturalHeight;
    $('seek').max = images.length - 1;
    $('loading').textContent = `${images.length} frames`;
    showFrame(0);
    saveStatus(annotation.state === 'unannotated' ? 'Not annotated' : 'Saved');
  } catch (error) {
    $('loading').textContent = 'Load failed: ' + error.message;
    images = []; annotation = null;
  } finally { setBusy(false); }
}

function jumpTo(originalFrame) {
  pause();
  showFrame(frameNumbers.indexOf(originalFrame));
}
function renderEvents() {
  const list = $('events'), markers = $('markers');
  list.replaceChildren(); markers.replaceChildren();
  for (const [i, [key, name, color, description]] of definitions.entries()) {
    const event = annotation?.events[key] ?? {status:'unreviewed', frame:null};
    const el = document.createElement('div');
    el.className = 'event'; el.title = description;
    const title = document.createElement('div'); title.className = 'event-title';
    const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = color;
    title.append(dot, `${i+1}. ${name}`);
    const controls = document.createElement('div'); controls.className = 'event-controls';
    const select = document.createElement('select');
    select.setAttribute('aria-label', name + ' status');
    for (const [value, label] of statuses) select.add(new Option(label, value));
    select.value = event.status;
    select.disabled = busy || !images.length;
    select.onchange = () => mark(key, select.value);
    const button = document.createElement('button'); button.textContent = 'Mark';
    button.disabled = select.disabled; button.onclick = () => mark(key, 'occurred');
    controls.append(select, button);
    const info = document.createElement('div'); info.className = 'event-frame';
    if (event.status === 'occurred') {
      const jump = document.createElement('button');
      jump.textContent = `Frame ${event.frame} · ${(event.frame / trial.fps).toFixed(3)} s`;
      jump.disabled = select.disabled; jump.onclick = () => jumpTo(event.frame);
      info.append(jump);
      const marker = document.createElement('button');
      marker.className = 'marker'; marker.textContent = i+1;
      marker.title = `${name} · frame ${event.frame}`;
      marker.style.setProperty('--event-color', color);
      marker.style.background = color;
      marker.style.left = `${100 * frameNumbers.indexOf(event.frame) / Math.max(1, frameNumbers.length - 1)}%`;
      // Stagger markers in two rows to make adjacent events easier to click.
      marker.style.top = `${(i % 2) * 17}px`;
      marker.disabled = select.disabled;
      marker.onclick = () => jumpTo(event.frame);
      markers.append(marker);
    } else info.textContent = statuses.find(([s]) => s === event.status)?.[1] || event.status;
    el.append(title, controls, info); list.append(el);
  }
  $('undo').disabled = busy || !undo.length;
}
function remember() { undo.push(JSON.stringify(annotation)); }
function mark(key, status) {
  if (busy || !images.length) return;
  remember();
  annotation.events[key] = {status, frame: status === 'occurred' ? frameNumbers[frame] : null};
  annotation.state = 'in_progress';
  renderEvents(); queueSave();
}
function undoEdit() {
  if (busy || !undo.length) return;
  annotation = JSON.parse(undo.pop());
  if (annotation.state === 'unannotated') annotation.state = 'in_progress';
  $('notes').value = annotation.notes;
  renderEvents(); queueSave();
}
$('undo').onclick = undoEdit;
$('notes').onfocus = () => { if (annotation && !busy) remember(); };
$('notes').oninput = () => {
  if (busy || !annotation) return;
  annotation.notes = $('notes').value;
  annotation.state = 'in_progress';
  renderEvents(); queueSave();
};
async function complete() {
  if (busy || !images.length) return;
  pause();
  const missing = definitions.filter(([key]) => annotation.events[key].status === 'unreviewed');
  if (missing.length && !confirm('Mark these events as not occurred?\n\n' + missing.map(([,name]) => name).join('\n'))) return;
  remember();
  for (const [key] of missing) annotation.events[key] = {status:'not_occurred', frame:null};
  annotation.state = 'complete';
  setBusy(true);
  await queueSave();
  const saved = await flush();
  setBusy(false);
  if (!saved) return;
  const index = trials.findIndex(t => t.id === trial.id);
  const next = trials.slice(index+1).concat(trials.slice(0,index)).find(t => t.state !== 'complete');
  if (next) await openTrial(next.id);
  else saveStatus('All trials completed');
}
$('complete').onclick = complete;
document.addEventListener('keydown', e => {
  if (busy || !images.length || e.target.matches('input, textarea, select') && e.target !== $('seek')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undoEdit(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === ' ') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); step((e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1)); }
  else if (e.key === 'Home' || e.key === 'End') { e.preventDefault(); step(e.key === 'Home' ? 'first' : 'last'); }
  else if (/^[1-6]$/.test(e.key)) { e.preventDefault(); mark(definitions[Number(e.key)-1][0], 'occurred'); }
  else if (e.key === 'Enter') { e.preventDefault(); complete(); }
});
(async () => {
  setBusy(true);
  try {
    trials = await (await request('/api/trials')).json();
    setBusy(false);
    const first = trials.find(t => t.state !== 'complete') || trials[0];
    if (first) await openTrial(first.id);
  } catch (error) { $('loading').textContent = error.message; setBusy(false); }
})();
