const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

field(
  'txt',
  'Transcript',
  'Welcome to the engineering lab. Today we are comparing three ways to make audio easier to explore. First we will create searchable captions.',
  'area',
)
slider('rate', 'Words per minute', 140, 80, 240)
slider('len', 'Words per cue', 7, 3, 14)
let vtt = ''
function stamp(t) {
  let ms = Math.round(t * 1000)
  return (
    [
      Math.floor(ms / 3600000),
      Math.floor(ms / 60000) % 60,
      Math.floor(ms / 1000) % 60,
    ]
      .map((x) => String(x).padStart(2, '0'))
      .join(':') +
    '.' +
    String(ms % 1000).padStart(3, '0')
  )
}
button('Download SRT', () => {
  const cues = vtt.trim().split('\n\n').slice(1)
  download(
    'captions.srt',
    cues
      .map(
        (c, i) =>
          i +
          1 +
          '\n' +
          c.replace(
            /^(.+?) --> (.+?)$/m,
            (_, a, b) => a.replace('.', ',') + ' --> ' + b.replace('.', ','),
          ),
      )
      .join('\n\n'),
  )
})
const file = document.createElement('input')
file.type = 'file'
file.accept = '.txt'
file.setAttribute('aria-label', 'Load plain text')
panel.append('Load text · up to 12,000 characters', file)
file.onchange = async () => {
  if (!file.files.length) return
  const text = await file.files[0].slice(0, 50000).text()
  if (text.length > 12000) {
    alert('Choose a shorter file.')
    return
  }
  panel.querySelector('textarea').value = text
  render()
}
function render() {
  let a = val('txt').trim().split(/\s+/).filter(Boolean),
    n = num('len'),
    t = 60 / num('rate')
  vtt = 'WEBVTT\n\n'
  for (let i = 0; i < a.length; i += n)
    vtt +=
      stamp(i * t) +
      ' --> ' +
      stamp(Math.min(a.length, i + n) * t) +
      '\n' +
      esc(a.slice(i, i + n).join(' ')) +
      '\n\n'
  out.innerHTML =
    hero('Estimated duration', stamp(a.length * t)) +
    '<pre>' +
    esc(vtt) +
    '</pre>'
}
button('Download VTT', () => {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([vtt], { type: 'text/vtt' }))
  a.download = 'captions.vtt'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
})

render()

function download(name, text) {
  const a = document.createElement('a')
  a.download = name
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }))
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
