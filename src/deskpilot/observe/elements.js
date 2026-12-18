// Installed once per document in an isolated world, so the page cannot see or replace it.
// All rectangles are CSS pixels relative to the top-level viewport.
(() => {
  if (globalThis.dp) return;
  const SELECTOR = [
    'a[href]', 'button', 'input:not([type=hidden])', 'select', 'textarea', 'summary',
    '[contenteditable=""]', '[contenteditable=true]', '[role=button]', '[role=link]', '[role=tab]',
    '[role=menuitem]', '[role=option]', '[role=checkbox]', '[role=radio]', '[role=switch]',
    '[role=textbox]', '[role=searchbox]', '[role=combobox]', '[role=terminal]',
    '[tabindex]:not([tabindex="-1"])',
  ].join(',');
  const MAX_ELEMENTS = 150;
  const doc = Math.random().toString(36).slice(2, 10);
  const numbers = new WeakMap(), nodes = new Map();
  let last = 0;

  const clean = s => (s || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const tag = e => e.localName;
  const parent = e => e.parentElement || e.getRootNode().host || e.ownerDocument.defaultView?.frameElement || null;

  const role = e => {
    if (e.closest('.xterm,[role=terminal]')) return 'terminal';
    const explicit = e.getAttribute('role');
    if (explicit) return explicit.split(' ')[0];
    if (tag(e) === 'a') return 'link';
    if (tag(e) === 'button' || tag(e) === 'summary') return 'button';
    if (tag(e) === 'select') return 'combobox';
    if (tag(e) === 'textarea' || e.isContentEditable) return 'textbox';
    if (tag(e) === 'input') {
      const types = {search: 'searchbox', checkbox: 'checkbox', radio: 'radio', range: 'slider',
                     button: 'button', submit: 'button', reset: 'button', image: 'button',
                     file: 'button', color: 'button'};
      return types[e.type] || 'textbox';
    }
    return 'generic';
  };

  const editable = (e, r) => ['textbox', 'searchbox', 'terminal'].includes(r) && !e.readOnly;

  // Never what the user typed: the name must not change while typing, and may be a password.
  const name = e => {
    const root = e.getRootNode();
    const labelledBy = (e.getAttribute('aria-labelledby') || '').split(/\s+/)
      .map(id => id && root.getElementById?.(id)?.textContent).filter(Boolean).join(' ');
    const isField = ['input', 'textarea', 'select'].includes(tag(e)) || e.isContentEditable;
    const buttonValue = tag(e) === 'input' && ['button', 'submit', 'reset'].includes(e.type)
      ? e.value || (e.type === 'submit' ? 'Submit' : e.type === 'reset' ? 'Reset' : '') : '';
    return clean(labelledBy || e.getAttribute('aria-label') || (isField && e.labels?.[0]?.innerText)
      || buttonValue || (!isField && e.innerText) || e.getAttribute('alt') || e.getAttribute('placeholder')
      || e.getAttribute('title') || (!isField && e.querySelector('img[alt]')?.alt)
      || (!isField && e.querySelector('svg title')?.textContent) || (isField && e.getAttribute('name')));
  };

  const path = e => {
    const parts = [];
    for (let p = parent(e); p && parts.length < 8; p = parent(p)) parts.push(tag(p) + (p.id ? '#' + p.id : ''));
    return parts.reverse().join('>');
  };

  // Viewport of the document an element lives in, in top-level coordinates.
  const frameBox = e => {
    let x = 0, y = 0, box = [0, 0, innerWidth, innerHeight];
    const frames = [];
    for (let w = e.ownerDocument.defaultView; w && w.frameElement; w = w.parent) frames.unshift(w.frameElement);
    for (const f of frames) {
      const r = f.getBoundingClientRect();
      x += r.x + f.clientLeft;
      y += r.y + f.clientTop;
      box = [Math.max(box[0], x), Math.max(box[1], y),
             Math.min(box[2], x + f.clientWidth), Math.min(box[3], y + f.clientHeight)];
    }
    return {x, y, box};
  };

  const deepHit = (x, y) => {
    let hit = document.elementFromPoint(x, y), ox = 0, oy = 0;
    while (hit) {
      let inner = null;
      if (hit.shadowRoot) inner = hit.shadowRoot.elementFromPoint(x - ox, y - oy);
      else if (hit.contentDocument) {
        const r = hit.getBoundingClientRect();
        ox += r.x + hit.clientLeft;
        oy += r.y + hit.clientTop;
        inner = hit.contentDocument.elementFromPoint(x - ox, y - oy);
      }
      if (!inner || inner === hit) break;
      hit = inner;
    }
    return hit;
  };

  const within = (hit, e) => {
    for (let n = hit; n; n = parent(n)) {
      if (n === e || (n.localName === 'label' && n.control === e)) return true;
    }
    return false;
  };

  // The visible part of the element, and whether a click in its middle would reach it.
  const state = e => {
    if (!e || !e.isConnected) return {status: 'gone'};
    const r = e.getBoundingClientRect(), style = e.ownerDocument.defaultView.getComputedStyle(e);
    if (!r.width || !r.height || style.visibility !== 'visible' || style.opacity === '0') return {status: 'gone'};
    const {x, y, box} = frameBox(e);
    const left = Math.max(r.x + x, box[0]), top = Math.max(r.y + y, box[1]);
    const right = Math.min(r.right + x, box[2]), bottom = Math.min(r.bottom + y, box[3]);
    if (right - left < 1 || bottom - top < 1) return {status: 'gone'};
    const rect = [left, top, right - left, bottom - top];
    if (e.matches(':disabled') || e.closest('[aria-disabled=true],[inert]')) return {status: 'disabled', rect};
    if (!within(deepHit((left + right) / 2, (top + bottom) / 2), e)) return {status: 'covered', rect};
    return {status: 'same', rect};
  };

  const number = e => {
    let n = numbers.get(e);
    if (!n) {
      numbers.set(e, n = ++last);
      nodes.set(n, new WeakRef(e));
    }
    return n;
  };

  const describe = (e, s) => {
    const r = role(e);
    return {n: number(e), role: r, name: name(e), path: path(e), editable: editable(e, r), ...s};
  };

  const all = (root, out) => {
    for (const e of root.querySelectorAll('*')) {
      if (e.matches(SELECTOR)) out.push(e);
      if (e.shadowRoot) all(e.shadowRoot, out);
      if (e.contentDocument) all(e.contentDocument, out);
    }
    return out;
  };

  const view = () => ({doc, title: document.title, inner: [innerWidth, innerHeight], dpr: devicePixelRatio,
                       visible: document.visibilityState === 'visible'});

  let cover = null;
  globalThis.dp = {
    view,
    pattern(colours, grid) {
      this.clearPattern();
      // own tag names and reset, explicit styles: the page's style sheet must not reshape the cells
      const box = (tagName, style) => {
        const e = document.createElement(tagName);
        e.style.cssText = ['all:initial', 'display:block', ...style].join(' !important;') + ' !important';
        return e;
      };
      cover = box('dp-cover', ['position:fixed', 'left:0', 'top:0', 'width:100vw', 'height:100vh',
                               'z-index:2147483647', 'pointer-events:none']);
      colours.forEach((colour, i) => cover.append(box('dp-cell', [
        'position:absolute', `left:${(i % grid) * 100 / grid}%`, `top:${Math.floor(i / grid) * 100 / grid}%`,
        `width:${100 / grid}%`, `height:${100 / grid}%`, `background:${colour}`])));
      document.documentElement.append(cover);
      return view();
    },
    clearPattern() {
      cover?.remove();
      cover = null;
      return view();
    },
    list() {
      const elements = [];
      for (const e of all(document, [])) {
        const s = state(e);
        if (s.status === 'gone') continue;
        elements.push(describe(e, s));
        if (elements.length >= MAX_ELEMENTS) break;
      }
      return {...view(), elements};
    },
    locate(n) {
      const e = nodes.get(n)?.deref(), s = state(e);
      return {...view(), element: s.status === 'gone' ? s : describe(e, s)};
    },
    // What the keyboard goes to. null means unknown (page not focused, cross-origin frame, nothing).
    focused() {
      if (!document.hasFocus()) return {...view(), element: null};
      let e = document.activeElement;
      for (;;) {
        if (e?.shadowRoot?.activeElement) e = e.shadowRoot.activeElement;
        else if (e && (e.localName === 'iframe' || e.localName === 'frame')) e = e.contentDocument?.activeElement;
        else break;
      }
      if (!e || e === e.ownerDocument.body || e === e.ownerDocument.documentElement) return {...view(), element: null};
      const s = state(e);
      return {...view(), element: describe(e, {status: s.status, rect: s.rect || [0, 0, 0, 0]})};
    },
  };
})();
