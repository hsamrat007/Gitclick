"""The page script that lists the visible, clickable elements of a page with their boxes (used by the recorders)."""

ELEMENTS_JS = r"""
() => {
  const out = [];
  const sel = 'a[href], button, [role=tab], [role=button], [role=link], summary, input:not([type=hidden]), select, [role=menuitem]';
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom <= 0 || r.right <= 0 || r.top >= innerHeight || r.left >= innerWidth) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || +cs.opacity === 0) continue;
    const cx = Math.min(Math.max(r.left + r.width / 2, 0), innerWidth - 1), cy = Math.min(Math.max(r.top + r.height / 2, 0), innerHeight - 1);
    const top = document.elementFromPoint(cx, cy);
    if (!top || !(el === top || el.contains(top) || top.contains(el))) continue;   // covered by something else
    const text = (el.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 80);
    const label = (el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder') || '').trim().slice(0, 80);
    out.push({tag: el.tagName.toLowerCase(), role: el.getAttribute('role') || '', text, label,
              href: el.getAttribute('href') || '', box: [r.left, r.top, r.right, r.bottom].map(v => Math.round(v))});
  }
  return out;
}
"""
