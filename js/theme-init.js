(() => {
  'use strict';
  let saved = null;
  try {
    saved = localStorage.getItem('theme');
  } catch (_) {}
  const prefersDark = typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches;
  const theme = saved === 'dark' || saved === 'light' ? saved : (prefersDark ? 'dark' : 'light');
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    const color = theme === 'dark' ? meta.dataset.dark : meta.dataset.light;
    if (color) meta.setAttribute('content', color);
  }
})();
