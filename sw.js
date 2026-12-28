---
layout: null
sitemap: false
---
{%- assign build_ver = site.time | date: '%s' -%}
const CACHE_NAME = 'charlestar-{{ build_ver }}';
const MAX_CACHE_ENTRIES = 80;
const OFFLINE_URL = {{ '/offline.html' | relative_url | jsonify }};
const SEARCH_PATH = {{ '/search.json' | relative_url | jsonify }};
const PRECACHE_URLS = [
  {{ '/' | relative_url | jsonify }},
  OFFLINE_URL,
  {{ '/css/main.css?v=' | append: build_ver | relative_url | jsonify }},
  {{ '/assets/katex/katex.min.css?v=' | append: build_ver | relative_url | jsonify }},
  {{ '/js/theme-init.js?v=' | append: build_ver | relative_url | jsonify }},
  {{ '/js/main.js?v=' | append: build_ver | relative_url | jsonify }},
  {{ '/img/favicon.svg' | relative_url | jsonify }},
  {{ '/pwa/manifest.json' | relative_url | jsonify }}
];
const PRECACHE_SET = new Set(PRECACHE_URLS.map(path => new URL(path, self.location.origin).href));

async function trimCache(cache) {
  const keys = await cache.keys();
  if (keys.length <= MAX_CACHE_ENTRIES) return;
  const removable = keys.filter(req => !PRECACHE_SET.has(req.url));
  const excess = keys.length - MAX_CACHE_ENTRIES;
  await Promise.all(removable.slice(0, excess).map(req => cache.delete(req)));
}

async function putInCache(request, response) {
  const cache = await caches.open(CACHE_NAME);
  await cache.put(request, response);
  await trimCache(cache);
}

self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(key => key !== CACHE_NAME).map(key => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.mode === 'navigate') {
    event.respondWith(
      fetch(request)
        .then(response => {
          if (response.ok && response.type === 'basic') {
            const copy = response.clone();
            event.waitUntil(putInCache(request, copy).catch(() => {}));
          }
          return response;
        })
        .catch(async () => (await caches.match(request)) || (await caches.match(OFFLINE_URL)) || Response.error())
    );
    return;
  }

  const isStaticAsset =
    ['style', 'script', 'image', 'font', 'manifest'].includes(request.destination) ||
    url.pathname === SEARCH_PATH;

  if (isStaticAsset) {
    event.respondWith(
      caches.match(request).then(cached => {
        const network = fetch(request).then(response => {
          if (response.ok && response.type === 'basic') {
            const copy = response.clone();
            event.waitUntil(putInCache(request, copy).catch(() => {}));
          }
          return response;
        });

        if (cached) {
          event.waitUntil(network.catch(() => {}));
          return cached;
        }
        return network.catch(() => Response.error());
      })
    );
  }
});
