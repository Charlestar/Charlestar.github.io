import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import vm from 'node:vm';

const root = path.resolve(process.argv[2] || '_site');
const failures = [];

if (!fs.existsSync(root)) {
  console.error(`Build output not found: ${root}`);
  process.exit(1);
}

const walk = directory => fs.readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
  const fullPath = path.join(directory, entry.name);
  return entry.isDirectory() ? walk(fullPath) : [fullPath];
});

const files = walk(root);
const htmlFiles = files.filter(file => file.endsWith('.html'));
const sourceFiles = files.filter(file => /\.(?:html|css|js|xml|xsl|json)$/i.test(file));

for (const file of files) {
  if (fs.statSync(file).size === 0) failures.push(`Empty file: ${path.relative(root, file)}`);
}

// Pre-index all element IDs per HTML file for internal #anchor verification
const idsByFile = new Map();
const htmlContentByFile = new Map();
const referencedAssets = new Set();

for (const file of htmlFiles) {
  const html = fs.readFileSync(file, 'utf8');
  htmlContentByFile.set(file, html);
  const ids = new Set();
  for (const match of html.matchAll(/\bid=(?:"([^"]+)"|'([^']+)')/gi)) {
    const idVal = match[1] || match[2];
    if (idVal) ids.add(idVal);
  }
  idsByFile.set(file, ids);
}

for (const file of htmlFiles) {
  const rel = path.relative(root, file);
  const html = htmlContentByFile.get(file);

  // 1. Single <main> landmark check
  const mainCount = (html.match(/<main\b/gi) || []).length;
  if (mainCount !== 1) {
    failures.push(`Expected exactly 1 <main> element in ${rel}, found ${mainCount}`);
  }

  // 2. Zero inline event handlers (strict CSP)
  const strippedScripts = html.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, '');
  for (const match of strippedScripts.matchAll(/<[a-z][^>]*\s(on[a-z]+)\s*=/gi)) {
    failures.push(`Inline event handler "${match[1]}" in ${rel} violates strict CSP`);
  }

  // 3. Internal href/src target & #anchor resolution
  const attributePattern = /\b(?:href|src)=(?:"([^"]+)"|'([^']+)')/gi;
  for (const match of strippedScripts.matchAll(attributePattern)) {
    const raw = match[1] || match[2];
    if (!raw || /^(?:[a-z]+:|\/\/)/i.test(raw)) continue;

    if (raw.startsWith('#')) {
      const rawHash = raw.slice(1);
      if (!rawHash) continue;
      let decodedHash = rawHash;
      try { decodedHash = decodeURIComponent(rawHash); } catch {}
      const ids = idsByFile.get(file);
      if (!ids.has(decodedHash) && !ids.has(rawHash)) {
        failures.push(`Broken same-page anchor ${raw} in ${rel}`);
      }
      continue;
    }

    const [pathAndQuery, rawHash = ''] = raw.split('#', 2);
    let pathname = pathAndQuery.split('?', 1)[0];
    try { pathname = decodeURIComponent(pathname); } catch {}
    if (!pathname) continue;

    let target = pathname.startsWith('/')
      ? path.join(root, pathname.slice(1))
      : path.resolve(path.dirname(file), pathname);

    if (pathname.endsWith('/') || (fs.existsSync(target) && fs.statSync(target).isDirectory())) {
      target = path.join(target, 'index.html');
    }

    if (!fs.existsSync(target)) {
      failures.push(`Missing ${raw} referenced by ${rel}`);
      continue;
    }

    referencedAssets.add(path.resolve(target));

    if (rawHash && target.endsWith('.html')) {
      let decodedHash = rawHash;
      try { decodedHash = decodeURIComponent(rawHash); } catch {}
      const targetIds = idsByFile.get(path.resolve(target));
      if (targetIds && !targetIds.has(decodedHash) && !targetIds.has(rawHash)) {
        failures.push(`Broken cross-page anchor ${raw} in ${rel} (target ${path.relative(root, target)})`);
      }
    }
  }

  // 4. JSON-LD & embedded JSON parsing
  const jsonLdPattern = /<script\b[^>]*type=["']application\/ld\+json["'][^>]*>([\s\S]*?)<\/script>/gi;
  for (const match of html.matchAll(jsonLdPattern)) {
    try { JSON.parse(match[1]); }
    catch (error) { failures.push(`Invalid JSON-LD in ${rel}: ${error.message}`); }
  }

  const embeddedJsonPattern = /<script\b[^>]*type=["']application\/json["'][^>]*>([\s\S]*?)<\/script>/gi;
  for (const match of html.matchAll(embeddedJsonPattern)) {
    try { JSON.parse(match[1]); }
    catch (error) { failures.push(`Invalid embedded JSON in ${rel}: ${error.message}`); }
  }

  // 5. Post-prerender math gate: zero .katex-error and zero raw delimiters in prose
  if (html.includes('katex-error')) {
    failures.push(`KaTeX error element found in ${rel}`);
  }
  if (html.includes('katex.min.css')) {
    const proseOnly = html
      .replace(/<(script|style|pre|code|textarea|annotation|math)\b[^>]*>[\s\S]*?<\/\1>/gi, '')
      .replace(/<[^>]+>/g, '');
    if (/\\\(|\\\[|\$\$/.test(proseOnly)) {
      failures.push(`Unrendered math delimiter left in built prose of ${rel}`);
    }
  }
}

// 6. Orphan static image check under _site/assets/images/
const assetsImagesDir = path.join(root, 'assets', 'images');
if (fs.existsSync(assetsImagesDir)) {
  for (const assetFile of walk(assetsImagesDir)) {
    if (!referencedAssets.has(path.resolve(assetFile))) {
      failures.push(`Orphan unreferenced static image: ${path.relative(root, assetFile)}`);
    }
  }
}

// 7. Sitemap & error-page noindex hygiene
const sitemapPath = path.join(root, 'sitemap.xml');
if (fs.existsSync(sitemapPath)) {
  const sitemap = fs.readFileSync(sitemapPath, 'utf8');
  if (/\/offline\.html\b|\/404\.html\b|\/page\d+\//.test(sitemap)) {
    failures.push('sitemap.xml contains excluded URL (offline.html, 404.html, or paginated /pageN/)');
  }
} else {
  failures.push('Missing sitemap.xml');
}

for (const noindexFile of ['404.html', 'offline.html']) {
  const full = path.join(root, noindexFile);
  if (!fs.existsSync(full)) {
    failures.push(`Missing ${noindexFile}`);
  } else {
    const content = fs.readFileSync(full, 'utf8');
    if (!/<meta\s+name=["']robots["']\s+content=["']noindex,\s*nofollow["']/i.test(content)) {
      failures.push(`${noindexFile} is missing noindex, nofollow robots meta tag`);
    }
  }
}

// 8. Standalone search.json validity & clean LaTeX-free excerpts
const searchJsonPath = path.join(root, 'search.json');
if (!fs.existsSync(searchJsonPath)) {
  failures.push('Missing search.json');
} else {
  try {
    const searchIndex = JSON.parse(fs.readFileSync(searchJsonPath, 'utf8'));
    if (!Array.isArray(searchIndex) || searchIndex.length === 0) {
      failures.push('search.json must be a non-empty array');
    } else {
      const dirtyExcerpt = searchIndex.find(item => /\\\(|\\\[|\$\$/.test(item.excerpt || ''));
      if (dirtyExcerpt) {
        failures.push(`search.json excerpt contains raw math delimiters: ${dirtyExcerpt.title}`);
      }
    }
  } catch (err) {
    failures.push(`Invalid search.json: ${err.message}`);
  }
}

// 9. Service Worker syntax & PWA manifest validation
const swPath = path.join(root, 'sw.js');
if (!fs.existsSync(swPath)) {
  failures.push('Missing sw.js');
} else {
  try {
    new vm.Script(fs.readFileSync(swPath, 'utf8'), { filename: 'sw.js' });
  } catch (err) {
    failures.push(`Syntax error in generated sw.js: ${err.message}`);
  }
}

try {
  const manifest = JSON.parse(fs.readFileSync(path.join(root, 'pwa', 'manifest.json'), 'utf8'));
  for (const icon of manifest.icons || []) {
    const iconPath = path.join(root, icon.src.replace(/^\//, ''));
    if (!fs.existsSync(iconPath)) {
      failures.push(`Missing PWA manifest icon: ${icon.src}`);
    }
  }
} catch (err) {
  failures.push(`Invalid pwa/manifest.json: ${err.message}`);
}

// 10. Forbidden legacy template markers
const forbidden = /qiubaiying|hux[ -]?blog|jquery|bootstrap|gruntfile|gitcafe/i;
for (const file of sourceFiles) {
  const content = fs.readFileSync(file, 'utf8');
  if (forbidden.test(content)) failures.push(`Legacy template marker in ${path.relative(root, file)}`);
}

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}

console.log(`Validated ${htmlFiles.length} HTML pages, anchors, landmarks, assets, math output, search.json, sw.js, and ${files.length} generated files.`);
