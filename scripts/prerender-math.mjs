import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import katex from 'katex';

const siteRoot = path.resolve(process.argv[2] || '_site');
const katexDist = path.resolve('node_modules/katex/dist');

if (!fs.existsSync(siteRoot)) {
  console.error(`Build output not found: ${siteRoot}`);
  process.exit(1);
}
if (!fs.existsSync(katexDist)) {
  console.error(`KaTeX dist not found at ${katexDist}. Run "npm ci" first.`);
  process.exit(1);
}

// 1. Copy WOFF2-only KaTeX CSS (with font-display: swap) and WOFF2 fonts into _site/assets/katex/
const katexOutDir = path.join(siteRoot, 'assets', 'katex');
const fontsOutDir = path.join(katexOutDir, 'fonts');
fs.mkdirSync(fontsOutDir, { recursive: true });

const cssSourcePath = fs.existsSync(path.join(katexDist, 'katex-swap.min.css'))
  ? path.join(katexDist, 'katex-swap.min.css')
  : path.join(katexDist, 'katex.min.css');

// Strip legacy .woff and .ttf @font-face sources; modern browsers all support WOFF2
const rawCss = fs.readFileSync(cssSourcePath, 'utf8');
const woff2OnlyCss = rawCss
  .replace(/,url\(fonts\/[^)]+\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\)/g, '')
  .replace(/url\(fonts\/[^)]+\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\),/g, '');
if (/\.(?:woff|ttf)\)/.test(woff2OnlyCss)) {
  console.error('Failed to strip legacy .woff/.ttf font references from KaTeX CSS');
  process.exit(1);
}
fs.writeFileSync(path.join(katexOutDir, 'katex.min.css'), woff2OnlyCss, 'utf8');

const fontFiles = fs.readdirSync(path.join(katexDist, 'fonts')).filter(f => f.endsWith('.woff2'));
for (const fontFile of fontFiles) {
  fs.copyFileSync(path.join(katexDist, 'fonts', fontFile), path.join(fontsOutDir, fontFile));
}

// 2. HTML entity decoder for Kramdown-escaped TeX inside \(...\) and \[...\]
const NAMED_ENTITIES = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' '
};

function decodeHtmlEntities(str) {
  return str.replace(/&(?:#(\d+)|#x([0-9a-fA-F]+)|([a-zA-Z]+));/g, (match, dec, hex, named) => {
    if (dec) return String.fromCodePoint(parseInt(dec, 10));
    if (hex) return String.fromCodePoint(parseInt(hex, 16));
    return NAMED_ENTITIES[named] ?? match;
  });
}

const SKIP_TAGS = new Set(['script', 'style', 'pre', 'code', 'textarea', 'kbd', 'samp', 'svg', 'math']);

// Tokenize HTML into tags/comments vs text nodes and render \(...\) and \[...\] only in active prose text
function prerenderHtml(html, relPath) {
  const skipStack = [];
  let inlineCount = 0;
  let displayCount = 0;

  const tokenRegex = /<!--[\s\S]*?-->|<\/?([a-zA-Z][a-zA-Z0-9:-]*)\b[^>]*>|[^<]+/g;
  const output = html.replace(tokenRegex, (token, tagName) => {
    if (token.startsWith('<!--')) return token;

    if (token.startsWith('<')) {
      const lower = tagName ? tagName.toLowerCase() : '';
      if (SKIP_TAGS.has(lower)) {
        if (token.startsWith('</')) {
          const idx = skipStack.lastIndexOf(lower);
          if (idx !== -1) skipStack.splice(idx, 1);
        } else if (!token.endsWith('/>')) {
          skipStack.push(lower);
        }
      }
      return token;
    }

    if (skipStack.length > 0) return token;
    if (!token.includes('\\(') && !token.includes('\\[')) return token;

    return token.replace(/\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]/g, (match, inlineTex, displayTex) => {
      const displayMode = displayTex !== undefined;
      const rawTex = displayMode ? displayTex : inlineTex;
      const tex = decodeHtmlEntities(rawTex);
      try {
        const rendered = katex.renderToString(tex, {
          displayMode,
          throwOnError: true,
          strict: false,
          trust: false,
          output: 'htmlAndMathml'
        });
        if (displayMode) displayCount += 1;
        else inlineCount += 1;
        return rendered;
      } catch (err) {
        throw new Error(`KaTeX render failed in ${relPath} (${displayMode ? 'display' : 'inline'}): ${err.message}\nFormula: ${tex.slice(0, 200)}`);
      }
    });
  });

  return { html: output, inlineCount, displayCount };
}

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const full = path.join(dir, entry.name);
    return entry.isDirectory() ? walk(full) : [full];
  });
}

const htmlFiles = walk(siteRoot).filter(file => file.endsWith('.html'));
let totalInline = 0;
let totalDisplay = 0;
let renderedPages = 0;

for (const file of htmlFiles) {
  const relPath = path.relative(siteRoot, file);
  const original = fs.readFileSync(file, 'utf8');
  if (!original.includes('katex.min.css')) continue;

  const { html, inlineCount, displayCount } = prerenderHtml(original, relPath);
  if (html.includes('katex-error')) {
    console.error(`KaTeX error span found in ${relPath}`);
    process.exit(1);
  }
  if (inlineCount + displayCount > 0) {
    fs.writeFileSync(file, html, 'utf8');
    renderedPages += 1;
    totalInline += inlineCount;
    totalDisplay += displayCount;
  }
}

console.log(
  `Pre-rendered ${totalInline} inline + ${totalDisplay} display formulas (${totalInline + totalDisplay} total) across ${renderedPages} pages with KaTeX (${fontFiles.length} WOFF2 fonts copied).`
);
