(() => {
  'use strict';

  const currentScript = document.currentScript || document.querySelector('script[data-search-url]');
  const searchUrl = currentScript?.dataset.searchUrl || '/search.json';
  const swUrl = currentScript?.dataset.sw || '';

  const root = document.documentElement;
  const header = document.querySelector('[data-site-header]');
  const nav = document.getElementById('site-nav');
  const navToggle = document.querySelector('.nav-toggle');
  const navToggleLabel = document.querySelector('[data-nav-toggle-label]');
  const themeToggle = document.querySelector('.theme-toggle');
  const themeColorMeta = document.querySelector('meta[name="theme-color"]');
  const backToTop = document.querySelector('[data-back-to-top]');

  const readStorage = key => {
    try {
      return localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  };

  const writeStorage = (key, value) => {
    try {
      localStorage.setItem(key, value);
    } catch (_) {}
  };

  const copyText = async text => {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return;
    }
    throw new Error('Clipboard API unavailable');
  };

  // Theme & Giscus synchronization
  const colorPreference = matchMedia('(prefers-color-scheme: dark)');
  let lastSyncedGiscusTheme = null;

  const getGiscusTheme = theme => (theme === 'dark' ? 'dark' : 'light');

  const syncGiscusTheme = (theme, force = false) => {
    const desired = getGiscusTheme(theme);
    const frame = document.querySelector('iframe.giscus-frame');
    if (!frame?.contentWindow) return;
    if (!force && lastSyncedGiscusTheme === desired) return;
    lastSyncedGiscusTheme = desired;
    frame.contentWindow.postMessage(
      { giscus: { setConfig: { theme: desired } } },
      'https://giscus.app'
    );
  };

  const setTheme = (theme, persist = true) => {
    const resolved = theme === 'dark' ? 'dark' : 'light';
    root.dataset.theme = resolved;
    if (persist) writeStorage('theme', resolved);

    if (themeToggle) {
      const isDark = resolved === 'dark';
      themeToggle.setAttribute('aria-pressed', String(isDark));
      const label = isDark ? '切换为浅色主题' : '切换为深色主题';
      themeToggle.setAttribute('aria-label', label);
      themeToggle.setAttribute('title', label);
    }
    const icon = document.querySelector('.theme-icon');
    if (icon) icon.textContent = resolved === 'dark' ? '☀' : '◐';

    if (themeColorMeta) {
      const color = resolved === 'dark' ? themeColorMeta.dataset.dark : themeColorMeta.dataset.light;
      if (color) themeColorMeta.setAttribute('content', color);
    }

    syncGiscusTheme(resolved);
  };

  const initialTheme =
    root.dataset.theme === 'dark' || root.dataset.theme === 'light'
      ? root.dataset.theme
      : (colorPreference.matches ? 'dark' : 'light');
  setTheme(initialTheme, false);

  themeToggle?.addEventListener('click', () => {
    setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark', true);
  });

  colorPreference.addEventListener?.('change', event => {
    if (!readStorage('theme')) {
      setTheme(event.matches ? 'dark' : 'light', false);
    }
  });

  // Lazy-mount Giscus with exact active theme and deduplicated handshake
  const giscusHost = document.querySelector('[data-giscus]');
  if (giscusHost) {
    let giscusLoaded = false;
    const mountGiscus = () => {
      if (giscusLoaded) return;
      giscusLoaded = true;
      const script = document.createElement('script');
      script.src = 'https://giscus.app/client.js';
      script.async = true;
      script.crossOrigin = 'anonymous';
      const activeTheme = getGiscusTheme(root.dataset.theme);
      lastSyncedGiscusTheme = activeTheme;

      const attrs = [
        ['repo', giscusHost.dataset.repo],
        ['repo-id', giscusHost.dataset.repoId],
        ['category', giscusHost.dataset.category],
        ['category-id', giscusHost.dataset.categoryId],
        ['mapping', giscusHost.dataset.mapping],
        ['strict', giscusHost.dataset.strict],
        ['reactions-enabled', giscusHost.dataset.reactionsEnabled],
        ['emit-metadata', giscusHost.dataset.emitMetadata],
        ['input-position', giscusHost.dataset.inputPosition],
        ['lang', giscusHost.dataset.lang],
        ['loading', giscusHost.dataset.loading],
        ['theme', activeTheme]
      ];
      attrs.forEach(([key, value]) => {
        if (value !== undefined && value !== '') script.setAttribute(`data-${key}`, value);
      });
      giscusHost.append(script);
    };

    window.addEventListener('message', event => {
      if (event.origin !== 'https://giscus.app') return;
      if (!event.data || typeof event.data !== 'object' || !('giscus' in event.data)) return;
      syncGiscusTheme(root.dataset.theme);
    });

    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
          observer.disconnect();
          mountGiscus();
        }
      }, { rootMargin: '400px 0px' });
      observer.observe(giscusHost);
    } else {
      mountGiscus();
    }
  }

  // Mobile navigation
  const setNavOpen = open => {
    nav?.classList.toggle('is-open', open);
    navToggle?.setAttribute('aria-expanded', String(open));
    if (navToggleLabel) navToggleLabel.textContent = open ? '关闭导航' : '打开导航';
  };

  navToggle?.addEventListener('click', () => {
    setNavOpen(navToggle.getAttribute('aria-expanded') !== 'true');
  });

  document.addEventListener('click', event => {
    if (!nav?.classList.contains('is-open')) return;
    if (!event.target.closest('.nav-shell')) setNavOpen(false);
  });

  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && nav?.classList.contains('is-open')) {
      setNavOpen(false);
      navToggle?.focus();
    }
  });

  // Offline reload button (replaces inline onclick for CSP)
  document.querySelector('[data-reload]')?.addEventListener('click', () => location.reload());

  // Platform-aware search shortcut label
  const isApple = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent);
  document.querySelectorAll('[data-shortcut-kbd]').forEach(kbd => {
    kbd.textContent = isApple ? '⌘K' : 'Ctrl K';
  });

  // Back to top
  backToTop?.addEventListener('click', () => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  // Article enhancements: tables fallback, code block header, TOC, heading anchors, lightbox
  const article = document.querySelector('[data-article-body]');
  const progress = document.querySelector('.reading-progress');
  const tocSticky = document.querySelector('.toc-sticky');
  let headings = [];
  let tocLinks = [];
  let activeHeadingId = '';

  const LANGUAGE_LABELS = {
    bash: 'Shell',
    c: 'C',
    cmake: 'CMake',
    cpp: 'C++',
    css: 'CSS',
    cuda: 'CUDA',
    diff: 'Diff',
    dockerfile: 'Dockerfile',
    go: 'Go',
    html: 'HTML',
    ini: 'INI',
    java: 'Java',
    javascript: 'JavaScript',
    js: 'JavaScript',
    json: 'JSON',
    latex: 'LaTeX',
    markdown: 'Markdown',
    md: 'Markdown',
    plaintext: 'Text',
    py: 'Python',
    python: 'Python',
    rb: 'Ruby',
    ruby: 'Ruby',
    rust: 'Rust',
    scss: 'SCSS',
    sh: 'Shell',
    shell: 'Shell',
    sql: 'SQL',
    tex: 'TeX',
    text: 'Text',
    toml: 'TOML',
    ts: 'TypeScript',
    typescript: 'TypeScript',
    xml: 'XML',
    yaml: 'YAML',
    yml: 'YAML'
  };

  const detectLanguage = (pre, code) => {
    const sources = [
      code,
      pre,
      pre.closest('.highlighter-rouge'),
      pre.parentElement
    ].filter(Boolean);

    for (const el of sources) {
      for (const cls of el.classList) {
        if (cls.startsWith('language-')) {
          const raw = cls.slice('language-'.length).toLowerCase();
          if (raw) return LANGUAGE_LABELS[raw] || raw.toUpperCase();
        }
      }
    }
    return 'Code';
  };

  if (article) {
    // Fallback table wrapper (build-time plugin handles standard Markdown tables)
    article.querySelectorAll('table').forEach(table => {
      if (table.closest('.table-wrap')) return;
      const wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      wrap.tabIndex = 0;
      wrap.setAttribute('role', 'region');
      wrap.setAttribute('aria-label', '可横向滚动的数据表格');
      const cols = table.querySelector('tr')?.querySelectorAll('th, td').length || 0;
      if (cols >= 4) table.classList.add('table-wide');
      table.parentNode.insertBefore(wrap, table);
      wrap.append(table);
    });

    // Framed code blocks with non-overlapping top header
    article.querySelectorAll('pre').forEach(pre => {
      if (pre.closest('.code-block')) return;
      const code = pre.querySelector('code');
      if (!code) return;

      const container = pre.closest('.highlighter-rouge') || pre;
      const block = document.createElement('div');
      block.className = 'code-block';

      const codeHeader = document.createElement('div');
      codeHeader.className = 'code-header';

      const langLabel = document.createElement('span');
      langLabel.className = 'code-language';
      langLabel.textContent = detectLanguage(pre, code);

      const actions = document.createElement('div');
      actions.className = 'code-actions';

      const wrapBtn = document.createElement('button');
      wrapBtn.type = 'button';
      wrapBtn.className = 'code-btn code-wrap-btn';
      wrapBtn.textContent = '换行';
      wrapBtn.setAttribute('aria-pressed', 'false');
      wrapBtn.setAttribute('aria-label', '切换代码自动换行');
      wrapBtn.addEventListener('click', () => {
        const wrapped = block.classList.toggle('is-wrapped');
        wrapBtn.classList.toggle('is-active', wrapped);
        wrapBtn.setAttribute('aria-pressed', String(wrapped));
      });
      actions.append(wrapBtn);

      const lineCount = code.textContent.replace(/\n$/, '').split('\n').length;
      if (lineCount > 40) {
        const foldBtn = document.createElement('button');
        foldBtn.type = 'button';
        foldBtn.className = 'code-btn code-fold-btn';
        foldBtn.textContent = `收起 (${lineCount} 行)`;
        foldBtn.setAttribute('aria-expanded', 'true');
        foldBtn.addEventListener('click', () => {
          const folded = block.classList.toggle('is-folded');
          foldBtn.classList.toggle('is-active', folded);
          foldBtn.setAttribute('aria-expanded', String(!folded));
          foldBtn.textContent = folded ? `展开全部 (${lineCount} 行)` : `收起 (${lineCount} 行)`;
        });
        actions.append(foldBtn);
      }

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-btn code-copy';
      copyBtn.textContent = '复制';
      copyBtn.setAttribute('aria-label', '复制代码');

      const copyStatus = document.createElement('span');
      copyStatus.className = 'sr-only';
      copyStatus.setAttribute('aria-live', 'polite');

      let copyTimer = null;
      copyBtn.addEventListener('click', async () => {
        clearTimeout(copyTimer);
        try {
          await copyText(code.innerText);
          copyBtn.textContent = '已复制';
          copyBtn.classList.add('is-copied');
          copyStatus.textContent = '代码已复制到剪贴板';
        } catch (_) {
          copyBtn.textContent = '复制失败';
          copyBtn.classList.remove('is-copied');
          copyStatus.textContent = '复制失败，请手动选择复制';
        }
        copyTimer = setTimeout(() => {
          copyBtn.textContent = '复制';
          copyBtn.classList.remove('is-copied');
          copyStatus.textContent = '';
        }, 1800);
      });

      actions.append(copyBtn, copyStatus);
      codeHeader.append(langLabel, actions);

      container.parentNode.insertBefore(block, container);
      block.append(codeHeader, container);
    });

    // TOC construction (before adding heading # anchor buttons so TOC text stays clean)
    headings = [...article.querySelectorAll('h2, h3')];
    const tocTargets = document.querySelectorAll('[data-toc], [data-toc-mobile]');

    headings.forEach((heading, index) => {
      if (!heading.id) heading.id = `section-${index + 1}`;
    });

    if (headings.length && tocTargets.length) {
      const mobileTocDetails = document.querySelector('.mobile-toc');
      tocTargets.forEach(target => {
        const isMobile = target.hasAttribute('data-toc-mobile');
        headings.forEach(heading => {
          const link = document.createElement('a');
          link.href = `#${heading.id}`;
          link.dataset.target = heading.id;
          link.textContent = heading.textContent.trim();
          link.className = `toc-level-${heading.tagName.slice(1)}`;
          if (isMobile && mobileTocDetails) {
            link.addEventListener('click', () => {
              mobileTocDetails.open = false;
            });
          }
          target.append(link);
        });
      });
      tocLinks = [...document.querySelectorAll('[data-toc] a, [data-toc-mobile] a')];
    }

    // Heading anchor link copy buttons
    headings.forEach(heading => {
      const anchorBtn = document.createElement('button');
      anchorBtn.type = 'button';
      anchorBtn.className = 'heading-anchor';
      anchorBtn.textContent = '#';
      anchorBtn.setAttribute('aria-label', `复制「${heading.textContent.trim()}」章节链接`);
      let anchorTimer = null;
      anchorBtn.addEventListener('click', async () => {
        clearTimeout(anchorTimer);
        const targetUrl = `${location.origin}${location.pathname}#${encodeURIComponent(heading.id)}`;
        try {
          await copyText(targetUrl);
          anchorBtn.textContent = '✓';
          anchorBtn.classList.add('is-copied');
        } catch (_) {
          location.hash = heading.id;
        }
        anchorTimer = setTimeout(() => {
          anchorBtn.textContent = '#';
          anchorBtn.classList.remove('is-copied');
        }, 1600);
      });
      heading.append(anchorBtn);
    });

    // Native <dialog> image lightbox
    const lightbox = document.getElementById('image-lightbox');
    const lightboxImg = document.getElementById('lightbox-img');
    const lightboxCaption = document.getElementById('lightbox-caption');
    const lightboxClose = document.querySelector('[data-close-lightbox]');
    if (lightbox && lightboxImg && typeof lightbox.showModal === 'function') {
      article.querySelectorAll('img').forEach(img => {
        img.addEventListener('click', () => {
          lightboxImg.src = img.currentSrc || img.src;
          lightboxImg.alt = img.alt || '';
          if (lightboxCaption) lightboxCaption.textContent = img.alt || '';
          lightbox.showModal();
        });
      });
      lightboxClose?.addEventListener('click', () => lightbox.close());
      lightbox.addEventListener('click', event => {
        if (event.target === lightbox) lightbox.close();
      });
    }
  }

  // Unified rAF-throttled scroll tracking (header shadow, reading progress, back-to-top, TOC ScrollSpy)
  let articleStart = 0;
  let articleDistance = 1;
  const measureArticle = () => {
    if (!article) return;
    articleStart = article.offsetTop;
    articleDistance = Math.max(article.offsetHeight - innerHeight, 1);
  };
  measureArticle();

  const updateActiveToc = () => {
    if (!headings.length || !tocLinks.length) return;
    let currentId = headings[0].id;
    const atBottom = scrollY + innerHeight >= document.documentElement.scrollHeight - 4;
    if (atBottom) {
      currentId = headings[headings.length - 1].id;
    } else {
      for (const heading of headings) {
        if (heading.getBoundingClientRect().top <= 112) {
          currentId = heading.id;
        } else {
          break;
        }
      }
    }

    if (currentId === activeHeadingId) return;
    activeHeadingId = currentId;

    let activeDesktopLink = null;
    tocLinks.forEach(link => {
      const match = link.dataset.target === currentId;
      link.classList.toggle('is-active', match);
      if (match) {
        link.setAttribute('aria-current', 'location');
        if (link.closest('[data-toc]')) activeDesktopLink = link;
      } else {
        link.removeAttribute('aria-current');
      }
    });

    if (activeDesktopLink && tocSticky) {
      const linkTop = activeDesktopLink.offsetTop;
      const linkBottom = linkTop + activeDesktopLink.offsetHeight;
      const viewTop = tocSticky.scrollTop;
      const viewBottom = viewTop + tocSticky.clientHeight;
      if (linkTop < viewTop + 24 || linkBottom > viewBottom - 24) {
        tocSticky.scrollTo({
          top: Math.max(0, linkTop - tocSticky.clientHeight * 0.35),
          behavior: 'smooth'
        });
      }
    }
  };

  let scrollTicking = false;
  const runScrollFrame = () => {
    scrollTicking = false;
    header?.classList.toggle('is-scrolled', scrollY > 12);
    if (backToTop) backToTop.hidden = scrollY < 500;
    if (article && progress) {
      const ratio = Math.min(1, Math.max(0, (scrollY - articleStart + 80) / articleDistance));
      progress.style.transform = `scaleX(${ratio})`;
    }
    updateActiveToc();
  };

  const requestScrollFrame = () => {
    if (scrollTicking) return;
    scrollTicking = true;
    requestAnimationFrame(runScrollFrame);
  };

  addEventListener('scroll', requestScrollFrame, { passive: true });
  addEventListener('resize', () => {
    measureArticle();
    requestScrollFrame();
  }, { passive: true });
  addEventListener('load', () => {
    measureArticle();
    requestScrollFrame();
  });
  runScrollFrame();

  // Copy page link button (with timer debounce & error auto-reset)
  const copyLink = document.querySelector('[data-copy-link]');
  const copyLinkStatus = document.querySelector('[data-copy-link-status]');
  if (copyLink) {
    let linkTimer = null;
    copyLink.addEventListener('click', async () => {
      clearTimeout(linkTimer);
      try {
        await copyText(location.href);
        copyLink.textContent = '链接已复制';
        if (copyLinkStatus) copyLinkStatus.textContent = '文章链接已复制到剪贴板';
      } catch (_) {
        copyLink.textContent = '请复制地址栏链接';
        if (copyLinkStatus) copyLinkStatus.textContent = '无法自动复制，请手动复制地址栏链接';
      }
      linkTimer = setTimeout(() => {
        copyLink.textContent = '复制链接';
        if (copyLinkStatus) copyLinkStatus.textContent = '';
      }, 1800);
    });
  }

  // Lazy-loaded global search index + reusable combobox widget
  let searchIndexPromise = null;
  let searchPostsCache = null;

  const normalizeText = value => String(value || '').toLocaleLowerCase('zh-CN').replace(/\s+/g, ' ').trim();

  const loadSearchIndex = async () => {
    if (searchPostsCache) return searchPostsCache;
    if (!searchIndexPromise) {
      searchIndexPromise = fetch(searchUrl)
        .then(res => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.json();
        })
        .then(raw => {
          searchPostsCache = raw.map(post => ({
            ...post,
            _title: normalizeText(post.title),
            _subtitle: normalizeText(post.subtitle),
            _series: normalizeText(post.series),
            _tags: normalizeText((post.tags || []).join(' ')),
            _excerpt: normalizeText(post.excerpt)
          }));
          return searchPostsCache;
        })
        .catch(err => {
          searchIndexPromise = null;
          throw err;
        });
    }
    return searchIndexPromise;
  };

  const queryPosts = (posts, rawQuery, limit = 10) => {
    const query = normalizeText(rawQuery);
    if (!query) return [];
    const tokens = query.split(' ').filter(Boolean);
    if (!tokens.length) return [];

    const scored = [];
    for (const post of posts) {
      let score = 0;
      let allMatched = true;
      for (const token of tokens) {
        let tokenScore = 0;
        if (post._title.includes(token)) tokenScore += 6;
        if (post._subtitle.includes(token)) tokenScore += 4;
        if (post._series.includes(token)) tokenScore += 3;
        if (post._tags.includes(token)) tokenScore += 3;
        if (post._excerpt.includes(token)) tokenScore += 1;
        if (tokenScore === 0) {
          allMatched = false;
          break;
        }
        score += tokenScore;
      }
      if (!allMatched) continue;
      if (tokens.length > 1 && (post._title.includes(query) || post._subtitle.includes(query))) {
        score += 4;
      }
      scored.push({ post, score });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, limit).map(item => item.post);
  };

  const attachSearchCombobox = ({ input, listbox, statusEl, idPrefix, isModal = false, onClose = null, defaultStatus = '' }) => {
    let timer = null;
    let activeIndex = -1;
    let currentMatches = [];

    const getOptions = () => [...listbox.querySelectorAll('[role="option"]')];

    const setActiveIndex = index => {
      const options = getOptions();
      if (!options.length) {
        activeIndex = -1;
        input.removeAttribute('aria-activedescendant');
        return;
      }
      activeIndex = ((index % options.length) + options.length) % options.length;
      options.forEach((opt, i) => {
        const selected = i === activeIndex;
        opt.setAttribute('aria-selected', String(selected));
        if (selected) {
          input.setAttribute('aria-activedescendant', opt.id);
          opt.scrollIntoView({ block: 'nearest' });
        }
      });
    };

    const hideResults = () => {
      clearTimeout(timer);
      listbox.hidden = true;
      input.setAttribute('aria-expanded', 'false');
      input.removeAttribute('aria-activedescendant');
      activeIndex = -1;
      if (statusEl) {
        if (isModal) {
          statusEl.textContent = defaultStatus;
          statusEl.hidden = false;
        } else {
          statusEl.hidden = true;
          statusEl.textContent = '';
        }
      }
    };

    const render = async rawValue => {
      const query = normalizeText(rawValue);
      listbox.replaceChildren();
      activeIndex = -1;
      input.removeAttribute('aria-activedescendant');

      if (!query) {
        currentMatches = [];
        hideResults();
        return;
      }

      if (statusEl && !searchPostsCache) {
        statusEl.textContent = '正在加载文章索引…';
        statusEl.hidden = false;
      }

      let posts;
      try {
        posts = await loadSearchIndex();
      } catch (_) {
        listbox.hidden = true;
        input.setAttribute('aria-expanded', 'false');
        if (statusEl) {
          statusEl.textContent = '搜索索引加载失败，请检查网络连接';
          statusEl.hidden = false;
        }
        return;
      }

      // Guard against stale async fetch if input changed
      if (normalizeText(input.value) !== query) return;

      const matches = queryPosts(posts, query, isModal ? 12 : 8);
      currentMatches = matches;

      if (!matches.length) {
        listbox.hidden = true;
        input.setAttribute('aria-expanded', 'false');
        if (statusEl) {
          statusEl.textContent = '没有找到相关文章，试试更简短的关键词';
          statusEl.hidden = false;
        }
        return;
      }

      matches.forEach((post, idx) => {
        const link = document.createElement('a');
        link.id = `${idPrefix}-opt-${idx}`;
        link.className = 'search-result';
        link.href = post.url;
        link.setAttribute('role', 'option');
        link.setAttribute('aria-selected', 'false');

        const title = document.createElement('strong');
        title.textContent = post.title;
        const metaParts = [post.date];
        if (post.series) metaParts.push(post.series);
        if (post.tags?.length) metaParts.push(post.tags.slice(0, 2).join(' / '));
        const meta = document.createElement('span');
        meta.textContent = metaParts.join(' · ');

        link.append(title, meta);
        link.addEventListener('mouseenter', () => setActiveIndex(idx));
        listbox.append(link);
      });

      listbox.hidden = false;
      input.setAttribute('aria-expanded', 'true');
      if (statusEl) {
        statusEl.textContent = `找到 ${matches.length} 篇相关文章`;
        statusEl.hidden = !isModal;
      }
      setActiveIndex(0);
    };

    input.addEventListener('focus', () => {
      loadSearchIndex().catch(() => {});
      if (normalizeText(input.value)) {
        render(input.value);
      }
    });

    input.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(() => render(input.value), 100);
    });

    input.addEventListener('keydown', event => {
      if (event.isComposing) return;
      const key = event.key;
      if (key === 'ArrowDown') {
        if (!listbox.hidden && currentMatches.length) {
          event.preventDefault();
          setActiveIndex(activeIndex + 1);
        }
      } else if (key === 'ArrowUp') {
        if (!listbox.hidden && currentMatches.length) {
          event.preventDefault();
          setActiveIndex(activeIndex - 1);
        }
      } else if (key === 'Home' && !listbox.hidden && currentMatches.length) {
        event.preventDefault();
        setActiveIndex(0);
      } else if (key === 'End' && !listbox.hidden && currentMatches.length) {
        event.preventDefault();
        setActiveIndex(currentMatches.length - 1);
      } else if (key === 'Enter') {
        const options = getOptions();
        if (!listbox.hidden && activeIndex >= 0 && options[activeIndex]) {
          event.preventDefault();
          location.href = options[activeIndex].href;
        }
      } else if (key === 'Escape') {
        event.preventDefault();
        if (input.value) {
          input.value = '';
          hideResults();
        } else if (onClose) {
          onClose();
        } else {
          hideResults();
          input.blur();
        }
      }
    });

    return { render, hideResults, clearTimer: () => clearTimeout(timer) };
  };

  // Homepage sidebar search
  const sidebarInput = document.getElementById('site-search');
  const sidebarResults = document.getElementById('search-results');
  const sidebarEmpty = document.getElementById('search-empty');
  let sidebarSearch = null;
  if (sidebarInput && sidebarResults) {
    sidebarSearch = attachSearchCombobox({
      input: sidebarInput,
      listbox: sidebarResults,
      statusEl: sidebarEmpty,
      idPrefix: 'sidebar-search'
    });
    document.addEventListener('click', event => {
      if (!event.target.closest('.search-card')) {
        sidebarSearch.hideResults();
      }
    });
  }

  // Global <dialog> search modal (all pages)
  const searchDialog = document.getElementById('search-dialog');
  const modalInput = document.getElementById('modal-search-input');
  const modalResults = document.getElementById('modal-search-results');
  const modalStatus = document.getElementById('modal-search-status');
  const modalDefaultStatus = modalStatus?.textContent || '';
  let modalSearch = null;

  const closeSearchModal = () => {
    modalSearch?.clearTimer();
    if (searchDialog?.open) searchDialog.close();
  };

  const openSearchModal = (prefill = '') => {
    if (!searchDialog || typeof searchDialog.showModal !== 'function') {
      sidebarInput?.focus();
      return;
    }
    if (nav?.classList.contains('is-open')) setNavOpen(false);
    if (!searchDialog.open) searchDialog.showModal();
    loadSearchIndex().catch(() => {});
    if (modalInput) {
      if (prefill) {
        modalInput.value = prefill;
        modalSearch?.render(prefill);
      }
      modalInput.focus();
      modalInput.select();
    }
  };

  if (searchDialog && modalInput && modalResults) {
    modalSearch = attachSearchCombobox({
      input: modalInput,
      listbox: modalResults,
      statusEl: modalStatus,
      idPrefix: 'modal-search',
      isModal: true,
      onClose: closeSearchModal,
      defaultStatus: modalDefaultStatus
    });

    document.querySelectorAll('[data-open-search]').forEach(btn => {
      btn.addEventListener('click', () => openSearchModal());
    });
    document.querySelector('[data-close-search]')?.addEventListener('click', closeSearchModal);
    searchDialog.addEventListener('click', event => {
      if (event.target === searchDialog) closeSearchModal();
    });
    searchDialog.addEventListener('cancel', () => {
      modalSearch?.clearTimer();
    });
  }

  // Global Cmd/Ctrl+K shortcut on every page
  document.addEventListener('keydown', event => {
    if ((event.metaKey || event.ctrlKey) && event.key?.toLowerCase() === 'k') {
      event.preventDefault();
      if (searchDialog?.open) {
        closeSearchModal();
      } else {
        openSearchModal();
      }
    }
  });

  // Support /?q=... search links (Schema.org SearchAction)
  const initialQuery = new URLSearchParams(location.search).get('q');
  if (initialQuery) {
    if (sidebarInput && sidebarSearch) {
      sidebarInput.value = initialQuery;
      sidebarSearch.render(initialQuery);
    } else {
      openSearchModal(initialQuery);
    }
  }

  // Service Worker registration
  if (swUrl && 'serviceWorker' in navigator) {
    addEventListener('load', () => {
      navigator.serviceWorker.register(swUrl).catch(() => {});
    });
  }
})();
