---
layout: null
sitemap: false
---
<?xml version="1.0" encoding="utf-8"?>
<xsl:stylesheet version="1.0"
  xmlns:xsl="http://www.w3.org/1999/XSL/Transform"
  xmlns:atom="http://www.w3.org/2005/Atom">
  <xsl:output method="html" version="1.0" encoding="UTF-8" indent="yes"/>
  <xsl:template match="/">
    <html lang="zh-CN">
      <head>
        <meta charset="utf-8"/>
        <meta name="viewport" content="width=device-width, initial-scale=1"/>
        <title><xsl:value-of select="/atom:feed/atom:title"/> · RSS / Atom 订阅</title>
        <style>
          :root { color-scheme: light dark; --bg: #f4f7f5; --surface: #ffffff; --ink: #13201d; --muted: #576b66; --line: #dbe5e1; --accent: #0f766e; }
          @media (prefers-color-scheme: dark) {
            :root { --bg: #0c1412; --surface: #121e1b; --ink: #e5f1ed; --muted: #8ea6a0; --line: #263a35; --accent: #5fd1bf; }
          }
          * { box-sizing: border-box; }
          body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.7 ui-sans-serif, system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }
          main { max-width: 760px; margin: 48px auto; padding: 0 20px; }
          .banner { padding: 24px 28px; border: 1px solid var(--line); border-radius: 16px; background: var(--surface); margin-bottom: 32px; }
          .eyebrow { margin: 0 0 8px; color: var(--accent); font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
          h1 { margin: 0 0 10px; font-size: 28px; line-height: 1.25; }
          .banner p { margin: 0 0 14px; color: var(--muted); font-size: 14px; }
          .banner a { color: var(--accent); font-weight: 600; text-decoration: none; }
          .banner a:hover { text-decoration: underline; }
          .entry { padding: 20px 24px; border: 1px solid var(--line); border-radius: 14px; background: var(--surface); margin-bottom: 14px; }
          .entry h2 { margin: 0 0 8px; font-size: 18px; line-height: 1.4; }
          .entry h2 a { color: inherit; text-decoration: none; }
          .entry h2 a:hover { color: var(--accent); }
          .meta { color: var(--muted); font-size: 12px; margin-bottom: 8px; }
          .summary { margin: 0; color: var(--muted); font-size: 14px; }
        </style>
      </head>
      <body>
        <main>
          <section class="banner">
            <p class="eyebrow">Atom Feed</p>
            <h1><xsl:value-of select="/atom:feed/atom:title"/></h1>
            <p><xsl:value-of select="/atom:feed/atom:subtitle"/> 复制当前页面地址到 RSS 阅读器（如 Follow、Reeder、Inoreader、NetNewsWire）即可订阅更新。</p>
            <a href="{{ '/' | relative_url }}">← 返回博客首页</a>
          </section>
          <xsl:for-each select="/atom:feed/atom:entry">
            <article class="entry">
              <div class="meta">
                <xsl:value-of select="substring(atom:published, 1, 10)"/>
              </div>
              <h2>
                <a>
                  <xsl:attribute name="href"><xsl:value-of select="atom:link[@rel='alternate']/@href"/></xsl:attribute>
                  <xsl:value-of select="atom:title"/>
                </a>
              </h2>
              <xsl:if test="atom:summary">
                <p class="summary"><xsl:value-of select="atom:summary"/></p>
              </xsl:if>
            </article>
          </xsl:for-each>
        </main>
      </body>
    </html>
  </xsl:template>
</xsl:stylesheet>
