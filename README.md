# Charlestar

子辰的个人技术博客，主要记录 AI Infra、大模型推理、GPU 性能优化与云原生工程实践。

访问：[charlestar.github.io](https://charlestar.github.io)

## 技术栈

- Jekyll 4：静态站点、自定义增强插件与内容管理
- KaTeX 构建期预渲染：零运行时数学 JS、自托管 WOFF2 字体、完整离线支持
- GitHub Actions / Pages（`workflow` 模式）：自动校验、预渲染与发布
- 模块化 SCSS（`jekyll-sass-converter` 压缩输出）：Custom Properties、无 JS 深色回退、响应式与打印样式
- 原生 JavaScript：全站搜索弹窗、TOC 滚动高亮、代码块工具栏、灯箱、主题同步与 PWA Service Worker
- Giscus：基于 GitHub Discussions（`pathname` 映射）的懒加载评论

## 本地开发

需要 Ruby 3.4+（见 `.ruby-version`）与 Bundler、Node.js 22+（见 `.node-version`）与 npm，以及 Python 3.10+。

```bash
bundle install
npm ci
bundle exec jekyll serve --livereload
```

打开 <http://127.0.0.1:4000>。如需预览构建期数学公式预渲染效果，请运行下方完整构建流程：

```bash
JEKYLL_ENV=production bundle exec jekyll build
bundle exec ruby scripts/validate-math.rb
node scripts/prerender-math.mjs
node scripts/validate-site.mjs
```

完整内容与算例校验：

```bash
node scripts/audit-posts.mjs
node scripts/reviews/check-coverage.mjs
node scripts/reviews/run-examples.mjs
python3 scripts/reviews/full-agent-examples.py
python3 -B scripts/quantization-acceptance.py --self-test
```

文章审阅记录与可复算反例保存在 `scripts/reviews/`。Python 示例检查仅使用标准库（Python 3.10+）；这些检查验证特定公式、计数和状态反例，不等于真实 GPU 实测或全部内容的正确性证明。覆盖检查固定核对 2026-09-09 的 77 篇审阅记录，后续新增文章会另行提示，不冒充已经审阅。

量化系列另提供一个只依赖 Python 标准库的小工具：

```bash
python3 -B scripts/quantization-acceptance.py --self-test
python3 -B scripts/quantization-acceptance.py --input evidence.json
```

输入格式和可复算样本见[量化验收篇](_posts/2026-11-28-quantization-acceptance-engineering.md)。两个模式互斥；输入错误、数值范围错误和 packing parity 失败会非零退出。成功输出仍保留全栈 `incomplete`：它只检查所提供的 CPU 数值/布局数据，不认证来源、不同数据组的同源关系、真实 GPU 内核、模型任务质量或服务性能。独立专项由既有 `run-examples.mjs` 自动执行。

## 撰写文章

复制 `_drafts/template.md`，在 `_posts/` 中创建 `YYYY-MM-DD-slug.md`（建议新文章使用全小写 ASCII kebab-case slug）：

```yaml
---
layout: post
title: 文章标题
subtitle: 一句话说明文章解决的问题
date: 2026-12-28
last_modified_at: 2026-12-28
author: iStar
catalog: true
mathjax: false
# 可选系列字段（如属于 _data/series.yml 中的专题系列）
# series: serving-scheduling
# series_order: 100
# technology_year: 2026
tags: [LLM推理, KV Cache]
---
```

文章内图片统一放在 `assets/images/`，优先使用 WebP 并补齐 `width`、`height`、`loading="lazy"`、`decoding="async"` 属性，通过 `/assets/images/...` 引用。

数学文章设置 `mathjax: true`。行内公式采用 Kramdown 原生语法，例如正文中的 `$$H_{kv}$$`；独立公式将起止 `$$` 各放在一行。不要在 Markdown 正文直接写 `\(...\)` 或 `\[...\]`，这些反斜杠会被 Markdown 转义处理。构建链路会先由 `scripts/validate-math.rb` 核对 Kramdown 原生数学节点，再由 `scripts/prerender-math.mjs` 使用 KaTeX 在构建期预渲染为静态 HTML 并校验零残留与零渲染错误。

行内绝对值和范数使用 `\lvert x\rvert`、`\lVert x\rVert`，避免裸竖线被 GFM 误识别为表格分隔符。标题中请避免使用数学定界符，直接使用纯 Unicode（如 `α–β`、`λ`），保证目录与 URL 锚点可读。

标签从 `_data/tags.yml` 中选择，每篇使用 1–3 个；第一项应是最适合相关推荐的主主题。不要为仅一篇文章创建项目名标签，除非已有后续文章计划并能同步形成稳定专题。

## 发布

推送到 `master` 后，`.github/workflows/pages.yml` 会自动执行审计、构建、KaTeX 预渲染、静态回归校验并部署到 GitHub Pages（已启用 `workflow` 模式）。

## License

站点代码采用 MIT License；文章与个人图片版权归作者所有。
