# frozen_string_literal: true

require "cgi"

module SiteEnhancements
  CJK_PATTERN = /[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]/u
  LATIN_WORD_PATTERN = /[A-Za-z0-9]+(?:['._-][A-Za-z0-9]+)*/

  module_function

  def strip_for_reading(markdown)
    text = markdown.to_s.dup
    # Strip fenced code blocks and display/inline math blocks
    text.gsub!(/^\s*(?:```+|~~~+).*?^\s*(?:```+|~~~+)\s*$/m, " ")
    text.gsub!(/\$\$.*?\$\$/m, " ")
    text.gsub!(/`[^`]*`/, " ")
    # Strip HTML tags and Markdown punctuation/links
    text.gsub!(/<[^>]+>/, " ")
    text.gsub!(/!\[[^\]]*\]\([^)]*\)/, " ")
    text.gsub!(/\[([^\]]+)\]\([^)]*\)/, '\1')
    text
  end

  def reading_time_minutes(markdown)
    cleaned = strip_for_reading(markdown)
    cjk_chars = cleaned.scan(CJK_PATTERN).length
    latin_words = cleaned.gsub(CJK_PATTERN, " ").scan(LATIN_WORD_PATTERN).length
    minutes = (cjk_chars / 450.0) + (latin_words / 220.0)
    [minutes.ceil, 1].max
  end

  def clean_search_excerpt(markdown, fallback_subtitle = nil)
    text = markdown.to_s.dup
    text.gsub!(/^\s*(?:```+|~~~+).*?^\s*(?:```+|~~~+)\s*$/m, " ")
    text.gsub!(/\$\$.*?\$\$/m, " ")
    text.gsub!(/\\\((.*?)\\\)|\\\[(.*?)\\\]/m, " ")
    text.gsub!(/!\[[^\]]*\]\([^)]*\)/, " ")
    text.gsub!(/\[([^\]]+)\]\([^)]*\)/, '\1')
    text.gsub!(/^#+\s+.*$/, " ")
    text.gsub!(/^\s*>\s?/, "")
    text.gsub!(/<[^>]+>/, " ")
    text.gsub!(/[*_`~#|]+/, " ")
    text = CGI.unescapeHTML(text).gsub(/\s+/, " ").strip
    text = fallback_subtitle.to_s.strip if text.empty?
    text.length > 180 ? "#{text[0, 179].rstrip}…" : text
  end

  def wrap_tables(html)
    html.gsub(%r{<table\b([^>]*)>(.*?)</table>}m) do
      attrs = Regexp.last_match(1)
      inner = Regexp.last_match(2)
      first_row = inner[%r{<tr\b[^>]*>(.*?)</tr>}m, 1].to_s
      col_count = first_row.scan(/<t[hd]\b/i).length
      if col_count >= 4
        if attrs =~ /\bclass=(["'])(.*?)\1/i
          quote = Regexp.last_match(1)
          classes = Regexp.last_match(2)
          attrs = attrs.sub(/\bclass=(["']).*?\1/i, "class=#{quote}#{classes} table-wide#{quote}") unless classes.split.include?("table-wide")
        else
          attrs = "#{attrs} class=\"table-wide\""
        end
      end
      %(<div class="table-wrap" tabindex="0" role="region" aria-label="可横向滚动的数据表格"><table#{attrs}>#{inner}</table></div>)
    end
  end
end

Jekyll::Hooks.register :site, :pre_render do |site|
  latest_post_time = site.posts.docs.map { |doc| doc.data["last_modified_at"] || doc.date }.compact.max || site.time

  site.pages.each do |page|
    if page.pager && page.pager.page > 1
      page.data["sitemap"] = false
    elsif %w[/ /series/ /tags/ /archive/ /about/].include?(page.url)
      page.data["last_modified_at"] ||= latest_post_time
    end
  end

  site.posts.docs.each do |post|
    post.data["reading_time_minutes"] = SiteEnhancements.reading_time_minutes(post.content)
    subtitle = post.data["subtitle"].to_s.strip
    if post.data["description"].to_s.strip.empty? && !subtitle.empty?
      post.data["description"] = subtitle
    end
    post.data["search_excerpt"] = SiteEnhancements.clean_search_excerpt(post.content, subtitle)
  end
end

Jekyll::Hooks.register :posts, :post_convert do |post|
  next unless post.content&.include?("<table")

  unless post.content.include?('class="table-wrap"')
    post.content = SiteEnhancements.wrap_tables(post.content)
  end
end

Jekyll::Hooks.register :site, :post_write do |site|
  feed_path = File.join(site.dest, "feed.xml")
  next unless File.file?(feed_path)

  xml = File.read(feed_path, encoding: "UTF-8")
  next if xml.include?("xml-stylesheet")

  xsl_href = "#{site.baseurl}/feed.xsl"
  updated = xml.sub(
    /\A(<\?xml\b[^>]*\?>\s*)/,
    "\\1<?xml-stylesheet type=\"text/xsl\" href=\"#{xsl_href}\"?>\n"
  )
  File.write(feed_path, updated, encoding: "UTF-8")
end
