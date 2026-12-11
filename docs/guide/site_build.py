#!/usr/bin/env python3
"""Put the user guide into the website's own page design.

mdBook turns the Markdown into HTML (`mdbook build`); this script takes each chapter's body
from book/ and wraps it in the website's template, taken from the site's software.html at
build time, so the guide always looks like the rest of the site.

    mdbook build && python3 -I site_build.py book ~/git/NumericalSolutionWWW

Writes <website>/docs/*.html (the folder is replaced). Standard library only.
"""
import html
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def chapters():
    """(title, html file) in reading order, from src/SUMMARY.md."""
    out = []
    for line in open(os.path.join(HERE, "src", "SUMMARY.md"), encoding="utf-8"):
        m = re.search(r"\[([^\]]+)\]\(([^)]+)\.md\)", line)
        if m:
            name = "index" if m.group(2) == "introduction" else m.group(2)
            out.append((m.group(1), name + ".html", m.group(2) + ".html"))
    return out


def up_one(fragment):
    """Make the template's site-relative links work from /docs/."""
    def fix(m):
        attr, url = m.group(1), m.group(2)
        if re.match(r"(https?:|mailto:|#|/|\.\./|data:)", url):
            return m.group(0)
        if url.startswith("docs/"):
            return f'{attr}="{url[5:]}"'
        return f'{attr}="../{url}"'
    return re.sub(r'(href|src)="([^"]*)"', fix, fragment)


def body_of(book, src_name):
    s = open(os.path.join(book, src_name), encoding="utf-8").read()
    s = s[s.index("<main>") + 6 : s.index("</main>")].strip()
    s = re.sub(r'<span class="boring">.*?</span>', "", s, flags=re.S)  # mdBook's hidden fn main wrapper
    s = s.replace('<pre class="playground">', "<pre>")
    s = s.replace("<table>", '<div class="table-responsive"><table class="data">').replace("</table>", "</table></div>")
    m = re.match(r'<h1 id="[^"]*"><a class="header" href="[^"]*">(.*?)</a></h1>\s*', s, flags=re.S)
    if m:
        s = s[m.end():]
    # links between chapters: introduction.html is index.html here
    s = s.replace('href="introduction.html', 'href="index.html')
    return s


def main():
    book, site = sys.argv[1], sys.argv[2]
    tpl = open(os.path.join(site, "software.html"), encoding="utf-8").read()
    head = tpl[: tpl.index("<main>")]
    foot = tpl[tpl.index("</main>") + len("</main>") :]
    foot = foot[foot.index("<footer") :]
    head = re.sub(r' aria-current="page"', "", head)
    head = head.replace('<a href="docs/index.html">Guide</a>', '<a href="docs/index.html" aria-current="page">Guide</a>')
    head, foot = up_one(head), up_one(foot)

    chs = chapters()
    out_dir = os.path.join(site, "docs")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    for i, (title, out_name, src_name) in enumerate(chs):
        body = body_of(book, src_name)
        sections = re.findall(r'<h2 id="([^"]+)"><a class="header" href="[^"]*">(.*?)</a></h2>', body, flags=re.S)
        plain = lambda t: re.sub(r"<[^>]+>", "", t)
        toc = "".join(
            f'<li><a href="{n}"{" aria-current=\"page\"" if n == out_name else ""}>{t}</a></li>'
            for t, n, _ in chs
        )
        here = "".join(f'<li><a href="#{a}">{plain(t)}</a></li>' for a, t in sections)
        here_block = f'<strong class="toc-sub">On this page</strong><ol>{here}</ol>' if here else ""
        kicker = "User guide" if i == 0 else f"User guide, chapter {i} of {len(chs) - 1}"
        page_title = "User guide" if i == 0 else title
        h = re.sub(r"<title>.*?</title>", f"<title>{html.escape(page_title)} — numerical-relativity user guide — Numerical Solution</title>", head)
        h = re.sub(r'<meta name="description" content="[^"]*">',
                   f'<meta name="description" content="numerical-relativity user guide: {html.escape(plain(title))}.">', h)
        prev = f'<a class="prev" href="{chs[i-1][1]}"><small>&larr; Previous</small>{chs[i-1][0]}</a>' if i > 0 else '<a class="prev" href="../software.html"><small>&larr; Previous</small>The package</a>'
        nxt = f'<a class="next" href="{chs[i+1][1]}"><small>Next &rarr;</small>{chs[i+1][0]}</a>' if i + 1 < len(chs) else '<a class="next" href="../programme.html"><small>Next &rarr;</small>The programme</a>'
        page = f"""{h}<main>
<section class="page-head">
	<div class="wrap">
		<div class="kicker">{kicker}</div>
		<h1>{"The numerical-relativity user guide" if i == 0 else title}</h1>
	</div>
</section>
<div class="wrap page-body">
	<div class="layout">
		<aside class="toc"><strong>User guide</strong><ol>{toc}</ol>{here_block}</aside>
		<div class="content prose guide">
{body}
		</div>
	</div>
</div>
</main>

<nav class="pager wrap" aria-label="Reading order">
	{prev}
	{nxt}
</nav>

{foot}"""
        open(os.path.join(out_dir, out_name), "w", encoding="utf-8").write(page)
    print(f"wrote {len(chs)} pages to {out_dir}")


if __name__ == "__main__":
    main()
