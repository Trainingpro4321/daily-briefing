from datetime import datetime, timezone

from briefing.models import Article
from briefing.render import (
    RenderStats, parse_blocks, render_html_body, render_index, render_inline, render_markdown,
    PageSection,
)

NOW = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)


def art(n, source, title="Titre"):
    return Article(id=str(n), title=title, url=f"https://site{n}.com/a?x=1&y=2", source=source,
                   region="western", affiliation="independent", language="en", tier=1, published=NOW,
                   full_text="texte" if n % 2 else "")


ARTS = [art(1, "Reuters"), art(2, "Asharq Al-Awsat", 'Title with "quotes" <b>'), art(3, "Asharq Al-Awsat")]


def test_citation_becomes_outlet_links_html():
    s = RenderStats()
    out = render_inline("Fait important [1, 2].", ARTS, "html", s)
    assert '<a href="https://site1.com/a?x=1&amp;y=2"' in out and ">Reuters</a>" in out
    assert ">Asharq Al-Awsat</a>" in out and out.endswith("].")
    assert s.citations == 2


def test_same_outlet_twice_in_one_group_is_numbered():
    out = render_inline("Deux articles [2, 3].", ARTS, "html", RenderStats())
    assert ">Asharq Al-Awsat</a>" in out and ">Asharq Al-Awsat 2</a>" in out


def test_ranges_and_invalid_numbers():
    s = RenderStats()
    out = render_inline("A [1-3] et B [9] et C [2, 42].", ARTS, "markdown", s)
    assert out.count("](https://") == 4          # 1,2,3 + 2
    assert "[9]" not in out and "42" not in out
    assert s.dropped_invalid == 2


def test_raw_urls_removed():
    s = RenderStats()
    out = render_inline("Voir https://evil.example/x et (http://a.b/c) [1].", ARTS, "html", s)
    assert "evil.example" not in out and "a.b/c" not in out and s.removed_urls == 2


def test_escaping_and_bold_italic():
    out = render_inline("**Faits :** prix < 5 & *hausse* [2]", ARTS, "html", RenderStats())
    assert out.startswith("<b>Faits :</b> prix &lt; 5 &amp; <i>hausse</i>")
    assert 'title="Title with &quot;quotes&quot; &lt;b&gt;' in out     # tooltip safely escaped


def test_parse_blocks():
    blocks = parse_blocks("## 📌 L'essentiel\nTexte.\n\n### ▶ Sujet\n- un\n- deux\n1. trois\n---\n")
    assert [b.kind for b in blocks] == ["h2", "p", "h3", "li", "li", "oli"]


def test_html_body_lists_open_and_close():
    body, _ = render_html_body("Intro [1]\n- a\n- b\n1. c\nFin", ARTS)
    assert body.count("<ul>") == 1 and body.count("</ul>") == 1
    assert body.count("<ol>") == 1 and body.count("</ol>") == 1
    assert body.index("</ul>") < body.index("<ol>")


def test_markdown_has_title_links_and_disclaimer():
    md, s = render_markdown("🚀 Espace", "lundi 30 novembre 2026", "## Analyse\nUn fait [1].", ARTS)
    assert md.startswith("# 🚀 Espace — lundi 30 novembre 2026")
    assert "[Reuters](https://site1.com/a?x=1&y=2)" in md
    assert "générée automatiquement par une IA" in md


def test_index_page_shows_failed_briefing():
    ok = PageSection("espace", "🚀", "Espace", "<p>ok</p>", ARTS, {"model": "m", "words": 10}, [])
    ko = PageSection("ia", "🤖", "IA", "", [], {}, [], error="aucun modèle n'a répondu")
    page = render_index("lundi 30 novembre 2026", [ok, ko])
    assert 'href="#espace"' in page and 'id="ia"' in page
    assert "Synthèse indisponible" in page and "aucun modèle" in page
