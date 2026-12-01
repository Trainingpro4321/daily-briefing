"""Build the messages sent to the AI for one briefing.

  system = the owner's instructions ([prompt] system in config.toml, editable)
         + TECHNICAL_RULES (fixed here: the mechanics that make citations and
           "no invented facts" work — the owner must not be able to break them)
  user   = topic, date, topic instructions, missing viewpoints, numbered articles

Each article says how much the AI really has: full text, RSS summary, or title only.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .models import Article, Briefing, Config

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]
REGION_FR = {
    "western": "occidental", "chinese": "chinois", "arab_gulf": "arabe / Golfe",
    "iranian": "iranien", "russian": "russe", "indian": "indien", "african": "africain",
    "other": "autre / non classé",
}
AFFILIATION_FR = {
    "independent": "indépendant", "public": "média public",
    "state": "MÉDIA D'ÉTAT", "state_aligned": "proche du pouvoir",
}

TECHNICAL_RULES = """
RÈGLES TECHNIQUES (impératives)
- Chaque article de la liste a un numéro [n]. Cite les faits avec ces numéros uniquement : [3] ou [3, 7]. Jamais d'URL, jamais de nom de fichier, jamais de numéro absent de la liste.
- Chaque article indique ce dont tu disposes :
  · TEXTE COMPLET : tu peux en tirer faits et chiffres ;
  · RÉSUMÉ : seulement ce que dit le résumé ;
  · TITRE SEUL : tu ne connais que le titre. N'ajoute AUCUN détail (chiffre, lieu, nom, date) qui n'est pas dans le titre. Utilise ces articles surtout pour signaler qu'un sujet existe ou pour croiser d'autres sources.
- La date indiquée est la date de PUBLICATION de l'article, pas forcément celle de l'événement. Ne date un événement que si le texte le dit (« dimanche », « le 28 novembre »…). Dans le doute, n'écris pas de date.
- Les chiffres doivent être repris tels qu'ils figurent dans l'article (unité comprise). Une conversion est permise si l'original est donné : « 11 000 livres (environ 5 tonnes) ».
- Quand tu nommes un média, utilise EXACTEMENT le nom indiqué en tête de l'article cité, et sa région telle qu'indiquée : « South China Morning Post [3] » si l'article [3] vient de ce média. Ne déduis jamais le média ou sa région d'après le sujet de l'article.
- Région et affiliation des médias : servent à la lecture des points de vue. Signale les MÉDIAS D'ÉTAT quand tu rapportes leur version.
- Si plusieurs articles se contredisent, dis-le et cite chacun.
- Réponds directement par la synthèse, sans phrase d'introduction ni de conclusion sur ta démarche.
- Les mentions TEXTE COMPLET / RÉSUMÉ / TITRE SEUL et la liste numérotée sont des informations INTERNES : n'écris jamais « titre seul », « résumé », « texte fourni », « l'article [n] » ni de commentaire sur la liste (« quatre articles convergent »). Désigne une source par le nom de son média ; si des détails manquent, écris « détails non disponibles ».
- Longueur : vise environ {target_words} mots ; jamais plus de {max_words}, jamais moins de {min_words} (sauf journée calme). Budget : L'essentiel 60 à 100 mots ; chaque sujet de l'Analyse 150 à 230 mots ; 3 à 5 sujets (7 au maximum, seulement s'ils restent courts) ; signaux faibles 3 au maximum, une phrase chacun. Si l'actualité est riche, choisis les sujets les plus importants plutôt que d'allonger.
""".strip()


def french_date(dt: datetime) -> str:
    return f"{JOURS[dt.weekday()]} {dt.day} {MOIS[dt.month - 1]} {dt.year}"


def content_level(a: Article) -> str:
    if a.full_text:
        return "TEXTE COMPLET"
    if a.summary:
        return "RÉSUMÉ"
    return "TITRE SEUL"


def article_block(n: int, a: Article, topics: list[str] | None = None) -> str:
    when = a.published.strftime("%d/%m/%Y %H:%M UTC") if a.published else "date inconnue"
    lines = [
        f"[{n}] {a.source} — région : {REGION_FR.get(a.region, a.region)} — "
        f"{AFFILIATION_FR.get(a.affiliation, a.affiliation)} — publié le {when} — {content_level(a)}",
        f"Titre : {a.title}",
    ]
    if topics:
        lines.append(f"Sujet(s) : {', '.join(topics)}")
    if a.also_covered_by:
        lines.append(f"Même sujet également couvert par : {', '.join(a.also_covered_by[:8])}")
    if a.full_text:
        lines.append("Texte :\n" + a.full_text)
    elif a.summary:
        lines.append("Résumé : " + a.summary)
    return "\n".join(lines)


def build_messages(cfg: Config, briefing: Briefing, articles: list[Article],
                   missing_regions: list[str] | None = None,
                   now: datetime | None = None,
                   empty_topics: list[str] | None = None) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    special = briefing.special_section.strip()
    system = cfg.system_prompt.replace("{special_section}", special if special else "").strip()
    # collapse the blank lines left when there is no special section
    while "\n\n\n" in system:
        system = system.replace("\n\n\n", "\n\n")
    s = cfg.settings
    # Models tend to overshoot: aim ~200 words under the maximum
    target = max(s.min_words, s.max_words - 200)
    system += "\n\n" + TECHNICAL_RULES.format(min_words=s.min_words, max_words=s.max_words,
                                              target_words=target)

    parts = [
        f"THÈME : {briefing.title}",
        f"Sous-thèmes : {briefing.subtopics}",
        f"Date de la synthèse : {french_date(now)} "
        f"(articles publiés au cours des {cfg.settings.lookback_hours} dernières heures)",
        "",
        "CONSIGNES SPÉCIFIQUES À CE THÈME",
        briefing.instructions.strip(),
    ]
    if briefing.topics:
        parts += ["", "SUJETS SUIVIS DANS CE THÈME : " + " ; ".join(t.name for t in briefing.topics)
                  + ". Chaque article indique le ou les sujets qu'il concerne. Il n'est pas nécessaire de "
                  "consacrer une partie de l'Analyse à chaque sujet suivi : regroupe les sujets proches "
                  "et ne développe que les plus importants du jour."]
        if empty_topics:
            parts += [f"SUJETS SANS ARTICLE PERTINENT AUJOURD'HUI : {' ; '.join(empty_topics)}. "
                      "Termine la section Analyse par une ligne « Sans actualité notable aujourd'hui : … » "
                      "qui les nomme, sans rien inventer à leur sujet."]
    if briefing.required_regions:
        if missing_regions:
            names = ", ".join(REGION_FR.get(r, r) for r in missing_regions)
            parts += ["", f"POINTS DE VUE ABSENTS DES ARTICLES DU JOUR : {names}. "
                          "Signale-le dans la lecture croisée au lieu de les imaginer."]
        else:
            parts += ["", "Tous les points de vue requis sont représentés dans les articles."]
    if not articles:
        parts += ["", "ARTICLES : aucun article pertinent aujourd'hui. "
                      "Écris seulement que l'actualité du jour est trop pauvre sur ce thème."]
    else:
        from .rank import topic_matchers, topics_of
        matchers = topic_matchers(briefing)
        parts += ["", f"ARTICLES ({len(articles)}, du plus important au moins important)", ""]
        parts.append("\n\n---\n\n".join(article_block(n, a, topics_of(a, matchers))
                                        for n, a in enumerate(articles, 1)))
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(parts)}]


def estimate_tokens(messages: list[dict]) -> int:
    """Rough estimate (≈ 4 characters per token) — enough to watch the budget."""
    return sum(len(m["content"]) for m in messages) // 4
