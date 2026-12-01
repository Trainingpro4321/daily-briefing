# Journal de réglage

Une ligne par changement : date · ce qui a été modifié · pourquoi (constat) · effet mesuré.
Les chiffres viennent des rapports du jour (`output/<date>/assessment.md`, `topics.md`, `spotcheck.md`).

## 2026-11-30 (lundi — 1re génération des 7 synthèses)

| Changement | Constat | Effet |
|---|---|---|
| Consigne : « date indiquée = date de publication, pas de l'événement » | Test modèles : Nemotron Ultra a daté un lancement du jour de publication | Plus d'erreur de date sur Espace (« 29 novembre » correct) |
| `max_output_tokens` 6 000 → 16 000 | Les modèles « réfléchissent » 1 100–2 300 jetons même pour un paragraphe | Aucune réponse vide sur 9 générations |
| Exclusions : deals, Cyber Monday, « on this day », promo | Espace : articles d'achats et anniversaires retenus | Plus retenus |
| Consigne : nommer EXACTEMENT le média de l'article cité + contrôle « attribution » | Géopolitique v1 : « The Hindu [3] » alors que [3] = SCMP ; « Hindustan Times » classé média du Golfe | 0 erreur d'attribution (7/7) |
| Lecture croisée : une ligne obligatoire par point de vue (7) | Géopolitique v1 : point de vue russe omis sans le dire | 7 points de vue sur 7 |
| Géopolitique : Analyse limitée à 3–4 sujets ; 2 événements en lecture croisée ; une phrase par point de vue | v2 : 2 043 mots (max 1 500) | v3 : 1 289 mots, 8 contrôles sur 8 |
| Longueur visée ≈ 1 300 mots (max 1 500) ; signaux faibles ≤ 3 | Espace : 1 797 puis 1 641 mots, 4 signaux faibles | À vérifier le 1er décembre |
| 22 sujets du cahier des charges avec quotas (`topics`, `topic_quota = 2`) | LEO hors Starlink : 0 article ; AGI : 1 ; SpaceX/Starlink prennent toutes les places | Tous les sujets ont ≥ 1 article retenu |
| Recherches ciblées : noms actuels des constellations (Amazon Leo…), IA « frontier/safety », nanoparticules, infrastructures chinoises | Sujets faibles | LEO 0 → 15 candidats ; AGI 1 → 10 ; nanobiologie 4 → 6 |
| Nouvel essai automatique des recherches refusées (429) | Recherche AGI perdue silencieusement | À observer |
| Exclusions boursières (« should you buy », « trading advice »…) + sites boursiers bloqués | Bruit sur AGI et AST SpaceMobile | Plus retenus |

## 2026-12-01 (mardi)

Collecte : 137/138 sources. Google a limité le décodage après 1 lien ; le repli public (sitemap/RSS des éditeurs) en a retrouvé 28 ; 48 en titre seul.
Vérification de 20 citations (critère d'acceptation) : **20/20 liens ouvrent l'article, 20/20 affirmations soutenues** (5 vérifiées dans le texte intégral).

| Changement | Constat | Effet |
|---|---|---|
| Budget par section dans la consigne (L'essentiel ≤ 100 mots, sujet 150–230 mots, 3–5 sujets) + « pas besoin d'un sujet de l'Analyse par sujet suivi » | Espace 2 148 mots (6 sujets de 300–430 mots : effet secondaire des « topics ») ; Défense 1 679 | Défense 1 175 ✅ ; Espace 1 623 (encore trop long) |
| Filet de sécurité : si > 1 500 mots, l'IA raccourcit son propre texte ; refusé s'il ajoute une citation ou perd une section | Espace reste dense | Espace 1 623 → 1 411 ✅ ; IA 1 721 → 1 388 ✅ (1 requête de plus seulement si nécessaire) |
| Outil `spotcheck` : correction de la lecture du titre de page (apostrophe) | Faux « titre non conforme » sur Space.com | Corrigé |
| Monde / Afrique : être concret (pays, secteur, institution), séparer faits et « pistes », pas de généralités | « l'impact reste limité » dans presque tous les sujets | Faits et pistes séparés, exemples concrets (Afrique du Nord, Afrique du Sud, fintech) ; formule « Aucun fait africain… Piste : » un peu répétitive |

**Bilan du jour :** 7/7 synthèses passent tous les contrôles automatiques (seules alertes : conversions vérifiées, ex. 280 miles → 450 km).

| Dédoublonnage entre thèmes : un sujet retenu dans deux thèmes reste dans celui où il est le plus pertinent (mots-clés), l'autre thème complète avec son article suivant. La géopolitique peut partager (`share_stories = true`). Interrupteur `cross_briefing_dedupe` | Recherche d'Anthropic sur la cryptographie post-quantique dans IA et Quantique | 2 articles gardés dans Quantique, retirés d'IA ; seul chevauchement restant : Espace ↔ Géopolitique (Starlink/Iran, autorisé) |
| Exclusion Quantique « crypto* » remplacée par « crypto », « cryptocurrenc* », « crypto market* », « token(s) » | **Bogue trouvé par un test** : « crypto* » pénalisait aussi « cryptography » (× 0,2 sur la cryptographie post-quantique, sujet central) | Cryptographie post-quantique plus pénalisée ; cryptomonnaies toujours pénalisées |

| Lecture intégrale de Quantique, Santé, Développement (grille : choix des sujets, profondeur, rigueur scientifique, réalisé/annoncé, angles mondial/africain, signaux faibles) | Qualité élevée. Santé : type d'étude, phase, taille d'échantillon, prépublication systématiques. Développement : contenu partenaire signalé comme promotionnel. Problèmes communs : jargon interne visible (« titre seul », « texte fourni », « l'article [7] »), « aucun fait africain » répété, commentaire sur la liste (« quatre articles convergent ») | — |
| Consigne : ne jamais montrer les niveaux internes ni « l'article [n] », nommer le média, écrire « détails non disponibles » ; ne pas commenter la liste | Jargon interne dans 4 synthèses sur 7 | Quantique 2 → 0, IA 0 |
| Contrôles automatiques « jargon interne » et « angle africain » (répétition) | Pour suivre ces défauts sans relecture | Mesure de départ : jargon 4/7, répétition 2/7 |
| Monde / Afrique : le dire au plus une fois, puis « Piste : … » directement | IA : « aucun article africain » 5 fois | 5 → 3 après la 1re consigne ; formulation explicite ajoutée, à vérifier le 2 décembre |

**À traiter :** vérifier la répétition africaine le 2 décembre ; mesurer plusieurs jours (`topic_history.csv`).
