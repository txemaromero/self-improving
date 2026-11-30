"""Deterministic QuALITY-like corpus for ``smoke`` runs and tests (no download; DECISIONS D-ENV-2).

Fictional articles about fictional people, places and objects, each with 4-choice questions whose
answers are stated in the article. It mimics QuALITY's structure (title/author/year, contextualised
multiple-choice questions) so the whole pipeline can run end to end on CPU.
"""

from __future__ import annotations

import random

from csia.core.repro import derive_seed
from csia.entigraph.data.schema import Article, Corpus, Question

_FIRST = [
    "Mira",
    "Tobias",
    "Elena",
    "Rafael",
    "Ingrid",
    "Omar",
    "Lucia",
    "Henrik",
    "Ada",
    "Bruno",
    "Celia",
    "Dario",
    "Freya",
    "Gustav",
    "Helga",
    "Ivan",
]
_LAST = [
    "Varga",
    "Okafor",
    "Lindqvist",
    "Moreau",
    "Tanaka",
    "Ferreira",
    "Novak",
    "Castell",
    "Brandt",
    "Quint",
    "Rasmussen",
    "Selva",
]
_PLACES = [
    "Port Elmira",
    "the Valley of Corran",
    "Hollow Ridge",
    "Saint Avel",
    "the Isle of Brennock",
    "Duskmoor",
    "Kestrel Bay",
    "the city of Vantor",
    "Lake Ormund",
    "the Ashen Plains",
]
_OBJECTS = [
    "a brass compass",
    "a silver violin",
    "an old star map",
    "a carved wooden owl",
    "a copper lantern",
    "a jade chess set",
    "a leather journal",
    "a glass telescope",
]
_TRADES = [
    "a clockmaker",
    "a ship captain",
    "a botanist",
    "a cartographer",
    "a glassblower",
    "a schoolteacher",
    "a lighthouse keeper",
    "an astronomer",
]
_ADJ = ["Silent", "Last", "Crimson", "Hidden", "Northern", "Forgotten", "Golden", "Distant"]
_NOUN = ["Harbor", "Lantern", "Expedition", "Garden", "Archive", "Signal", "Voyage", "Orchard"]


def _question(uid: str, statement: str, correct: str, pool: list[str], rng: random.Random) -> Question:
    distractors = rng.sample([p for p in pool if p != correct], 3)
    options = [*distractors, correct]
    rng.shuffle(options)
    return Question(uid, statement, tuple(options), chr(65 + options.index(correct)))


def make_fixture_corpus(n_articles: int = 6, questions_per_article: int = 4, seed: int = 0) -> Corpus:
    rng = random.Random(derive_seed(seed, "entigraph-fixture"))
    articles = []
    for a in range(n_articles):
        people = rng.sample([f"{f} {last}" for f in _FIRST for last in _LAST], 3)
        facts = []
        for person in people:
            facts.append(
                {
                    "person": person,
                    "place": rng.choice(_PLACES),
                    "object": rng.choice(_OBJECTS),
                    "trade": rng.choice(_TRADES),
                }
            )
        title = f"The {rng.choice(_ADJ)} {rng.choice(_NOUN)}"
        author_first, author_last = rng.choice(_FIRST), rng.choice(_LAST)
        year = str(rng.randint(1948, 1975))
        paragraphs = []
        for f in facts:
            paragraphs.append(
                f"{f['person']} worked as {f['trade']} in {f['place']}. Every evening {f['person']} "
                f"carried {f['object']} along the quiet streets of {f['place']}. People in {f['place']} "
                f"said that {f['object']} had belonged to the founder of the town."
            )
        p0, p1 = facts[0]["person"], facts[1]["person"]
        paragraphs.append(
            f"One winter {p0} and {p1} met in {facts[1]['place']}. {p1} showed {p0} {facts[1]['object']}, "
            f"and the two of them decided to travel together to {facts[0]['place']}."
        )
        text = "\n\n".join(paragraphs)
        questions: list[Question] = []
        kinds = ["place", "object", "trade"]
        for qi in range(questions_per_article):
            f = facts[qi % len(facts)]
            kind = kinds[(qi // len(facts) + qi) % len(kinds)]
            uid = f"fixture-{a}-{qi}"
            if kind == "place":
                questions.append(_question(uid, f"Where did {f['person']} work?", f["place"], _PLACES, rng))
            elif kind == "object":
                questions.append(
                    _question(uid, f"What did {f['person']} carry every evening?", f["object"], _OBJECTS, rng)
                )
            else:
                questions.append(
                    _question(uid, f"What was the job of {f['person']}?", f["trade"], _TRADES, rng)
                )
        articles.append(
            Article(
                title=f"{title} {a + 1}",
                author=f"{author_last}, {author_first}",
                year=year,
                text=text,
                topic="fiction",
                questions=questions,
            )
        )
    return Corpus("fixture", articles)
