from briefing.keywords import KeywordMatcher


def test_whole_word_case_insensitive():
    m = KeywordMatcher(("robot",))
    assert m.matches("New ROBOT unveiled")
    assert not m.matches("advances in robotics")


def test_prefix_wildcard():
    m = KeywordMatcher(("astronom*",))
    assert m.matches("Astronomers find a galaxy")
    assert m.matches("l'astronomie moderne")


def test_acronym_is_case_sensitive():
    m = KeywordMatcher(("LEO", "IA"))
    assert m.matches("Satellites in LEO")
    assert not m.matches("Leo Varadkar speaks")
    assert m.matches("L'IA générative")
    assert not m.matches("Asia markets")


def test_multiword_matches_hyphen():
    m = KeywordMatcher(("brain implant",))
    assert m.matches("A brain-implant study")


def test_accented_words():
    m = KeywordMatcher(("Téhéran", "intrication"))
    assert m.matches("Visite à Téhéran")
    assert m.matches("l'intrication quantique")


def test_arabic_substring():
    m = KeywordMatcher(("إيران",))
    assert m.matches("وإيران تعلن")      # attached conjunction و


def test_hits_lists_each_keyword_once():
    m = KeywordMatcher(("quantum", "qubit*"))
    assert m.hits("Quantum chip with 100 qubits, quantum advantage") == ["quantum", "qubit*"]
