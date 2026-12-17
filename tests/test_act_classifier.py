"""
Offline unit tests for credited-performer song classification, category rules,
credited_acts attribution modes, artist alias act_type parsing, and read-only
`run.py audit-acts`.

No test reaches the network or Gemini.
"""

import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest import mock

from .context import add_channel, make_db

import run
from registry import act_classifier, db, discovery
from registry.providers import wikidata


def _add_song(
    conn: sqlite3.Connection,
    channel_id: str,
    canonical_title: str,
    videos: list[tuple[str, str, str]] | None = None,
    *,
    video_channel_id: str | None = None,
) -> int:
    cursor = conn.execute(
        "INSERT INTO songs (channel_id, canonical_title, grouped_at) VALUES (?, ?, '2026-01-01T00:00:00')",
        (channel_id, canonical_title),
    )
    song_id = cursor.lastrowid
    entries = videos or [(f"vid_{song_id}", canonical_title, "2026-01-01T00:00:00Z")]
    v_channel = video_channel_id or channel_id
    for video_id, title, published_at in entries:
        conn.execute(
            "INSERT INTO videos (video_id, channel_id, title, url, published_at, discovered_at, song_id) "
            "VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00', ?)",
            (video_id, v_channel, title, f"https://www.youtube.com/watch?v={video_id}", published_at, song_id),
        )
    return song_id


class CategoryRulesTest(unittest.TestCase):
    def test_categories_for_acts_locked_rules(self):
        Act = act_classifier.CreditedAct
        cats = act_classifier.categories_for_acts

        # Pure groups and multi-group same-gender collabs.
        self.assertEqual(cats([Act("Twice", "girl_group")]), frozenset({"girl_group", "female"}))
        self.assertEqual(
            cats([Act("Le Sserafim", "girl_group"), Act("Illit", "girl_group", "collaborator")]),
            frozenset({"girl_group", "female"}),
        )
        self.assertEqual(cats([Act("BTS", "boy_group")]), frozenset({"boy_group", "male"}))
        self.assertEqual(
            cats([Act("Coldplay", "boy_group"), Act("BTS", "boy_group", "collaborator")]),
            frozenset({"boy_group", "male"}),
        )

        # Co-ed groups match female and male only.
        self.assertEqual(cats([Act("ALLDAY PROJECT", "coed_group")]), frozenset({"female", "male"}))
        self.assertEqual(cats([Act("KARD", "coed_group")]), frozenset({"female", "male"}))

        # Strictly one soloist for female_solo / male_solo.
        self.assertEqual(cats([Act("NAYEON", "female_solo")]), frozenset({"female_solo", "female"}))
        self.assertEqual(cats([Act("Jung Kook", "male_solo")]), frozenset({"male_solo", "male"}))

        # A featured guest keeps the lead soloist's solo category.
        self.assertEqual(
            cats([Act("Jennie", "female_solo"), Act("Doechii", "female_solo", "collaborator")]),
            frozenset({"female_solo", "female"}),
        )
        self.assertEqual(
            cats([Act("Psy", "male_solo"), Act("SUGA", "male_solo", "collaborator")]),
            frozenset({"male_solo", "male"}),
        )
        self.assertEqual(
            cats([Act("Jung Kook", "male_solo"), Act("Latto", "female_solo", "collaborator")]),
            frozenset({"male_solo", "female", "male"}),
        )
        # Co-billed soloists (both primary) are not a solo song.
        self.assertEqual(
            cats([Act("Jennie", "female_solo"), Act("Doechii", "female_solo")]),
            frozenset({"female"}),
        )

        # Same-gender group + solo collabs match the group chart and gender.
        self.assertEqual(
            cats([Act("Blackpink", "girl_group"), Act("Selena Gomez", "female_solo", "collaborator")]),
            frozenset({"girl_group", "female"}),
        )
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Lauv", "male_solo", "collaborator")]),
            frozenset({"boy_group", "male"}),
        )

        # Cross-gender collabs match both female and male.
        self.assertEqual(
            cats([Act("Rosé", "female_solo"), Act("Bruno Mars", "male_solo", "collaborator")]),
            frozenset({"female_solo", "female", "male"}),
        )
        # A featured guest of the other gender keeps the lead group's category.
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Halsey", "female_solo", "collaborator")]),
            frozenset({"boy_group", "female", "male"}),
        )
        self.assertEqual(
            cats([Act("Le Sserafim", "girl_group"), Act("j-hope", "male_solo", "collaborator")]),
            frozenset({"girl_group", "female", "male"}),
        )
        # A group featured on a soloist's song does not make it a group song.
        self.assertEqual(
            cats([Act("Lauv", "male_solo"), Act("BTS", "boy_group", "collaborator")]),
            frozenset({"male_solo", "male"}),
        )
        # Cross-gender co-leads (both primary) exclude all 4 strict categories.
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Halsey", "female_solo")]),
            frozenset({"female", "male"}),
        )
        self.assertEqual(
            cats([Act("Le Sserafim", "girl_group"), Act("j-hope", "male_solo")]),
            frozenset({"female", "male"}),
        )
        self.assertEqual(
            cats([Act("Rosé", "female_solo"), Act("Bruno Mars", "male_solo")]),
            frozenset({"female", "male"}),
        )

        # An external act never grants a group or solo category, but still counts as a co-lead.
        ext = {"external": True}
        self.assertEqual(
            cats([Act("Charlie Puth", "male_solo", **ext), Act("Jung Kook", "male_solo", "collaborator")]),
            frozenset({"male"}),
        )
        self.assertEqual(cats([Act("Coldplay", "boy_group", **ext)]), frozenset({"male"}))
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Coldplay", "boy_group", **ext)]),
            frozenset({"boy_group", "male"}),
        )
        self.assertEqual(
            cats([Act("Blackpink", "girl_group"), Act("Selena Gomez", "female_solo", **ext)]),
            frozenset({"girl_group", "female"}),
        )
        self.assertEqual(
            cats([Act("Rosé", "female_solo"), Act("Bruno Mars", "male_solo", **ext)]),
            frozenset({"female", "male"}),
        )
        self.assertEqual(
            cats([Act("Jung Kook", "male_solo"), Act("Latto", "female_solo", "collaborator", **ext)]),
            frozenset({"male_solo", "female", "male"}),
        )

        # An unresolved guest keeps the lead group's category; an unresolved lead blocks it.
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Mystery Guest", None, "collaborator")]),
            frozenset({"boy_group", "male"}),
        )
        self.assertEqual(
            cats([Act("BTS", "boy_group"), Act("Mystery Lead", None)]),
            frozenset({"male"}),
        )
        self.assertEqual(
            cats([Act("Unknown Main", None, "primary"), Act("IU", "female_solo", "collaborator")]),
            frozenset({"female"}),
        )
        # Collaborator-only acts without a primary act produce empty categories.
        self.assertEqual(cats([Act("San E", "male_solo", "collaborator")]), frozenset())
        self.assertEqual(cats([Act("Mystery Act", None)]), frozenset())
        self.assertEqual(cats([]), frozenset())


class ArtistAliasesActTypeParsingTest(unittest.TestCase):
    def test_classifier_aliases_parse_from_act_types_yaml_without_touching_grouping_aliases(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmpdir / "testgenre_aliases.yaml").write_text(
            "- artist: Twice\n"
            "  aliases:\n"
            "    - NAYEON\n"
            "    - MISAMO\n"
            "- artist: BTS\n"
            "  aliases:\n"
            "    - name: V\n"
            "      performer_only: true\n"
            "      match: ['V', '뷔']\n",
            encoding="utf-8",
        )
        (tmpdir / "testgenre_act_types.yaml").write_text(
            "channels: {}\n"
            "acts:\n"
            "  ENHYPEN: boy_group\n"
            "aliases:\n"
            "  ENHYPEN: ['Enhypens', '엔하이픈']\n"
            "  NAYEON:\n"
            "    anchor: Twice\n"
            "    act_type: female_solo\n"
            "  V:\n"
            "    anchor: BTS\n"
            "    act_type: male_solo\n"
            "    performer_only: true\n"
            "    match: ['V', '뷔']\n",
            encoding="utf-8",
        )
        with mock.patch.object(discovery, "CHANNELS_DIR", tmpdir):
            grouping_rows = discovery.artist_aliases("testgenre")
            classifier_rows = discovery.act_classifier_aliases("testgenre")

        self.assertEqual(
            grouping_rows,
            [
                ("NAYEON", "Twice", ("NAYEON",), False),
                ("MISAMO", "Twice", ("MISAMO",), False),
                ("V", "BTS", ("V", "뷔"), True),
            ],
        )
        self.assertEqual(
            classifier_rows,
            [
                ("ENHYPEN", None, ("Enhypens", "엔하이픈"), False, None),
                ("NAYEON", "Twice", ("NAYEON",), False, "female_solo"),
                ("V", "BTS", ("V", "뷔"), True, "male_solo"),
            ],
        )

    def test_classifier_aliases_reject_invalid_act_type(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmpdir / "testgenre_act_types.yaml").write_text(
            "channels: {}\n"
            "acts: {}\n"
            "aliases:\n"
            "  NAYEON:\n"
            "    anchor: Twice\n"
            "    act_type: bogus_type\n",
            encoding="utf-8",
        )
        with mock.patch.object(discovery, "CHANNELS_DIR", tmpdir):
            with self.assertRaises(ValueError):
                discovery.act_classifier_aliases("testgenre")


class KpopAliasActIdentityTest(unittest.TestCase):
    # kpop_aliases.yaml entries that name the target act itself: other spellings,
    # sub-units charted as the group, and a soloist's other names. Every other
    # alias is a member or sub-unit with its own act in kpop_act_types.yaml.
    SAME_ACT_ALIASES = {
        "MISAMO", "BAEKHYUN", "D.O.", "NCT U", "NCT 2018", "NCT 2020", "NCT 2021", "NCT 2023",
        "NCT DOJAEJUNG", "NCT NEW TEAM", "NCT JNJM", "SISTAR19", "Jus2", "JJ Project",
        "INFINITE H", "INFINITE F", "BTOB 4U", "tripleS AAA", "tripleS Acid Eyes",
        "OH MY GIRL BANHANA", "TXT", "ACE", "SVT", "정서주", "지코", "ADP", "하이라이트", "레인보우",
    }

    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        self.aliases = discovery.artist_aliases("kpop")
        targets = sorted({target for _, target, _, _ in self.aliases} | {"MAMAMOO"})
        for i, name in enumerate(targets):
            add_channel(conn=self.conn, channel_id=f"UC_{i}", genre="kpop", display_name=name, source="wikidata")
        self.conn.execute("UPDATE channels SET act_type = 'boy_group' WHERE act_type IS NULL")
        add_channel(conn=self.conn, channel_id="UC_1thek", genre="kpop", display_name="1theK", source="manual")
        self.conn.execute("UPDATE channels SET is_shared = 1, act_type = NULL WHERE channel_id = 'UC_1thek'")
        self.conn.commit()
        self.classifier = act_classifier.ActClassifier.from_connection(self.conn, genre="kpop")

    def test_every_alias_phrase_resolves_to_the_declared_act(self):
        for name, target, terms, _ in self.aliases:
            for phrase in terms:
                with self.subTest(alias=name, phrase=phrase):
                    act = self.classifier.resolve_act(phrase)
                    self.assertIsNotNone(act)
                    if name in self.SAME_ACT_ALIASES:
                        self.assertEqual(act[0].lower(), target.lower())
                    else:
                        self.assertNotEqual(act[0].lower(), target.lower())
                        self.assertTrue(act[1] in act_classifier._SOLO_ACT_TYPES or act[0] == name, act)

    def test_member_releases_classify_as_the_soloist(self):
        cases = [
            ("디노 (DINO) 'Wait' Official MV", None, "DINO"),
            ('Seungmin "FOR.EVER" | [Stray Kids : SKZ-PLAYER]', "Stray Kids", "SEUNGMIN"),
            ("승민 - 노래 MV", None, "SEUNGMIN"),
            ("[MV] 이창섭, 솔라 (마마무) - 혼자 깨어나도", "1theK", "CHANGSUB"),
            ("이창섭(LEE CHANGSUB) - 'Gone' Official Music Video", "BtoB", "CHANGSUB"),
        ]
        channel_ids = dict(self.conn.execute("SELECT display_name, channel_id FROM channels").fetchall())
        for title, channel, member in cases:
            with self.subTest(title=title):
                result = self.classifier.classify_song(
                    canonical_title=title, video_titles=[title], channel_id=channel_ids.get(channel),
                )
                self.assertEqual(result.acts[0].name, member)
                self.assertEqual(result.acts[0].act_type, "male_solo")
                self.assertNotIn("boy_group", result.categories)


class ActClassifierRealPatternsTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        channels = [
            ("UC_twice", "Twice", "wikidata", 0, "girl_group"),
            ("UC_bp", "Blackpink", "wikidata", 0, "girl_group"),
            ("UC_jennie", "Jennie", "wikidata", 0, "female_solo"),
            ("UC_rose", "Rosé", "wikidata", 0, "female_solo"),
            ("UC_lisa", "Lisa", "manual", 0, "female_solo"),
            ("UC_jisoo", "Jisoo", "wikidata", 0, "female_solo"),
            ("UC_bts", "BTS", "wikidata", 0, "boy_group"),
            ("UC_lsf", "Le Sserafim", "wikidata", 0, "girl_group"),
            ("UC_illit", "Illit", "wikidata", 0, "girl_group"),
            ("UC_katseye", "Katseye", "wikidata", 0, "girl_group"),
            ("UC_psy", "Psy", "wikidata", 0, "male_solo"),
            ("UC_hyuna", "Hyuna", "wikidata", 0, "female_solo"),
            ("UC_iu", "IU", "wikidata", 0, "female_solo"),
            ("UC_gd", "G-Dragon", "wikidata", 0, "male_solo"),
            ("UC_taeyang", "Taeyang", "wikidata", 0, "male_solo"),
            ("UC_phs", "Park Hyo Shin", "wikidata", 0, "male_solo"),
            ("UC_txt", "Tomorrow X Together", "wikidata", 0, "boy_group"),
            ("UC_adp", "ALLDAY PROJECT", "manual", 0, "coed_group"),
            ("UC_kard", "KARD", "wikidata", 0, "coed_group"),
            ("UC_taeyeon", "Taeyeon", "wikidata", 0, "female_solo"),
            ("UC_loopy", "Loopy", "manual", 0, "male_solo"),
            ("UC_gidle", "(G)I-DLE", "wikidata", 0, "girl_group"),
            ("UC_idle", "I-dle", "wikidata", 0, "girl_group"),
            ("UC_winner", "Winner", "wikidata", 0, "boy_group"),
            ("UC_2ne1", "2NE1", "wikidata", 0, "girl_group"),
            ("UC_bigbang", "BigBang", "wikidata", 0, "boy_group"),
            ("UC_kiof", "Kiss of Life", "wikidata", 0, "girl_group"),
            ("UC_natty", "Natty", "wikidata", 0, "female_solo"),
            ("UC_fx", "f(x)", "wikidata", 0, "girl_group"),
            ("UC_highlight", "Highlight", "wikidata", 0, "boy_group"),
            ("UC_akmu", "AKMU", "wikidata", 0, "coed_group"),
            ("UC_pristin", "Pristin", "wikidata", 0, "girl_group"),
            ("UC_jin", "JIN", "wikidata", 0, "female_solo"),
            ("UC_sane", "San E", "manual", 0, "male_solo"),
            ("UC_jaypark", "Jay Park", "wikidata", 0, "male_solo"),
            ("UC_leehi", "Lee Hi", "wikidata", 0, "female_solo"),
            ("UC_soyou", "Soyou", "wikidata", 0, "female_solo"),
            ("UC_ericnam", "Eric Nam", "wikidata", 0, "male_solo"),
            ("UC_wendy", "Wendy", "wikidata", 0, "female_solo"),
            ("UC_nct", "NCT", "wikidata", 0, "boy_group"),
            ("UC_aoa", "AOA", "wikidata", 0, "girl_group"),
            ("UC_itzy", "Itzy", "wikidata", 0, "girl_group"),
            ("UC_exo", "EXO", "wikidata", 0, "boy_group"),
            ("UC_jyp", "JYP Entertainment", "manual", 1, None),
            ("UC_smtown", "SMTOWN", "manual", 1, None),
            ("UC_1thek", "1theK", "manual", 1, None),
            ("UC_tbl", "THEBLACKLABEL", "manual", 1, None),
            ("UC_sony", "Sony Pictures Animation", "manual_video", 0, None),
        ]
        for cid, name, source, is_shared, act_type in channels:
            add_channel(conn=self.conn, channel_id=cid, genre="kpop", display_name=name, source=source)
            self.conn.execute(
                "UPDATE channels SET is_shared = ?, act_type = ? WHERE channel_id = ?",
                (is_shared, act_type, cid),
            )
        self.conn.commit()
        self.classifier = act_classifier.ActClassifier.from_connection(self.conn, genre="kpop")

    def test_soloists_on_group_channels_override_channel_act_type(self):
        # NAYEON on TWICE channel -> female_solo, not girl_group.
        nayeon = self.classifier.classify_song(
            canonical_title='NAYEON "POP!" M/V',
            channel_id="UC_twice",
            channel_display_name="Twice",
            channel_act_type="girl_group",
        )
        self.assertEqual(nayeon.source, "credited")
        self.assertEqual([(a.name, a.act_type) for a in nayeon.acts], [("NAYEON", "female_solo")])
        self.assertEqual(nayeon.categories, frozenset({"female_solo", "female"}))

        # JENNIE and LISA releases uploaded on BLACKPINK channel -> female_solo.
        jennie = self.classifier.classify_song(
            canonical_title="JENNIE - 'SOLO' M/V",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(jennie.categories, frozenset({"female_solo", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in jennie.acts], [("Jennie", "female_solo")])

        lisa = self.classifier.classify_song(
            canonical_title="LISA - 'MONEY' DANCE PRACTICE VIDEO",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(lisa.categories, frozenset({"female_solo", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in lisa.acts], [("Lisa", "female_solo")])

        # j-hope and V on BTS channel -> male_solo.
        jhope = self.classifier.classify_song(
            canonical_title="j-hope ‘MONA LISA’ Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(jhope.categories, frozenset({"male_solo", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in jhope.acts], [("j-hope", "male_solo")])

        v_solo = self.classifier.classify_song(
            canonical_title="V 'Love Me Again' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(v_solo.categories, frozenset({"male_solo", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in v_solo.acts], [("V", "male_solo")])

    def test_coed_groups_and_aliases(self):
        adp = self.classifier.classify_song(
            canonical_title="ADP - 'FAMOUS' Official MV",
            channel_id="UC_tbl",
            channel_display_name="THEBLACKLABEL",
            channel_is_shared=True,
        )
        self.assertEqual(adp.source, "credited")
        self.assertEqual([(a.name, a.act_type) for a in adp.acts], [("ALLDAY PROJECT", "coed_group")])
        self.assertEqual(adp.categories, frozenset({"female", "male"}))

        txt = self.classifier.classify_song(
            canonical_title="TXT (투모로우바이투게더) 'Sugar Rush Ride' Official MV",
            channel_id="UC_txt",
            channel_display_name="Tomorrow X Together",
            channel_act_type="boy_group",
        )
        self.assertEqual([(a.name, a.act_type) for a in txt.acts], [("Tomorrow X Together", "boy_group")])
        self.assertEqual(txt.categories, frozenset({"boy_group", "male"}))

    def test_cross_gender_and_same_gender_collabs(self):
        apt = self.classifier.classify_song(
            canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
            channel_id="UC_rose",
            channel_display_name="Rosé",
            channel_act_type="female_solo",
        )
        self.assertEqual(apt.categories, frozenset({"female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in apt.acts],
            [("Rosé", "female_solo", "primary"), ("Bruno Mars", "male_solo", "primary")],
        )

        # Cross-gender group + featured soloist with "of BTS" affiliation.
        spaghetti = self.classifier.classify_song(
            canonical_title="LE SSERAFIM (르세라핌) 'SPAGHETTI (feat. j-hope of BTS)' OFFICIAL MV",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual(spaghetti.categories, frozenset({"girl_group", "female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in spaghetti.acts],
            [("Le Sserafim", "girl_group", "primary"), ("j-hope", "male_solo", "collaborator")],
        )

        # Boy group + featured female soloist stays a boy group song.
        bwl = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) '작은 것들을 위한 시 (Boy With Luv) (feat. Halsey)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(bwl.categories, frozenset({"boy_group", "female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in bwl.acts],
            [("BTS", "boy_group", "primary"), ("Halsey", "female_solo", "collaborator")],
        )

        # The same pair co-billed as leads is no boy group song.
        bts_x_halsey = self.classifier.classify_song(
            canonical_title="BTS X Halsey - 'Test Song' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(bts_x_halsey.categories, frozenset({"female", "male"}))
        self.assertEqual(
            [(a.name, a.role) for a in bts_x_halsey.acts],
            [("BTS", "primary"), ("Halsey", "primary")],
        )

        # Two female soloists collaborating -> female only, NOT female_solo.
        extral = self.classifier.classify_song(
            canonical_title="JENNIE, Doechii - ExtraL (Official Video)",
            channel_id="UC_jennie",
            channel_display_name="Jennie",
            channel_act_type="female_solo",
        )
        self.assertEqual(extral.categories, frozenset({"female"}))
        self.assertEqual(len(extral.acts), 2)

        # A soloist with inline feat. guests stays a solo song.
        born_again = self.classifier.classify_song(
            canonical_title="LISA - BORN AGAIN feat. Doja Cat & RAYE (Official Music Video)",
            channel_id="UC_lisa",
            channel_display_name="Lisa",
            channel_act_type="female_solo",
        )
        self.assertEqual(born_again.categories, frozenset({"female_solo", "female"}))
        self.assertEqual(len(born_again.acts), 3)

        # A male soloist featuring a male soloist stays a male solo song.
        that_that = self.classifier.classify_song(
            canonical_title="PSY - 'That That (prod. & feat. SUGA of BTS)' MV",
            channel_id="UC_psy",
            channel_display_name="Psy",
            channel_act_type="male_solo",
        )
        self.assertEqual(that_that.categories, frozenset({"male_solo", "male"}))
        self.assertEqual(
            [(a.name, a.act_type) for a in that_that.acts],
            [("Psy", "male_solo"), ("SUGA", "male_solo")],
        )

        # Three girl groups -> girl_group + female.
        iconic = self.classifier.classify_song(
            canonical_title="LE SSERAFIM (르세라핌) x ILLIT (아일릿) x KATSEYE (캣츠아이) 'ICONIC BY MISTAKE' Official MV",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual(iconic.categories, frozenset({"girl_group", "female"}))
        self.assertEqual(len(iconic.acts), 3)

        # Nested parentheses inside Feat. (Loopy + SOYEON ((G)I-DLE)) on shared SMTOWN channel.
        dessert = self.classifier.classify_song(
            canonical_title="HYO 효연 ‘DESSERT (Feat. Loopy, SOYEON ((G)I-DLE))’ MV",
            channel_id="UC_smtown",
            channel_display_name="SMTOWN",
            channel_is_shared=True,
        )
        self.assertEqual(dessert.categories, frozenset({"female_solo", "female", "male"}))
        self.assertNotIn("(G)I-DLE", [a.name for a in dessert.acts])

        # Hangul soloist with parenthetical group affiliation does not inherit group type.
        shake = self.classifier.classify_song(
            canonical_title="AMBER 엠버 'SHAKE THAT BRASS (Feat. 태연 (소녀시대))' MV",
            channel_id="UC_smtown",
            channel_display_name="SMTOWN",
            channel_is_shared=True,
        )
        self.assertEqual(shake.categories, frozenset({"female_solo", "female"}))
        self.assertEqual(
            [(a.name, a.act_type) for a in shake.acts],
            [("AMBER", "female_solo"), ("Taeyeon", "female_solo")],
        )

        # Mixed Hangul + Latin outer with English gloss in parens resolves to co-ed Triple H.
        triple_h = self.classifier.classify_song(
            canonical_title="트리플 H(Triple H) - '365 FRESH' Official Music Video",
            channel_id="UC_smtown",
            channel_display_name="SMTOWN",
            channel_is_shared=True,
        )
        self.assertEqual(triple_h.categories, frozenset({"female", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in triple_h.acts], [("Triple H", "coed_group")])

        # Non-artist brand collaboration partner is ignored.
        pubg = self.classifier.classify_song(
            canonical_title="BLACKPINK X PUBG MOBILE - 'Ready For Love' M/V",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(pubg.categories, frozenset({"girl_group", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in pubg.acts], [("Blackpink", "girl_group")])

    def test_multi_video_preference_and_noise_exclusion(self):
        # Seven: canonical title is Stage CAM without feat. Latto, but Official MV has it.
        seven = self.classifier.classify_song(
            canonical_title="정국 (Jung Kook) ‘Seven’ Stage CAM @ The One Show",
            video_titles=[
                "정국 (Jung Kook) 'Seven (feat. Latto)' Official MV",
                "정국 (Jung Kook) ‘Seven’ Stage CAM @ The One Show",
            ],
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(seven.categories, frozenset({"male_solo", "female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type) for a in seven.acts],
            [("Jung Kook", "male_solo"), ("Latto", "female_solo")],
        )

        # Yet To Come (feat. #MyBTStory): hashtag is ignored.
        ytc = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) 'Yet To Come' (feat. #MyBTStory) MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(ytc.categories, frozenset({"boy_group", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in ytc.acts], [("BTS", "boy_group")])

        # Remix credit and song-title punctuation do not create false collaborators.
        mic_drop = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) 'MIC Drop (Steve Aoki Remix)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(mic_drop.categories, frozenset({"boy_group", "male"}))

        pwf = self.classifier.classify_song(
            canonical_title="BLACKPINK - '불장난 (PLAYING WITH FIRE)' M/V",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(pwf.categories, frozenset({"girl_group", "female"}))

        more_and_more = self.classifier.classify_song(
            canonical_title='TWICE "MORE & MORE" M/V',
            channel_id="UC_twice",
            channel_display_name="Twice",
            channel_act_type="girl_group",
        )
        self.assertEqual(more_and_more.categories, frozenset({"girl_group", "female"}))

        # No primary artist in title -> channel fallback for primary, feat. still parsed.
        unforgiven = self.classifier.classify_song(
            canonical_title="‘UNFORGIVEN (feat. Nile Rodgers)’ Stage Cam @ BlizzCon 2023",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual(unforgiven.categories, frozenset({"girl_group", "female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type) for a in unforgiven.acts],
            [("Le Sserafim", "girl_group"), ("Nile Rodgers", "male_solo")],
        )

    def test_shared_label_manual_video_and_unresolved(self):
        xdh = self.classifier.classify_song(
            canonical_title='Xdinary Heroes "Happy Death Day" M/V',
            channel_id="UC_jyp",
            channel_display_name="JYP Entertainment",
            channel_is_shared=True,
        )
        self.assertEqual(xdh.source, "credited")
        self.assertEqual(xdh.categories, frozenset({"boy_group", "male"}))

        moonlight = self.classifier.classify_song(
            canonical_title='TWICE Pre-release english track "MOONLIGHT SUNRISE" M/V',
            channel_id="UC_jyp",
            channel_display_name="JYP Entertainment",
            channel_is_shared=True,
        )
        self.assertEqual(moonlight.source, "credited")
        self.assertEqual(moonlight.categories, frozenset({"girl_group", "female"}))

        # Manual video on Sony Pictures Animation resolved from kpop_manual_videos.yaml.
        golden = self.classifier.classify_song(
            canonical_title='“Golden” Official Lyric Video | KPop Demon Hunters | Sony Animation',
            video_ids=["yebNIHKAC4A"],
            channel_id="UC_sony",
            channel_display_name="Sony Pictures Animation",
            channel_act_type=None,
        )
        self.assertEqual(golden.source, "manual_video")
        self.assertEqual(golden.categories, frozenset({"girl_group", "female"}))

        # Channel fallback when title has no artist name at all on a non-shared channel.
        fallback = self.classifier.classify_song(
            canonical_title="Mystery Track (Official Audio)",
            channel_id="UC_iu",
            channel_display_name="IU",
            channel_act_type="female_solo",
        )
        self.assertEqual(fallback.source, "channel_fallback")
        self.assertEqual(fallback.categories, frozenset({"female_solo", "female"}))

        # Shared channel song with unknown artist stays unresolved.
        unresolved = self.classifier.classify_song(
            canonical_title="[MV] Totally Unknown Indie Act _ Mystery Song",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(unresolved.source, "unresolved")
        self.assertEqual(unresolved.categories, frozenset())

    def test_credited_acts_collab_attribution_modes(self):
        all_acts = self.classifier.credited_acts(
            canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
            channel_id="UC_rose",
            channel_display_name="Rosé",
            channel_act_type="female_solo",
        )
        self.assertEqual(
            [(a.name, a.act_type) for a in all_acts],
            [("Rosé", "female_solo"), ("Bruno Mars", "male_solo")],
        )

        primary_only = self.classifier.credited_acts(
            canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
            channel_id="UC_rose",
            channel_display_name="Rosé",
            channel_act_type="female_solo",
            collab_attribution="primary_only",
        )
        self.assertEqual([(a.name, a.act_type) for a in primary_only], [("Rosé", "female_solo")])

        with self.assertRaises(ValueError):
            self.classifier.credited_acts(
                canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
                collab_attribution="invalid_mode",
            )

    def test_unknown_member_on_group_channel_never_credits_group(self):
        cases = [
            ("MINO(송민호) - '아낙네 (FIANCÉ)' M/V", "UC_winner", "Winner", "boy_group", frozenset({"male"})),
            ("DARA - KISS M/V", "UC_2ne1", "2NE1", "girl_group", frozenset({"female"})),
            ("T.O.P - DOOM DADA M/V", "UC_bigbang", "BigBang", "boy_group", frozenset({"male"})),
            ("Rap Monster 'Do You' MV", "UC_bts", "BTS", "boy_group", frozenset({"male"})),
            ("우기(YUQI) - 'FREAK' Official Music Video", "UC_idle", "I-dle", "girl_group", frozenset({"female"})),
            ("민니(MINNIE) - 'HER' Official Music Video", "UC_idle", "I-dle", "girl_group", frozenset({"female"})),
        ]
        for title, cid, ch_name, ch_type, expected_cats in cases:
            with self.subTest(title=title):
                res = self.classifier.classify_song(
                    canonical_title=title,
                    channel_id=cid,
                    channel_display_name=ch_name,
                    channel_act_type=ch_type,
                )
                self.assertEqual(res.categories, expected_cats)
                self.assertNotIn(ch_name, [a.name for a in res.acts])

        # Named member solo tag inside group-channel song title resolves to the member, not the group.
        natty_solo = self.classifier.classify_song(
            canonical_title="[MV] KISS OF LIFE _ Sugarcoat (NATTY Solo)",
            video_titles=["KISS OF LIFE (키스오브라이프) 'Sugarcoat (NATTY Solo)' MV"],
            channel_id="UC_kiof",
            channel_display_name="Kiss of Life",
            channel_act_type="girl_group",
        )
        self.assertEqual(natty_solo.categories, frozenset({"female_solo", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in natty_solo.acts], [("Natty", "female_solo")])

        # Unknown member slot on a co-ed group channel implies no gender.
        coed_unknown = self.classifier.classify_song(
            canonical_title="Unknown Member - 'Solo Track' MV",
            channel_id="UC_akmu",
            channel_display_name="AKMU",
            channel_act_type="coed_group",
        )
        self.assertEqual(coed_unknown.categories, frozenset())
        self.assertEqual(coed_unknown.source, "unresolved")

        # Former name, parenthesized name, and 'of' name stay credited to their groups.
        beast = self.classifier.classify_song(
            canonical_title="BEAST - 'FICTION' (Official Music Video)",
            channel_id="UC_highlight",
            channel_display_name="Highlight",
            channel_act_type="boy_group",
        )
        self.assertEqual(beast.source, "credited")
        self.assertEqual(beast.categories, frozenset({"boy_group", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in beast.acts], [("Highlight", "boy_group")])

        fx = self.classifier.classify_song(
            canonical_title="f(x) 에프엑스 'Electric Shock' MV",
            channel_id="UC_fx",
            channel_display_name="f(x)",
            channel_act_type="girl_group",
        )
        self.assertEqual(fx.source, "credited")
        self.assertEqual(fx.categories, frozenset({"girl_group", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in fx.acts], [("f(x)", "girl_group")])

        kiof = self.classifier.classify_song(
            canonical_title="[MV] KISS OF LIFE _ Sticky",
            channel_id="UC_kiof",
            channel_display_name="Kiss of Life",
            channel_act_type="girl_group",
        )
        self.assertEqual(kiof.source, "credited")
        self.assertEqual(kiof.categories, frozenset({"girl_group", "female"}))

    def test_unknown_main_with_known_feat_never_sets_strict_solo_or_group(self):
        hyoyeon = self.classifier.classify_song(
            canonical_title="HYOYEON 효연 'Wannabe (Feat. San E)' MV",
            channel_id="UC_smtown",
            channel_display_name="SMTOWN",
            channel_is_shared=True,
        )
        self.assertEqual(hyoyeon.categories, frozenset({"male"}))
        self.assertEqual(hyoyeon.acts[0].role, "primary")
        self.assertIsNone(hyoyeon.acts[0].act_type)

        kdr = self.classifier.classify_song(
            canonical_title="[MV] KIM DONG RYUL(김동률) _ Fairy tale(동화) (Feat. IU(아이유))",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(kdr.categories, frozenset({"female"}))
        self.assertEqual(kdr.acts[0].role, "primary")
        self.assertIsNone(kdr.acts[0].act_type)

        feat_without_slot = self.classifier.classify_song(
            canonical_title="'Mystery Song (Feat. IU)' Official MV",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(feat_without_slot.categories, frozenset())
        self.assertEqual(feat_without_slot.source, "unresolved")

    def test_same_name_act_collisions_and_anchor_alias_precedence(self):
        # BTS Jin resolves as male_solo on BTS channel and shared channels, never female_solo JIN.
        bts_jin = self.classifier.classify_song(
            canonical_title="진 (Jin) 'The Astronaut' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(bts_jin.categories, frozenset({"male_solo", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in bts_jin.acts], [("Jin", "male_solo")])

        # Standalone female soloist JIN keeps female_solo.
        female_jin = self.classifier.classify_song(
            canonical_title="[MV] JIN _ Gone",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(female_jin.categories, frozenset({"female_solo", "female"}))
        self.assertEqual([(a.name, a.act_type) for a in female_jin.acts], [("JIN", "female_solo")])

        # AOA JIMIN must not collide with BTS Jimin.
        aoa_jimin = self.classifier.classify_song(
            canonical_title="[MV] JIMIN (AOA) (지민 (AOA)) _ Hey",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertNotIn("Jimin", [a.name for a in aoa_jimin.acts])
        self.assertNotIn("male_solo", aoa_jimin.categories)

        aoa_jimin_2 = self.classifier.classify_song(
            canonical_title="[MV] JIMIN(지민) (AOA) _ Hallelujah(할렐루야) MUSIC FASHION FILM",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertNotIn("Jimin", [a.name for a in aoa_jimin_2.acts])
        self.assertNotIn("male_solo", aoa_jimin_2.categories)

        # PRISTIN V must not collide with BTS V.
        pristin_v = self.classifier.classify_song(
            canonical_title="[MV] PRISTIN V(프리스틴 V) _ Get It(네 멋대로)",
            video_titles=[
                "[M/V] PRISTIN V(프리스틴 V) - 네 멋대로(Get It)",
                "[MV] PRISTIN V(프리스틴 V) _ Get It(네 멋대로)",
            ],
            channel_id="UC_pristin",
            channel_display_name="Pristin",
            channel_act_type="girl_group",
        )
        self.assertNotIn("V", [a.name for a in pristin_v.acts])
        self.assertNotIn("male_solo", pristin_v.categories)
        self.assertNotIn("male", pristin_v.categories)

        # performer_only alias V does not match inside a feat. credit on an unrelated channel.
        feat_v = self.classifier.classify_song(
            canonical_title="IU 'Test Track (feat. V)' Official MV",
            channel_id="UC_iu",
            channel_display_name="IU",
            channel_act_type="female_solo",
        )
        self.assertNotIn(("V", "male_solo"), [(a.name, a.act_type) for a in feat_v.acts])

    def test_act_name_containing_of_resolves_before_cut(self):
        resolved = self.classifier.resolve_act("KISS OF LIFE")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[:2], ("Kiss of Life", "girl_group"))

        shared_kiof = self.classifier.classify_song(
            canonical_title="[MV] KISS OF LIFE _ Sticky",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(shared_kiof.source, "credited")
        self.assertEqual(shared_kiof.categories, frozenset({"girl_group", "female"}))

    def test_same_gender_group_and_solo_collab_rules(self):
        ice_cream = self.classifier.classify_song(
            canonical_title="BLACKPINK - 'Ice Cream (with Selena Gomez)' M/V",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(ice_cream.categories, frozenset({"girl_group", "female"}))

        make_it_right = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) 'Make It Right (feat. Lauv)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(make_it_right.categories, frozenset({"boy_group", "male"}))

        three_d = self.classifier.classify_song(
            canonical_title="정국 (Jung Kook) '3D (feat. Jack Harlow)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(three_d.categories, frozenset({"male_solo", "male"}))

    def test_canonical_act_dedup_tracked_flag_and_anchor_primary_ordering(self):
        ootg = self.classifier.classify_song(
            canonical_title="The Weeknd, JENNIE & Lily Rose Depp - One Of The Girls (Official Audio)",
            channel_id="UC_jennie",
            channel_display_name="Jennie",
            channel_act_type="female_solo",
        )
        self.assertEqual(
            [(a.name, a.role, a.tracked) for a in ootg.acts],
            [
                ("Jennie", "primary", True),
                ("The Weeknd", "primary", False),
                ("Lily-Rose Depp", "primary", False),
            ],
        )
        self.assertEqual(
            [a.name for a in act_classifier.credited_acts(ootg, collab_attribution="primary_only")],
            ["Jennie"],
        )

        my_universe = self.classifier.classify_song(
            canonical_title="Coldplay X BTS - My Universe (Official Video)",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(
            [(a.name, a.role, a.tracked) for a in my_universe.acts],
            [("BTS", "primary", True), ("Coldplay", "primary", False)],
        )
        # Coldplay is an external act: BTS gives the song its boy group category.
        self.assertEqual([a.external for a in my_universe.acts], [False, True])
        self.assertEqual(my_universe.categories, frozenset({"boy_group", "male"}))

        kiss_make_up = self.classifier.classify_song(
            canonical_title="Dua Lipa & BLACKPINK - Kiss and Make Up (Official Audio)",
            channel_id="UC_bp",
            channel_display_name="Blackpink",
            channel_act_type="girl_group",
        )
        self.assertEqual(
            [(a.name, a.role, a.tracked) for a in kiss_make_up.acts],
            [("Blackpink", "primary", True), ("Dua Lipa", "primary", False)],
        )
        self.assertEqual(kiss_make_up.categories, frozenset({"girl_group", "female"}))

        # Alternate spellings canonicalize and dedupe by act.
        self.assertEqual(self.classifier.resolve_act("박재범")[:2], ("Jay Park", "male_solo"))
        self.assertEqual(self.classifier.resolve_act("소유")[:2], ("Soyou", "female_solo"))
        self.assertEqual(self.classifier.resolve_act("에릭남")[:2], ("Eric Nam", "male_solo"))
        self.assertEqual(self.classifier.resolve_act("GD")[:2], ("G-Dragon", "male_solo"))
        self.assertEqual(self.classifier.resolve_act("이하이")[:2], ("Lee Hi", "female_solo"))
        self.assertEqual(self.classifier.resolve_act("웬디")[:2], ("Wendy", "female_solo"))
        self.assertEqual(self.classifier.resolve_act("재현")[:2], ("JAEHYUN", "male_solo"))
        self.assertEqual(self.classifier.resolve_act("창모")[:2], ("Changmo", "male_solo"))

        changmo_dedup = self.classifier.classify_song(
            canonical_title="박재범 (Jay Park) - Test (Feat. Changmo)(테스트 (Feat. 창모))",
            channel_id="UC_jaypark",
            channel_display_name="Jay Park",
            channel_act_type="male_solo",
        )
        self.assertEqual(
            [(a.name, a.tracked) for a in changmo_dedup.acts],
            [("Jay Park", True), ("Changmo", False)],
        )

    def test_feat_credit_comes_only_from_best_ranked_title(self):
        # A guest remix sibling must not inject its feat. credit into the studio MV song.
        butter = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) 'Butter' Official MV",
            video_titles=[
                "BTS (방탄소년단) 'Butter' Official MV",
                "BTS (방탄소년단) 'Butter (feat. Megan Thee Stallion)' Official Visualizer (Remix)",
            ],
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(butter.categories, frozenset({"boy_group", "male"}))
        self.assertEqual([a.name for a in butter.acts], ["BTS"])

        # Unspaced '&' duo collab and '(Duet with ...)' block strict solo; subunit Korean gloss stays group.
        ping_pong = self.classifier.classify_song(
            canonical_title="[HyunA&DAWN] 'PING PONG' MV",
            channel_id="UC_hyuna",
            channel_display_name="Hyuna",
            channel_act_type="female_solo",
        )
        self.assertEqual(ping_pong.categories, frozenset({"female"}))

        duet = self.classifier.classify_song(
            canonical_title='PSY "When We Disco (Duet with UnknownGuest)" M/V',
            channel_id="UC_psy",
            channel_display_name="Psy",
            channel_act_type="male_solo",
        )
        self.assertEqual(duet.categories, frozenset({"male"}))

        djj = self.classifier.classify_song(
            canonical_title="NCT DOJAEJUNG 엔시티 도재정 'Perfume' MV",
            channel_id="UC_nct",
            channel_display_name="NCT",
            channel_act_type="boy_group",
        )
        self.assertEqual(djj.categories, frozenset({"boy_group", "male"}))
        self.assertEqual([(a.name, a.act_type) for a in djj.acts], [("NCT", "boy_group")])


class AuditActsAndCliTest(unittest.TestCase):
    def test_audit_acts_counts_and_read_only_cli(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_path = tmpdir / ".registry_working.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", db_path))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))
        self.enterContext(mock.patch.object(
            discovery, "act_debut_year_overrides", return_value={"Twice": 2015, "Xdinary Heroes": 2021},
        ))

        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_twice", "kpop", "Twice", "wikidata")
            add_channel(conn, "UC_adp", "kpop", "ALLDAY PROJECT", "manual")
            add_channel(conn, "UC_jyp", "kpop", "JYP Entertainment", "manual")
            add_channel(conn, "UC_1thek", "kpop", "1theK", "manual")
            conn.execute("UPDATE channels SET act_type = 'girl_group' WHERE channel_id = 'UC_twice'")
            conn.execute("UPDATE channels SET act_type = 'coed_group' WHERE channel_id = 'UC_adp'")
            conn.execute("UPDATE channels SET is_shared = 1 WHERE channel_id IN ('UC_jyp', 'UC_1thek')")

            _add_song(conn, "UC_twice", 'TWICE "FANCY" M/V')
            _add_song(conn, "UC_twice", 'NAYEON "POP!" M/V')
            _add_song(conn, "UC_adp", "ALLDAY PROJECT 'FAMOUS' Official MV")
            _add_song(conn, "UC_jyp", 'Xdinary Heroes "Happy Death Day" M/V')
            _add_song(conn, "UC_1thek", "[MV] Unknown Indie Trio _ No Match Song")
            add_channel(conn, "UC_iu", "kpop", "IU", "wikidata")
            conn.execute("UPDATE channels SET act_type = 'female_solo' WHERE channel_id = 'UC_iu'")
            _add_song(conn, "UC_1thek", "[MV] KIM DONG RYUL(김동률) _ Fairy tale(동화) (Feat. IU(아이유))")
            conn.commit()

        before_bytes = db_path.read_bytes()

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as ro_conn:
            ro_conn.row_factory = sqlite3.Row
            audit = act_classifier.audit_acts(ro_conn, genres=["kpop"])

        kpop = audit["kpop"]
        self.assertEqual(kpop["total_songs"], 6)
        self.assertEqual(kpop["classified_songs"] + kpop["unresolved_total"], kpop["total_songs"])
        self.assertEqual(kpop["classified_songs"], 5)
        self.assertEqual(kpop["unresolved_total"], 1)
        self.assertEqual(kpop["unresolved_shared"], 1)
        self.assertEqual(kpop["category_counts"]["girl_group"], 1)
        self.assertEqual(kpop["category_counts"]["boy_group"], 1)
        self.assertEqual(kpop["category_counts"]["female_solo"], 1)
        self.assertEqual(kpop["category_counts"]["male_solo"], 0)
        self.assertEqual(kpop["category_counts"]["female"], 4)
        self.assertEqual(kpop["category_counts"]["male"], 2)
        self.assertEqual(len(kpop["unresolved_shared_sample"]), 1)

        with mock.patch("sys.argv", ["run.py", "audit-acts", "--genre", "kpop"]), \
             redirect_stdout(io.StringIO()) as out:
            run.main()

        output = out.getvalue()
        self.assertIn("kpop", output)
        self.assertIn("girl_group", output)
        self.assertIn("unresolved", output.lower())
        self.assertEqual(db_path.read_bytes(), before_bytes)

    def _debut_audit_db(self) -> Path:
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_path = tmpdir / ".registry_working.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", db_path))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))
        self.enterContext(mock.patch.object(
            discovery, "act_debut_year_overrides",
            return_value={"Aurora Girls": 2016, "Echo Crew": 2020, "Faded Group": 2014},
        ))
        self.enterContext(mock.patch.object(
            discovery, "act_classifier_aliases", return_value=[("Echo Crew", None, ("Echo Crews",))],
        ))
        channels = [
            ("UC_a", "Aurora Girls", "wikidata", "Q101", "girl_group", [400]),
            ("UC_a2", "Aurora Girls+", "wikidata", "Q106", "girl_group", []),
            ("UC_b", "Beacon Boys", "wikidata", "Q102", "boy_group", [300, 200]),
            ("UC_c", "Comet Girls", "manual", None, "girl_group", [900]),
            ("UC_d", "Dawn", "wikidata", "Q104", "female_solo", [5000]),
            ("UC_e", "Echo Crews", "wikidata", "Q105", "boy_group", [100]),
        ]
        with closing(db.get_connection()) as conn:
            for cid, name, source, qid, act_type, views in channels:
                add_channel(conn, cid, "kpop", name, source)
                conn.execute(
                    "UPDATE channels SET source_ref = ?, act_type = ? WHERE channel_id = ?", (qid, act_type, cid),
                )
                for i, count in enumerate(views):
                    song_id = _add_song(conn, cid, f"{name} 'Song {i}' MV")
                    conn.execute(
                        "INSERT INTO view_snapshots (video_id, snapshot_date, views) VALUES (?, '2026-12-01', ?)",
                        (f"vid_{song_id}", count),
                    )
            conn.commit()
        return db_path

    @staticmethod
    def _time_claim(year: int, *, rank: str = "normal", precision: int = 11) -> dict:
        return {
            "rank": rank,
            "mainsnak": {"datavalue": {"value": {"time": f"+{year}-03-01T00:00:00Z", "precision": precision}}},
        }

    def test_audit_lists_undated_group_acts_by_views_and_wikidata_disagreements(self):
        db_path = self._debut_audit_db()
        entities = {
            "Q101": {"claims": {"P571": [self._time_claim(2015)]}},
            "Q102": {"claims": {"P571": [self._time_claim(2019)]}},
            "Q105": {"claims": {"P571": [self._time_claim(2020)]}},
        }
        fetch = self.enterContext(mock.patch.object(wikidata, "_fetch_entities_chunked", return_value=entities))

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as ro_conn:
            ro_conn.row_factory = sqlite3.Row
            offline = act_classifier.audit_acts(ro_conn, genres=["kpop"])["kpop"]
            fetch.assert_not_called()
            kpop = act_classifier.audit_acts(
                ro_conn, genres=["kpop"], wikidata_years=wikidata.fetch_start_years,
            )["kpop"]

        self.assertEqual(offline["status"], "undated_group_acts")
        self.assertEqual([a["name"] for a in offline["undated_group_acts"]], ["Comet Girls", "Beacon Boys"])
        self.assertEqual(offline["debut_year_conflicts"], [])
        self.assertEqual(sorted(fetch.call_args.args[0]), ["Q101", "Q102", "Q105"])
        comet, beacon = kpop["undated_group_acts"]
        self.assertEqual(
            beacon,
            {"name": "Beacon Boys", "act_type": "boy_group", "songs": 2, "views": 500,
             "qid": "Q102", "wikidata_year": 2019},
        )
        self.assertEqual((comet["views"], comet["qid"], comet["wikidata_year"]), (900, None, None))
        self.assertEqual(
            kpop["debut_year_conflicts"],
            [{"name": "Aurora Girls", "year": 2016, "qid": "Q101", "wikidata_year": 2015}],
        )
        report_text = act_classifier.format_audit_report({"kpop": kpop})
        self.assertIn("girl_group", report_text)
        self.assertLess(report_text.index("Comet Girls"), report_text.index("Beacon Boys"))
        self.assertIn("Aurora Girls: debut_years 2016, Wikidata 2015 (Q101)", report_text)

        with mock.patch("sys.argv", ["run.py", "audit-acts", "--genre", "kpop", "--wikidata"]), \
             redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as cm:
                run.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("Beacon Boys", out.getvalue())
        self.assertEqual(fetch.call_count, 2)

    def test_fetch_start_years_reads_dated_non_deprecated_claims(self):
        entities = {
            "Q1": {"claims": {"P571": [self._time_claim(2010, rank="deprecated"), self._time_claim(2012)]}},
            "Q2": {"claims": {"P571": [{"rank": "normal", "mainsnak": {"snaktype": "novalue"}},
                                       self._time_claim(2010, precision=8)]}},
            "Q3": {"missing": ""},
            "Q4": {"claims": {"P2031": [self._time_claim(2019)]}},
            "Q5": {"claims": {"P571": [self._time_claim(2016)], "P2031": [self._time_claim(2014)]}},
        }
        with mock.patch.object(wikidata, "_fetch_entities_chunked", return_value=entities) as fetch:
            self.assertEqual(
                wikidata.fetch_start_years(["Q1", "Q2", "Q3", "Q4", "Q5", "Q1", "bad"]),
                {"Q1": 2012, "Q4": 2019, "Q5": 2016},
            )
        fetch.assert_called_once_with(["Q1", "Q2", "Q3", "Q4", "Q5"])
        with mock.patch.object(wikidata, "_fetch_entities_chunked") as fetch:
            self.assertEqual(wikidata.fetch_start_years([]), {})
        fetch.assert_not_called()

    def test_audit_acts_works_read_only_on_legacy_db_without_act_type_column(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_path = tmpdir / "legacy.db"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.executescript(db._SCHEMA)
            conn.execute("ALTER TABLE videos ADD COLUMN song_id INTEGER REFERENCES songs(song_id)")
            conn.execute(
                "INSERT INTO channels (channel_id, genre, display_name, source, added_date, is_shared) "
                "VALUES ('UC_adp', 'kpop', 'ALLDAY PROJECT', 'manual', '2026-01-01', 0)"
            )
            _add_song(conn, "UC_adp", "ALLDAY PROJECT 'FAMOUS' Official MV")
            conn.commit()
        before_bytes = db_path.read_bytes()

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as ro_conn:
            ro_conn.row_factory = sqlite3.Row
            audit = act_classifier.audit_acts(ro_conn, genres=["kpop"])

        self.assertEqual(audit["kpop"]["status"], "missing_act_types")
        self.assertIn("act_type", audit["kpop"]["error"])
        self.assertEqual(db_path.read_bytes(), before_bytes)


class ClassifierTitleShapeSpellingAndAuditRegressionTest(unittest.TestCase):
    def setUp(self):
        self.conn = make_db()
        self.addCleanup(self.conn.close)
        channels = [
            ("UC_exo", "EXO", "wikidata", 0, "boy_group"),
            ("UC_luna", "Luna", "wikidata", 0, "female_solo"),
            ("UC_amber", "Amber Liu", "wikidata", 0, "female_solo"),
            ("UC_taeyeon", "Taeyeon", "wikidata", 0, "female_solo"),
            ("UC_melomance", "MeloMance", "wikidata", 0, "boy_group"),
            ("UC_cnblue", "CNBLUE", "wikidata", 0, "boy_group"),
            ("UC_juniel", "Juniel", "wikidata", 0, "female_solo"),
            ("UC_svt", "Seventeen", "wikidata", 0, "boy_group"),
            ("UC_itzy", "Itzy", "wikidata", 0, "girl_group"),
            ("UC_jannabi", "JANNABI", "manual", 0, "boy_group"),
            ("UC_bap", "B.A.P", "wikidata", 0, "boy_group"),
            ("UC_fromis", "Fromis 9", "wikidata", 0, "girl_group"),
            ("UC_syj", "Shin Yong Jae", "manual", 0, "male_solo"),
            ("UC_2f", "2F", "manual", 0, "boy_group"),
            ("UCArLZtok93cO5R9RI4_Y5Jw", "Enhypens", "wikidata", 0, "boy_group"),
            ("UCFFrS4oBVYCSY6Y_B2CDnHQ", "Luminous (group)", "wikidata", 0, "boy_group"),
            ("UC_nowz", "Nowz", "wikidata", 0, "boy_group"),
            ("UC_to1", "TO1", "wikidata", 0, "boy_group"),
            ("UC_snsd", "Girls' Generation", "wikidata", 0, "girl_group"),
            ("UC_swja", "Sunwoo Jung A", "manual", 0, "female_solo"),
            ("UC_mx", "Monsta X", "wikidata", 0, "boy_group"),
            ("UC_boa", "BoA", "wikidata", 0, "female_solo"),
            ("UC_one", "One", "wikidata", 0, "male_solo"),
            ("UC_sera", "Ryu Se-ra", "wikidata", 0, "female_solo"),
            ("UC_bts", "BTS", "wikidata", 0, "boy_group"),
            ("UC_lsf", "Le Sserafim", "wikidata", 0, "girl_group"),
            ("UC_illit", "Illit", "wikidata", 0, "girl_group"),
            ("UC_katseye", "Katseye", "wikidata", 0, "girl_group"),
            ("UC_rose", "Rosé", "wikidata", 0, "female_solo"),
            ("UC_psy", "Psy", "wikidata", 0, "male_solo"),
            ("UC_plave", "Plave", "wikidata", 0, "boy_group"),
            ("UC_huntrx", "HUNTR/X", "wikidata", 0, "girl_group"),
            ("UC_saja", "Saja Boys", "wikidata", 0, "boy_group"),
            ("UCD2RROBx9kIgD1viivBRk2Q", "Broccoli you too", "manual", 0, "coed_group"),
            ("UC_bol4", "Bolbbalgan4", "wikidata", 0, "girl_group"),
            ("UC_twice", "Twice", "wikidata", 0, "girl_group"),
            ("UC_niziu", "NiziU", "wikidata", 0, "girl_group"),
            ("UC_sistar", "SISTAR", "wikidata", 0, "girl_group"),
            ("UC_highlight", "Highlight", "wikidata", 0, "boy_group"),
            ("UC_nuest", "NU'EST", "wikidata", 0, "boy_group"),
            ("UC_purfles", "Purfles", "wikidata", 0, "girl_group"),
            ("UC_akmu", "AKMU", "wikidata", 0, "coed_group"),
            ("UC_iu", "IU", "wikidata", 0, "female_solo"),
            ("UC_henry", "Henry Lau", "wikidata", 0, "male_solo"),
            ("UC_shinee", "SHINee", "wikidata", 0, "boy_group"),
            ("UC_jaypark", "Jay Park", "wikidata", 0, "male_solo"),
            ("UC_fifty", "Fifty Fifty", "wikidata", 0, "girl_group"),
            ("UC_dindin", "DINDIN", "manual", 0, "male_solo"),
            ("UC_rain", "Rain", "wikidata", 0, "male_solo"),
            ("UC_smtown", "SMTOWN", "manual", 1, None),
            ("UC_dsp", "DSPmedia", "manual", 1, None),
            ("UC_1thek", "1theK", "manual", 1, None),
            ("UC_starship", "Starship Entertainment", "manual", 1, None),
            ("UC_cube", "Cube Entertainment", "manual", 1, None),
            ("UC_danal", "DanalEntertainment", "manual", 1, None),
        ]
        for cid, name, source, is_shared, act_type in channels:
            add_channel(conn=self.conn, channel_id=cid, genre="kpop", display_name=name, source=source)
            self.conn.execute(
                "UPDATE channels SET is_shared = ?, act_type = ? WHERE channel_id = ?",
                (is_shared, act_type, cid),
            )
        self.conn.commit()
        self.classifier = act_classifier.ActClassifier.from_connection(self.conn, genre="kpop")

    def test_title_shape_regression_table(self):
        cases = [
            # Parenthetical collab credits preserve all partners.
            (
                "찬열 (CHANYEOL) X 세훈 (SEHUN) 'We Young' MV",
                "UC_smtown", "SMTOWN", None, True,
                [("CHANYEOL", "male_solo", "primary"), ("SEHUN", "male_solo", "primary")],
                frozenset({"male"}),
            ),
            (
                "엠버 (AMBER) X 루나 (LUNA) 'Wave' MV",
                "UC_luna", "Luna", "female_solo", False,
                [("Luna", "female_solo", "primary"), ("AMBER", "female_solo", "primary")],
                frozenset({"female"}),
            ),
            (
                "태연 (TAEYEON) X 멜로망스 'Page 0' MV",
                "UC_taeyeon", "Taeyeon", "female_solo", False,
                [("Taeyeon", "female_solo", "primary"), ("MeloMance", "boy_group", "primary")],
                frozenset({"female", "male"}),
            ),
            # Group affiliation tags never stand for the slot or override member/collab credits.
            (
                "이종현(CNBLUE) & 주니엘(JUNIEL) - 사랑이 내려(Love falls) M/V",
                "UC_cnblue", "CNBLUE", "boy_group", False,
                [("이종현(CNBLUE)", None, "primary"), ("Juniel", "female_solo", "primary")],
                frozenset({"female"}),
            ),
            (
                "호시X우지 (SEVENTEEN) '동갑내기' Official MV",
                "UC_svt", "Seventeen", "boy_group", False,
                [("HOSHI X WOOZI", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            (
                "MV | 승관 (SEVENTEEN) - Still You | 낭만닥터 김사부 3 OST Part.4",
                "UC_svt", "Seventeen", "boy_group", False,
                None,
                frozenset({"male"}),
            ),
            (
                "BSS (SEVENTEEN) 부석순 (세븐틴) 'Fighting' MV",
                "UC_1thek", "1theK", None, True,
                [("BSS", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            (
                "YUNA ユナ 유나 (ITZY) 'Yet, but' MV",
                "UC_itzy", "Itzy", "girl_group", False,
                [("YUNA", "female_solo", "primary")],
                frozenset({"female_solo", "female"}),
            ),
            (
                "신용재 (2F) '안녕의 안녕' MV",
                "UC_syj", "Shin Yong Jae", "male_solo", False,
                [("Shin Yong Jae", "male_solo", "primary")],
                frozenset({"male_solo", "male"}),
            ),
            # Bracket glosses, wide brackets, and underscore-in-name artists.
            (
                "잔나비 [JANNABI] - 'pony' MV",
                "UC_jannabi", "JANNABI", "boy_group", False,
                [("JANNABI", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            (
                "【MV】B.A.P「HANDS UP」(JAPAN 9TH SINGLE)",
                "UC_bap", "B.A.P", "boy_group", False,
                [("B.A.P", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            (
                "fromis_9 (프로미스나인) 'DM' Performance Video",
                "UC_fromis", "Fromis 9", "girl_group", False,
                [("Fromis 9", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            (
                "[M/V]SS501 LOVEYA M/V",
                "UC_dsp", "DSPmedia", None, True,
                [("SS501", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            # Artist names containing X with native glosses must not split on X.
            (
                "MONSTA X 몬스타엑스 'Rush Hour' MV",
                "UC_mx", "Monsta X", "boy_group", False,
                [("Monsta X", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            # Quotes inside parenthetical drama tags must not preempt Hangul_song delimiters.
            (
                'BoA 보아_Between Heaven and Hell (From KBS Drama "Shark")_Music Video',
                "UC_boa", "BoA", "female_solo", False,
                [("BoA", "female_solo", "primary")],
                frozenset({"female_solo", "female"}),
            ),
            # Solo-channel multi-performer slot with unknown partner is never strict solo.
            (
                "선우정아 X 바버렛츠 - '차트밖에서' M/V",
                "UC_swja", "Sunwoo Jung A", "female_solo", False,
                None,
                frozenset({"female"}),
            ),
            # Bare song titles starting with 'Hot' or 'One' must never hijack unrelated channels.
            (
                "Hot Mess",
                "UC_1thek", "1theK", None, True,
                [],
                frozenset(),
            ),
            (
                "[Digital Single] One More Time Lyrics Video",
                "UC_sera", "Ryu Se-ra", "female_solo", False,
                [("Ryu Se-ra", "female_solo", "primary")],
                frozenset({"female_solo", "female"}),
            ),
        ]
        for title, cid, ch_name, ch_type, is_shared, expected_acts, expected_cats in cases:
            with self.subTest(title=title):
                res = self.classifier.classify_song(
                    canonical_title=title,
                    channel_id=cid,
                    channel_display_name=ch_name,
                    channel_act_type=ch_type,
                    channel_is_shared=is_shared,
                )
                self.assertEqual(res.categories, expected_cats)
                if expected_acts is not None:
                    self.assertEqual([(a.name, a.act_type, a.role) for a in res.acts], expected_acts)

    def test_spelling_variants_unify_across_channels_and_titles(self):
        # ENHYPEN vs Enhypens channel display_name must produce one canonical tracked act.
        en_titled = self.classifier.classify_song(
            canonical_title="ENHYPEN (엔하이픈) 'Bite Me' Official MV",
            channel_id="UCArLZtok93cO5R9RI4_Y5Jw",
            channel_display_name="Enhypens",
            channel_act_type="boy_group",
        )
        en_fallback = self.classifier.classify_song(
            canonical_title="Special Track (Official Audio)",
            channel_id="UCArLZtok93cO5R9RI4_Y5Jw",
            channel_display_name="Enhypens",
            channel_act_type="boy_group",
        )
        self.assertEqual([(a.name, a.tracked) for a in en_titled.acts], [("ENHYPEN", True)])
        self.assertEqual([(a.name, a.tracked) for a in en_fallback.acts], [("ENHYPEN", True)])

        # Other tracked-channel vs title spelling variants unify cleanly.
        variant_cases = [
            ("루미너스(LUMINOUS) 'All eyes down(비상)' MV", "UCFFrS4oBVYCSY6Y_B2CDnHQ", "Luminous (group)", "boy_group", False, "LUMINOUS"),
            ("Special Audio", "UCFFrS4oBVYCSY6Y_B2CDnHQ", "Luminous (group)", "boy_group", False, "LUMINOUS"),
            ("NOWADAYS(나우어데이즈) 'TICKET' Official MV", "UC_nowz", "Nowz", "boy_group", False, "Nowz"),
            ("[MV] TOO _ Magnolia", "UC_to1", "TO1", "boy_group", False, "TO1"),
            ("GIRLS GENERATION - 'Gee' MV", "UC_snsd", "Girls' Generation", "girl_group", False, "Girls' Generation"),
            ("AMBER 엠버 'SHAKE THAT BRASS' MV", "UC_amber", "Amber Liu", "female_solo", False, "AMBER"),
            ("Special Audio", "UC_amber", "Amber Liu", "female_solo", False, "AMBER"),
        ]
        for title, cid, ch_name, ch_type, is_shared, expected_name in variant_cases:
            with self.subTest(title=title, ch=ch_name):
                res = self.classifier.classify_song(
                    canonical_title=title,
                    channel_id=cid,
                    channel_display_name=ch_name,
                    channel_act_type=ch_type,
                    channel_is_shared=is_shared,
                )
                self.assertEqual([(a.name, a.tracked) for a in res.acts], [(expected_name, True)])

    def test_co_billed_leads_vs_feat_credit_and_virtual_acts(self):
        # Co-billed x / & leads each receive credit by default.
        co_billed = self.classifier.credited_acts(
            canonical_title="LE SSERAFIM (르세라핌) x ILLIT (아일릿) x KATSEYE (캣츠아이) 'ICONIC' MV",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual([a.name for a in co_billed], ["Le Sserafim", "Illit", "Katseye"])

        rosie_bruno = self.classifier.credited_acts(
            canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
            channel_id="UC_rose",
            channel_display_name="Rosé",
            channel_act_type="female_solo",
        )
        self.assertEqual([a.name for a in rosie_bruno], ["Rosé", "Bruno Mars"])
        apt = self.classifier.classify_song(
            canonical_title="ROSÉ & Bruno Mars - APT. (Official Music Video)",
            channel_id="UC_rose",
            channel_display_name="Rosé",
            channel_act_type="female_solo",
        )
        self.assertEqual(apt.categories, frozenset({"female", "male"}))

        # feat. credits only the lead act by default and keeps the lead group's category.
        spaghetti_cls = self.classifier.classify_song(
            canonical_title="LE SSERAFIM (르세라핌) 'SPAGHETTI (feat. j-hope of BTS)' OFFICIAL MV",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual(spaghetti_cls.categories, frozenset({"girl_group", "female", "male"}))
        self.assertEqual([a.name for a in act_classifier.credited_acts(spaghetti_cls)], ["Le Sserafim"])

        bwl_cls = self.classifier.classify_song(
            canonical_title="BTS (방탄소년단) 'Boy With Luv (feat. Halsey)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(bwl_cls.categories, frozenset({"boy_group", "female", "male"}))
        self.assertEqual([a.name for a in act_classifier.credited_acts(bwl_cls)], ["BTS"])

        # Virtual/fictional acts classify alongside real acts.
        for title, cid, ch_name, ch_type, is_shared, expected_act, expected_cats in (
            ("HUNTR/X 'Golden' MV", "UC_huntrx", "HUNTR/X", "girl_group", False, "HUNTR/X", frozenset({"girl_group", "female"})),
            ("Saja Boys 'Soda Pop' MV", "UC_saja", "Saja Boys", "boy_group", False, "Saja Boys", frozenset({"boy_group", "male"})),
            ("K/DA - MORE ft. Madison Beer (Official Music Video)", "UC_1thek", "1theK", None, True, "K/DA", frozenset({"girl_group", "female"})),
            ("PLAVE(플레이브) 'WAY 4 LUV' M/V", "UC_plave", "Plave", "boy_group", False, "Plave", frozenset({"boy_group", "male"})),
        ):
            with self.subTest(virtual=expected_act):
                res = self.classifier.classify_song(
                    canonical_title=title,
                    channel_id=cid,
                    channel_display_name=ch_name,
                    channel_act_type=ch_type,
                    channel_is_shared=is_shared,
                )
                self.assertEqual(res.categories, expected_cats)
                self.assertEqual([a.name for a in act_classifier.credited_acts(res)], [expected_act])

    def test_audit_acts_reports_explicit_error_when_no_act_types_populated(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db_path = tmpdir / "untyped.db"
        self.enterContext(mock.patch.object(db, "LOCAL_WORKING_DB_PATH", db_path))
        self.enterContext(mock.patch.object(run.config, "load_env"))
        self.enterContext(mock.patch.object(run.config, "configure_console"))

        with closing(db.get_connection()) as conn:
            add_channel(conn, "UC_adp", "kpop", "ALLDAY PROJECT", "manual")
            add_channel(conn, "UC_twice", "kpop", "Twice", "wikidata")
            _add_song(conn, "UC_adp", "ALLDAY PROJECT 'FAMOUS' Official MV")
            _add_song(conn, "UC_twice", 'TWICE "FANCY" M/V')
            conn.commit()

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as ro_conn:
            ro_conn.row_factory = sqlite3.Row
            audit = act_classifier.audit_acts(ro_conn, genres=["kpop"])

        self.assertEqual(audit["kpop"]["status"], "missing_act_types")
        self.assertIn("sync-act-types", audit["kpop"]["error"])
        report_text = act_classifier.format_audit_report(audit)
        self.assertIn("ERROR", report_text)
        self.assertNotIn("classified (", report_text)

        with mock.patch("sys.argv", ["run.py", "audit-acts", "--genre", "kpop"]), \
             redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as cm:
                run.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("sync-act-types", out.getvalue())

    def test_whole_slot_gloss_cjk_delimiters_and_slot_noise_regressions(self):
        cases = [
            # Parenthetical gloss containing a comma resolves whole-slot before inner splitting.
            (
                "[MV] 브로콜리너마저 (Broccoli, you too?) - 졸업 (Graduation)",
                (),
                "UCD2RROBx9kIgD1viivBRk2Q", "Broccoli you too", "coed_group", False,
                [("Broccoli you too", "coed_group", "primary")],
                frozenset({"female", "male"}),
            ),
            # Kanji/kana outer with Latin gloss resolves as a script-crossing gloss.
            (
                "[MV] 赤頬思春期(BOL4) - 私の思春期へ",
                (),
                "UC_bol4", "Bolbbalgan4", "girl_group", False,
                [("Bolbbalgan4", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            # Unspaced Japanese corner brackets separate act from song title cleanly.
            (
                'TWICE「Celebrate」TWICE JAPAN FANMEETING 2022 “ONCE DAY” Stage Version',
                (),
                "UC_twice", "Twice", "girl_group", False,
                [("Twice", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            (
                "NiziU「Sweet Bomb !」 Dance Performance -jjimjilbang ver.-",
                ("Sweet Bomb! - Sweet Bomb!", "NiziU「Sweet Bomb !」 Dance Performance -jjimjilbang ver.-"),
                "UC_niziu", "NiziU", "girl_group", False,
                [("NiziU", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            # Unspaced closing-paren dash separates glossed act from song title.
            (
                "씨스타(SISTAR)- Push Push Music Video",
                (),
                "UC_starship", "Starship Entertainment", None, True,
                [("SISTAR", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            # Former group Korean name and English alias resolve as the group.
            (
                "비스트(BEAST) - 예이 (YeY) (Choreography Practice Video)",
                (),
                "UC_cube", "Cube Entertainment", None, True,
                [("Highlight", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            # Album tail and leading upload markers do not block gloss resolution.
            (
                '[MV] 뉴이스트 (NU\'EST) The First Album "Good Bye Bye" MV',
                (),
                "UC_nuest", "NU'EST", "boy_group", False,
                [("NU'EST", "boy_group", "primary")],
                frozenset({"boy_group", "male"}),
            ),
            (
                "[M/V] official 퍼펄즈 (Purfles) _ '1,2,3'",
                (),
                "UC_purfles", "Purfles", "girl_group", False,
                [("Purfles", "girl_group", "primary")],
                frozenset({"girl_group", "female"}),
            ),
            (
                "MV I 딘딘 (DINDIN) - 줄서 (Get in Line) | 천원짜리 변호사 OST Part.1",
                (),
                "UC_danal", "DanalEntertainment", None, True,
                [("DINDIN", "male_solo", "primary")],
                frozenset({"male_solo", "male"}),
            ),
            # Unbalanced bracket junk slot does not block channel fallback.
            (
                "RAIN/비] in Queensland, Australia_[MV]비-마릴린먼로",
                (),
                "UC_rain", "Rain", "male_solo", False,
                [("Rain", "male_solo", "primary")],
                frozenset({"male_solo", "male"}),
            ),
        ]
        for title, vtitles, cid, ch_name, ch_type, is_shared, expected_acts, expected_cats in cases:
            with self.subTest(title=title):
                res = self.classifier.classify_song(
                    canonical_title=title,
                    video_titles=vtitles,
                    channel_id=cid,
                    channel_display_name=ch_name,
                    channel_act_type=ch_type,
                    channel_is_shared=is_shared,
                )
                self.assertEqual(res.categories, expected_cats)
                self.assertEqual([(a.name, a.act_type, a.role) for a in res.acts], expected_acts)

    def test_feat_guest_on_own_channel_is_never_promoted_to_primary(self):
        left_and_right = self.classifier.classify_song(
            canonical_title="Charlie Puth - Left And Right (Live from The TODAY Show)",
            video_titles=[
                "Charlie Puth - Left And Right (feat. Jung Kook of BTS) [Official Video]",
                "Charlie Puth - Left And Right (Live from The TODAY Show)",
            ],
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in left_and_right.acts],
            [("Charlie Puth", "male_solo", "primary"), ("Jung Kook", "male_solo", "collaborator")],
        )
        self.assertEqual(
            [a.name for a in act_classifier.credited_acts(left_and_right)],
            ["Charlie Puth"],
        )
        # Charlie Puth is an external act, so it is no male solo song.
        self.assertTrue(left_and_right.acts[0].external)
        self.assertEqual(left_and_right.categories, frozenset({"male"}))

        gray_jay = self.classifier.classify_song(
            canonical_title="그레이 Gray '위험해 Dangerous (feat. 박재범 Jay Park)' [Official Music Video]",
            channel_id="UC_jaypark",
            channel_display_name="Jay Park",
            channel_act_type="male_solo",
        )
        self.assertEqual(
            [(a.name, a.role) for a in gray_jay.acts],
            [("GRAY", "primary"), ("Jay Park", "collaborator")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(gray_jay)], ["GRAY"])

        orelsan_ff = self.classifier.classify_song(
            canonical_title="Orelsan - Oulalalala (ft. FIFTY FIFTY) (Korean Lyrics Video)",
            channel_id="UC_fifty",
            channel_display_name="Fifty Fifty",
            channel_act_type="girl_group",
        )
        self.assertEqual(
            [(a.name, a.role) for a in orelsan_ff.acts],
            [("Orelsan", "primary"), ("Fifty Fifty", "collaborator")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(orelsan_ff)], ["Orelsan"])

    def test_with_x_credits_co_leads_while_feat_credits_lead_only(self):
        # Cross-gender (with X) credits both acts as primaries and keeps female + male only.
        wild_flower = self.classifier.classify_song(
            canonical_title="RM '들꽃놀이 (with 조유진)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(wild_flower.categories, frozenset({"female", "male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in wild_flower.acts],
            [("RM", "male_solo", "primary"), ("조유진", "female_solo", "primary")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(wild_flower)], ["RM", "조유진"])

        nakka = self.classifier.classify_song(
            canonical_title="AKMU - '낙하 (NAKKA) (with IU)' OFFICIAL VIDEO",
            channel_id="UC_akmu",
            channel_display_name="AKMU",
            channel_act_type="coed_group",
        )
        self.assertEqual(nakka.categories, frozenset({"female", "male"}))
        self.assertEqual(
            [(a.name, a.role) for a in nakka.acts],
            [("AKMU", "primary"), ("IU", "primary")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(nakka)], ["AKMU", "IU"])

        # Multi-name (with A & B) credits every act as a primary co-lead.
        trap = self.classifier.classify_song(
            canonical_title="Henry 헨리 'TRAP' MV (with Kyuhyun & Taemin)",
            channel_id="UC_smtown",
            channel_display_name="SMTOWN",
            channel_is_shared=True,
        )
        self.assertEqual(trap.categories, frozenset({"male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in trap.acts],
            [
                ("Henry", "male_solo", "primary"),
                ("KYUHYUN", "male_solo", "primary"),
                ("TAEMIN", "male_solo", "primary"),
            ],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(trap)], ["Henry", "KYUHYUN", "TAEMIN"])

        # Unresolved partner in (with X) stays primary and blocks strict solo.
        on_the_street = self.classifier.classify_song(
            canonical_title="j-hope 'on the street (with J. Cole)' Official MV",
            channel_id="UC_bts",
            channel_display_name="BTS",
            channel_act_type="boy_group",
        )
        self.assertEqual(on_the_street.categories, frozenset({"male"}))
        self.assertEqual(
            [(a.name, a.act_type, a.role) for a in on_the_street.acts],
            [("j-hope", "male_solo", "primary"), ("J. Cole", None, "primary")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(on_the_street)], ["j-hope", "J. Cole"])

        # Contrast: feat. keeps collaborator role and credits only the lead act.
        spaghetti = self.classifier.classify_song(
            canonical_title="LE SSERAFIM (르세라핌) 'SPAGHETTI (feat. j-hope of BTS)' OFFICIAL MV",
            channel_id="UC_lsf",
            channel_display_name="Le Sserafim",
            channel_act_type="girl_group",
        )
        self.assertEqual(spaghetti.categories, frozenset({"girl_group", "female", "male"}))
        self.assertEqual(
            [(a.name, a.role) for a in spaghetti.acts],
            [("Le Sserafim", "primary"), ("j-hope", "collaborator")],
        )
        self.assertEqual([a.name for a in act_classifier.credited_acts(spaghetti)], ["Le Sserafim"])

        # Missing lead with (with X) on a shared channel never fabricates a strict solo category.
        missing_lead = self.classifier.classify_song(
            canonical_title="'Mystery Song (with IU)' Official MV",
            channel_id="UC_1thek",
            channel_display_name="1theK",
            channel_is_shared=True,
        )
        self.assertEqual(missing_lead.source, "unresolved")
        self.assertEqual(missing_lead.categories, frozenset())


class ParentActTest(unittest.TestCase):
    def _classifier(self, parent_acts):
        channels = [("UC_nct", "NCT"), ("UC_wayv", "WayV"), ("UC_127", "NCT 127"), ("UC_bts", "BTS")]
        return act_classifier.ActClassifier(
            channels=[
                {"channel_id": cid, "display_name": name, "act_type": "boy_group", "is_shared": 0, "source": "wikidata"}
                for cid, name in channels
            ],
            act_overrides={},
            channel_overrides={},
            aliases=[],
            debut_year_overrides={"NCT": 2016, "WayV": 2019, "BTS": 2013},
            parent_acts=parent_acts,
        )

    def test_sub_unit_folds_into_its_parent_only_when_chart_acts_asks(self):
        classifier = self._classifier({"WAYV": "nct", "NCT 127": "NCT"})
        wayv = classifier.classify_song(canonical_title="WayV 'Kick Back' MV", channel_id="UC_wayv")
        bts = classifier.classify_song(canonical_title="BTS 'Dynamite' MV", channel_id="UC_bts")
        nct = act_classifier.CreditedAct("NCT", "boy_group", tracked=True, debut_year=2016)

        self.assertEqual(
            act_classifier.chart_acts(wayv, generation="4th_gen"),
            [act_classifier.CreditedAct("WayV", "boy_group", tracked=True, debut_year=2019, parent=nct)],
        )
        self.assertEqual(act_classifier.chart_acts(wayv, generation="4th_gen", fold_units=True), [])
        self.assertEqual(act_classifier.chart_acts(wayv, generation="3rd_gen", fold_units=True), [nct])
        self.assertEqual(
            act_classifier.chart_acts(bts, fold_units=True),
            [act_classifier.CreditedAct("BTS", "boy_group", tracked=True, debut_year=2013)],
        )

        units_and_parent = act_classifier.SongClassification(
            (wayv.acts[0], act_classifier.CreditedAct("NCT 127", "boy_group", parent=nct), nct),
            frozenset({"boy_group", "male"}),
            "title",
        )
        self.assertEqual(act_classifier.chart_acts(units_and_parent, fold_units=True), [nct])

    def test_parent_that_is_not_a_known_act_fails_loudly(self):
        classifier = self._classifier({"NCT 127": "NCT U"})
        with self.assertRaisesRegex(ValueError, "NCT U"):
            classifier.classify_song(canonical_title="NCT 127 'Fact Check' MV", channel_id="UC_127")
        self.assertEqual(
            self._classifier({"EXO-SC": "Exo"}).classify_song(
                canonical_title="BTS 'Dynamite' MV", channel_id="UC_bts",
            ).acts[0].parent,
            None,
        )

    def test_parent_act_loader_reads_the_yaml_mapping(self):
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(discovery, "CHANNELS_DIR", tmpdir))
        path = tmpdir / "kpop_act_types.yaml"

        path.write_text('parent_act:\n  "WayV": "NCT"\n  "NCT 127": "NCT"\n', encoding="utf-8")
        self.assertEqual(discovery.act_parent_overrides("kpop"), {"WayV": "NCT", "NCT 127": "NCT"})

        path.write_text('parent_act:\n  "WayV-TEN&YANGYANG": "WayV"\n  "WayV": "NCT"\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "WayV"):
            discovery.act_parent_overrides("kpop")


class KpopCatalogFoldTest(unittest.TestCase):
    CHANNELS = [
        ("UC_jyp", "JYP Entertainment", "manual", 1, None),
        ("UC_1thek", "1theK", "manual", 1, None),
        ("UC_smtown", "SMTOWN", "manual", 1, None),
        ("UC_madein", "Madein", "wikidata", 0, "girl_group"),
        ("UC_minx", "Minx", "wikidata", 0, "girl_group"),
        ("UC_dc", "Dreamcatcher", "wikidata", 0, "girl_group"),
        ("UC_bbgirls", "BBGIRLS", "manual", 0, "girl_group"),
        ("UC_bb_girls", "BB Girls", "wikidata", 0, "girl_group"),
        ("UC_mmm_plus", "MAMAMOO+", "wikidata", 0, "girl_group"),
        ("UC_suju", "Super Junior", "wikidata", 0, "boy_group"),
        ("UC_suju_de", "Super Junior Donghae & Eunhyuk", "wikidata", 0, "boy_group"),
        ("UC_exid", "EXID", "wikidata", 0, "girl_group"),
        ("UC_dasoni", "DASONI", "wikidata", 0, "girl_group"),
        ("UC_twice", "Twice", "wikidata", 0, "girl_group"),
        ("UC_501", "FIVE O ONE", "manual", 0, "boy_group"),
        ("UC_skz", "Stray Kids", "wikidata", 0, "boy_group"),
        ("UC_3racha", "3RACHA", "wikidata", 0, "boy_group"),
        ("UC_superm", "SuperM", "wikidata", 0, "boy_group"),
        ("UC_starship", "Starship Entertainment", "manual", 1, None),
        ("UC_svt", "Seventeen", "wikidata", 0, "boy_group"),
        ("UC_pristin", "Pristin", "wikidata", 0, "girl_group"),
        ("UC_aoa", "AOA", "wikidata", 0, "girl_group"),
        ("UC_nuest", "NU'EST", "wikidata", 0, "boy_group"),
        ("UC_loona", "Loona", "wikidata", 0, "girl_group"),
        ("UC_oec", "Odd Eye Circle", "wikidata", 0, "girl_group"),
        ("UC_apink", "Apink", "wikidata", 0, "girl_group"),
        ("UC_triples", "TripleS", "wikidata", 0, "girl_group"),
        ("UC_vixx", "VIXX", "wikidata", 0, "boy_group"),
        ("UC_monstax", "Monsta X", "wikidata", 0, "boy_group"),
        ("UC_wjsn", "WJSN", "wikidata", 0, "girl_group"),
        ("UC_crayon", "Crayon Pop", "wikidata", 0, "girl_group"),
        ("UC_gugudan", "Gugudan", "wikidata", 0, "girl_group"),
        ("UC_rainbow", "Rainbow", "wikidata", 0, "girl_group"),
        ("UC_4minute", "4Minute", "wikidata", 0, "girl_group"),
        ("UC_astro", "Astro", "wikidata", 0, "boy_group"),
        ("UC_hybe", "HYBE LABELS", "manual", 1, None),
        ("UC_bigbang", "BigBang", "wikidata", 0, "boy_group"),
        ("UC_nine_muses", "Nine Muses", "wikidata", 0, "girl_group"),
        ("UC_berry_good", "Berry Good", "wikidata", 0, "girl_group"),
        ("UC_alice", "Alice", "wikidata", 0, "girl_group"),
        ("UC_tfn", "TFN", "wikidata", 0, "boy_group"),
        ("UC_bf", "BF", "wikidata", 0, "boy_group"),
        ("UC_kandis", "Kandis", "wikidata", 0, "girl_group"),
        ("UC_pow", "Pow", "wikidata", 0, "boy_group"),
        ("UC_nct", "NCT", "wikidata", 0, "boy_group"),
        ("UC_lsf", "Le Sserafim", "wikidata", 0, "girl_group"),
        ("UC_jewelry", "Jewelry", "wikidata", 0, "girl_group"),
        ("UC_mblaq", "MBLAQ", "wikidata", 0, "boy_group"),
        ("UC_rain", "Rain", "wikidata", 0, "male_solo"),
        ("UC_antenna", "Antenna", "manual", 1, None),
        ("UC_cube", "Cube Entertainment", "manual", 1, None),
        ("UC_p1h", "P1Harmony", "wikidata", 0, "boy_group"),
        ("UC_bts", "BTS", "wikidata", 0, "boy_group"),
        ("UC_ab6ix", "AB6IX", "wikidata", 0, "boy_group"),
        ("UC_shinhwa", "Shinhwa", "wikidata", 0, "boy_group"),
        ("UC_monday_kiz", "Monday Kiz", "wikidata", 0, "boy_group"),
        ("UC_snsd", "Girls' Generation", "wikidata", 0, "girl_group"),
        ("UC_jaurim", "Jaurim", "manual", 0, "coed_group"),
        ("UC_4l", "4L", "wikidata", 0, "girl_group"),
        ("UC_dholic", "D.Holic", "wikidata", 0, "girl_group"),
        ("UC_broccoli", "Broccoli you too", "manual", 0, "coed_group"),
        ("UC_beg", "Brown Eyed Girls", "wikidata", 0, "girl_group"),
        ("UC_obroject", "Obroject", "wikidata", 0, "boy_group"),
        ("UC_seeya", "SeeYa", "wikidata", 0, "girl_group"),
        ("UC_sweet_sorrow", "SWEET SORROW", "manual", 0, "boy_group"),
        ("UC_tst", "TST", "wikidata", 0, "boy_group"),
        ("UC_gyeongree", "Gyeongree", "wikidata", 0, "female_solo"),
        ("UC_choi_nakta", "Choi Nakta", "manual", 0, "male_solo"),
        ("UC_jeong_jin_woon", "Jeong Jin Woon", "manual", 0, "male_solo"),
        ("UC_b1a4", "B1A4", "wikidata", 0, "boy_group"),
        ("UC_ciipher", "Ciipher", "wikidata", 0, "boy_group"),
    ]
    # (real title, channel, credited act, act chart act)
    SONGS = [
        ('VCHA "Y.O.Universe" M/V', "UC_jyp", "GIRLSET", "GIRLSET"),
        ("GIRLSET “Little Miss” Music Video", "UC_jyp", "GIRLSET", "GIRLSET"),
        ('LIMELIGHT - "TA-DA!" MV', "UC_madein", "Madein", "Madein"),
        ("밍스 - 우리 집에 왜 왔니? M/V (MINX - Why Did You Come To My Home M/V)", "UC_minx", "Dreamcatcher", "Dreamcatcher"),
        ("밍스(MINX) - Love Shake 안무 연습 영상 (Dance Practice)", "UC_minx", "Dreamcatcher", "Dreamcatcher"),
        ("[MV] Brave Girls(브레이브걸스) _ Pool Party (Feat. E-CHAN(이찬) of DKB)", "UC_1thek", "BBGIRLS", "BBGIRLS"),
        ("[MV] MAMAMOO+(마마무+) _ GGBB", "UC_mmm_plus", "MAMAMOO+", "MAMAMOO"),
        ("[마마무+] ‘GGBB’ Dance Practice Video", "UC_mmm_plus", "MAMAMOO+", "MAMAMOO"),
        ("Super Junior Donghae & Eunhyuk_Oppa, Oppa_MV by Shindong", "UC_suju_de", "Super Junior Donghae & Eunhyuk", "Super Junior"),
        ("Dasoni(다소니) - Good Bye MV", "UC_dasoni", "DASONI", "EXID"),
        ("MISAMO “Do not touch” M/V", "UC_twice", "Twice", "Twice"),
        ("[MV] FIVE O ONE _ Spin me your smile", "UC_501", "FIVE O ONE", "SS501"),
        ("Runner's High", "UC_3racha", "3RACHA", "Stray Kids"),
        ("GOT the beat 갓 더 비트 'Stamp On It' MV", "UC_smtown", "GOT the beat", "GOT the beat"),
        ("SuperM 슈퍼엠 ‘Jopping’ MV", "UC_superm", "SuperM", "SuperM"),
        ('NAYEON "POP!" M/V', "UC_twice", "NAYEON", "NAYEON"),
        ("부석순 (SEVENTEEN) '파이팅 해야지 (Feat. 이영지)' Official MV", "UC_svt", "BSS", "Seventeen"),
        ("[MV] BSS(부석순) (SEVENTEEN) _ Just do it(거침없이)", "UC_1thek", "BSS", "Seventeen"),
        ("도겸X승관 (SEVENTEEN) 'Blue' Official MV (Cinema Ver.)", "UC_svt", "DK X SEUNGKWAN", "Seventeen"),
        ("호시X우지 (SEVENTEEN) ‘동갑내기' Official MV", "UC_svt", "HOSHI X WOOZI", "Seventeen"),
        ("정한X조슈아 (SEVENTEEN) '12 o'clock' Official MV", "UC_svt", "JEONGHAN X JOSHUA", "Seventeen"),
        ("에스쿱스X민규 (SEVENTEEN) '5, 4, 3 (Pretty woman) (feat. Lay Bankz)' Official MV", "UC_svt", "S.COUPS X MINGYU", "Seventeen"),
        ("[MV] PRISTIN V(프리스틴 V) _ Get It(네 멋대로)", "UC_pristin", "PRISTIN V", "Pristin"),
        ("[MV] AOA 크림(CREAM) _ 질투 나요 BABY(I’m Jelly BABY)", "UC_aoa", "AOA CREAM", "AOA"),
        ("[M/V] NU'EST W(뉴이스트 W) - Dejavu", "UC_nuest", "NU'EST W", "NU'EST"),
        ('[MV] 이달의 소녀 yyxy (LOONA/yyxy) "love4eva (feat. Grimes)"', "UC_loona", "yyxy", "Loona"),
        ('[MV] 이달의 소녀 오드아이써클 (LOONA/ODD EYE CIRCLE) "Girl Front"', "UC_loona", "Odd Eye Circle", "Loona"),
        ('[MV] LOONA/ODD EYE CIRCLE "LOONATIC (Official Lyric Video)”', "UC_loona", "Odd Eye Circle", "Loona"),
        ('[MV] 이달의 소녀 1/3 (LOONA 1/3) "지금, 좋아해(Love&Live)"', "UC_loona", "LOONA 1/3", "Loona"),
        ("[MV] LOONA 1/3(이달의 소녀 1/3) _ Sonatine(알 수 없는 비밀)", "UC_loona", "LOONA 1/3", "Loona"),
        ("Apink 초봄(CHOBOM) 'Copycat' MV", "UC_apink", "Apink CHOBOM", "Apink"),
        ("tripleS(트리플에스) NXT 'Just Do It' Performance", "UC_triples", "tripleS NXT", "TripleS"),
        ("빅스LR(VIXX LR) - 'Whisper' Official M/V", "UC_vixx", "VIXX LR", "VIXX"),
        ("SHOWNU X HYUNGWON 셔누X형원 'Love Me A Little' MV", "UC_starship", "SHOWNU X HYUNGWON", "Monsta X"),
        ("SHOWNU X HYUNGWON 'Superstitious' Dance Practice (Fix ver.)", "UC_monstax", "SHOWNU X HYUNGWON", "Monsta X"),
        ("[MV] 우주소녀 쪼꼬미 (WJSN CHOCOME) - 흥칫뿡 (Hmph!)", "UC_wjsn", "WJSN CHOCOME", "WJSN"),
        ("[MV] 우주소녀 쪼꼬미(CHOCOME) - 슈퍼 그럼요(Super Yuppers!)", "UC_starship", "WJSN CHOCOME", "WJSN"),
        ("[MV] 우주소녀 더 블랙 (WJSN THE BLACK) - Easy", "UC_wjsn", "WJSN THE BLACK", "WJSN"),
        ("[Strawberry Milk] 크레용팝 유닛-딸기우유 'OK(오케이)' M/V", "UC_crayon", "Strawberry Milk", "Crayon Pop"),
        ('MADEIN S - "BLUE" DANCE PRACTICE', "UC_madein", "MADEIN S", "Madein"),
        ("gugudan SEMINA(구구단 세미나) - '샘이나' Official M/V", "UC_gugudan", "gugudan SEMINA", "Gugudan"),
        ("구구단 오구오구(OGUOGU) - 'ICE CHU' Official M/V", "UC_gugudan", "gugudan OGUOGU", "Gugudan"),
        ("[MV] Rainbow Pixie(레인보우 픽시) _ Hoi Hoi", "UC_rainbow", "Rainbow Pixie", "Rainbow"),
        ("2YOON - '24/7' (Official Music Video)", "UC_4minute", "2YOON", "4Minute"),
        ("SUPER JUNIOR-K.R.Y. 'Traveler' MV", "UC_suju", "Super Junior", "Super Junior"),
        ("슈퍼주니어-K.R.Y. '너에게로' @SUPER JUNIOR-K.R.Y. THE STAGE", "UC_suju", "Super Junior", "Super Junior"),
        ("[MV] MOONBIN(문빈)&SANHA(산하)(ASTRO) _ Ghost Town", "UC_1thek", "MOONBIN & SANHA", "Astro"),
        ("JEONGHAN X WONWOO (SEVENTEEN) '어젯밤 (Guitar by 박주원)' Official MV", "UC_hybe", "JEONGHAN X WONWOO", "Seventeen"),
        ("GD X TAEYANG - GOOD BOY M/V", "UC_bigbang", "GD X TAEYANG", "BigBang"),
        ("GD&TOP -  BABY GOOD NIGHT M/V", "UC_bigbang", "GD&TOP", "BigBang"),
        ("유아유(UAU) '2 Months' MV", "UC_dc", "UAU", "Dreamcatcher"),
        ("WayV-KUN&XIAOJUN '这时烟火 (Back To You)' MV", "UC_smtown", "WayV-KUN&XIAOJUN", "NCT"),
        ("나인뮤지스A [9MUSES A] -'입술에 입술(Lip 2 Lip)' Official MV.", "UC_nine_muses", "9MUSES A", "Nine Muses"),
        ("ZOONIZINI 주니지니 - 'New world' (Official Audio)", "UC_astro", "ZOONIZINI", "Astro"),
        ("베리굿 하트하트 - 난리가 난리가 났네 (Crazy, gone crazy) MV", "UC_berry_good", "Berry Good HEART HEART", "Berry Good"),
        ("엘리스(ELRIS) - 'JACKPOT' dance practice video", "UC_alice", "Alice", "Alice"),
        ("[MV] ELRIS (엘리스) - 너와 나 M/V", "UC_alice", "Alice", "Alice"),
        ("[MV] ELRIS(엘리스) _ Pow Pow", "UC_1thek", "Alice", "Alice"),
        ('T1419 "Dracula" M/V', "UC_tfn", "TFN", "TFN"),
        ("[MV] BOYFRIEND(보이프렌드) _ WITCH", "UC_starship", "BOYFRIEND", "BOYFRIEND"),
    ]

    def setUp(self):
        conn = make_db()
        self.addCleanup(conn.close)
        for cid, name, source, is_shared, act_type in self.CHANNELS:
            add_channel(conn=conn, channel_id=cid, genre="kpop", display_name=name, source=source)
            conn.execute("UPDATE channels SET is_shared = ?, act_type = ? WHERE channel_id = ?", (is_shared, act_type, cid))
        conn.commit()
        self.classifier = act_classifier.ActClassifier.from_connection(conn, genre="kpop")
        self.channel_names = {cid: name for cid, name, *_ in self.CHANNELS}

    def test_sub_units_and_former_names_count_as_their_group_in_act_charts(self):
        for title, cid, credited, act_chart_act in self.SONGS:
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song)], [credited])
                self.assertEqual([a.name for a in act_classifier.chart_acts(song, fold_units=True)], [act_chart_act])

    def test_own_channel_native_and_branded_spellings_credit_the_group(self):
        for title, cid, credited in (
            ("GROUP SHINHWA - '僕らの心には太陽がある' Official Music Video", "UC_shinhwa", ["Shinhwa"]),
            ("그룹 신화 (SHINHWA) - 표적 (Sniper) _Official Music Video", "UC_shinhwa", ["Shinhwa"]),
            ("[LIVE CLIP] 먼데이키즈 - 되돌리다 Monday Kiz - Return", "UC_monday_kiz", ["Monday Kiz"]),
            ("[Official Audio] 먼데이 키즈 X DK - 만년설", "UC_monday_kiz", ["Monday Kiz"]),
            ("[MV] 먼데이 키즈 X #안녕 - 이 세상 끝까지", "UC_monday_kiz", ["Monday Kiz"]),
            ("나인뮤지스[9MUSES] - 러브시티 (LOVECITY) MV", "UC_nine_muses", ["Nine Muses"]),
            ("베리굿 - 풋사과 안무영상 (Berry Good - Green Apple Dance practice)", "UC_berry_good", ["Berry Good"]),
            ("자우림 - '스타스 STARS' Music Video", "UC_jaurim", ["Jaurim"]),
            ("포엘(four ladies 4L) - Move(무브) Music Video 풀버전(Full Version)", "UC_4l", ["4L"]),
            ("디홀릭 - 몰라요 M/V", "UC_dholic", ["D.Holic"]),
            ("[M/V]브로콜리너마저 - 바른생활", "UC_broccoli", ["Broccoli you too"]),
            ("[Lyric Video] 오브로젝트 - 졸업", "UC_obroject", ["Obroject"]),
            ("[MV] 이현우 & 오브로젝트  ' Feel So Good'", "UC_obroject", ["Obroject"]),
            ("스윗소로우, PATEKO - 헤어지지 말자 그럴걸 Live Clip [싱온다담][ENG SUB]", "UC_sweet_sorrow", ["SWEET SORROW"]),
            ("일급비밀(TopSecret) 'She' M/V (Special Thanks)", "UC_tst", ["TST"]),
            ("[MV] Peppertones(페퍼톤스) _ SOLAR SYSTEM SUPER STARS", "UC_1thek", ["페퍼톤스"]),
            ("페퍼톤스 Peppertones - '행운을 빌어요 Good Luck' (Official Audio)", "UC_antenna", ["페퍼톤스"]),
        ):
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song)], credited)
        song = self.classifier.classify_song(
            canonical_title="Lyrics Video | 씨야, 다비치, 티아라 (SeeYa, Davichi, T-ARA) - 원더우먼 (Wonder Woman)",
            channel_id="UC_seeya", channel_display_name="SeeYa",
        )
        self.assertIn("SeeYa", [a.name for a in act_classifier.chart_acts(song)])

    def test_member_solo_and_duet_titles_on_a_group_channel_credit_the_members(self):
        for title, cid, credited in (
            ("나인뮤지스[9MUSES] _ 경리 솔로 어젯밤(BLUE MOON) M/V", "UC_nine_muses", ["Gyeongree"]),
            ('나인뮤지스[9MUSES] - 경리 X 최낙타 "봄봄" MV', "UC_nine_muses", ["Gyeongree", "Choi Nakta"]),
            ("나인뮤지스[9MUSES] - 둘만의 크리스마스(White Christmas) - 경리 X 정진운  M/V", "UC_nine_muses", ["Gyeongree", "Jeong Jin Woon"]),
            ("나인뮤지스[9MUSES] - 드라마(DRAMA) Official MV", "UC_nine_muses", ["Nine Muses"]),
            ("싸이퍼(Ciipher) - '모태솔로(Solo)' Dance Practice Video", "UC_ciipher", ["Ciipher"]),
            ("[MV] B1A4 _ Solo Day", "UC_b1a4", ["B1A4"]),
        ):
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song)], credited)

        for title, cid, group in (
            ("먼데이 키즈(Monday Kiz) 이진성(Lee Jin Sung) - Letter M/V", "UC_monday_kiz", "Monday Kiz"),
            ("먼데이 키즈(Monday Kiz) 이진성(Lee Jin Sung) - 한 사람 때문에(Because Of One Person) M/V", "UC_monday_kiz", "Monday Kiz"),
        ):
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertNotIn(group, [a.name for a in song.acts])

    def test_native_and_latin_name_side_by_side_credit_the_act_both_name(self):
        for title, cid, credited in (
            ("GIRLS`GENERATION少女時代 - Catch Me If You Can_ Music Video", "UC_snsd", ["Girls' Generation"]),
            ("[Official Audio] 브라운 아이드 걸스 Brown Eyed Girls - 2019년 겨울 첫눈으로 만든 그댈 2020년 눈으로 다시 ", "UC_beg", ["Brown Eyed Girls"]),
            ("브로콜리너마저 Broccoli you too? - 유자차 柚子茶 [M/V]", "UC_broccoli", ["Broccoli you too"]),
            ("페퍼톤스 • Peppertones ‘Chance!’ / Live Performance (PEPPERTONES LIVE 2019 : 써클)", "UC_antenna", ["페퍼톤스"]),
        ):
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song)], credited)

    def test_former_names_share_the_debut_year_of_the_earliest_lineage(self):
        for former, current, year in (
            ("VCHA", "GIRLSET", 2024),
            ("LIMELIGHT", "Madein", 2022),
            ("Minx", "Dreamcatcher", 2014),
            ("Brave Girls", "BBGIRLS", 2011),
            ("ELRIS", "Alice", 2017),
            ("T1419", "TFN", 2021),
            ("BF", "BOYFRIEND", 2011),
        ):
            with self.subTest(act=current):
                self.assertEqual(self.classifier.resolve_act(former)[0], current)
                self.assertEqual(self.classifier.debut_year_for(former), year)
                self.assertEqual(self.classifier.debut_year_for(current), year)

    def test_song_names_that_match_another_act_do_not_credit_that_act(self):
        for canonical_title, video_titles, cid, credited in (
            ("KandiSessions | 'BF' Live in FAH", ["KandiSessions | 'BF' Live in FAH", "BF", "BF"], "UC_kandis", "Kandis"),
            ("KandiSessions | 'BF' Live in FAH", [], "UC_kandis", "Kandis"),
            ("POW (파우) 'Boyfriend' Dance Practice", [
                "Boyfriend",
                "POW (파우) 'Boyfriend' Dance Practice",
                "Boyfriend - POW パウ 파우 [Music Bank] | KBS WORLD TV 241108",
                "Boyfriend - POW (파우) [뮤직뱅크/Music Bank] | KBS 241108 방송",
                "POW (파우) - Boyfriend | Show! MusicCore | MBC241109방송",
            ], "UC_pow", "Pow"),
            ("LE SSERAFIM (르세라핌) 'Jewelry (Prod. imase)' LIVE CLIP", [
                "Jewelry (Prod. imase)", "LE SSERAFIM (르세라핌) 'Jewelry (Prod. imase)' LIVE CLIP",
            ], "UC_lsf", "Le Sserafim"),
            ("RAIN 부산여자 MV", ["RAIN 부산여자 MV"], "UC_mblaq", "Rain"),
        ):
            with self.subTest(title=canonical_title, video_titles=len(video_titles)):
                song = self.classifier.classify_song(
                    canonical_title=canonical_title, video_titles=video_titles, channel_id=cid,
                    channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song, fold_units=True)], [credited])

    def test_quoted_song_after_the_performer_never_replaces_the_performer(self):
        for title, cid, credited in (
            ("CHAI(이수정) - ‘Boyfriend (Feat. Khakii) (Prod. Colde)’ (Official Audio)", "UC_antenna", []),
            ("P1Harmony (피원하모니) THEO (테오) & INTAK (인탁) - ‘Rose’ (이하이) LIVE CLIP", "UC_p1h", []),
            ("초원(CHOWON) & 주현(JUHYEON) - 'One Kiss / Calvin Harris, Dua Lipa' (Dance Practice)", "UC_cube", []),
            ("[BANGTAN BOMB] Jung Kook 'Standing Next to You' @ SBS Inkigayo - BTS (방탄소년단)", "UC_bts", ["Jung Kook"]),
            ("[BANGTAN BOMB] SUGA 'Haegeum' @ SBS 가요대전 2023 - BTS (방탄소년단)", "UC_bts", ["SUGA"]),
            ("[BANGTAN BOMB] 'ON' Stage CAM (BTS focus) @ 200308 Inkigayo - BTS (방탄소년단)", "UC_bts", ["BTS"]),
            ("NAYEON 'POP!' @ SBS Inkigayo - TWICE", "UC_twice", ["NAYEON"]),
            ("HOT - LE SSERAFIM (르세라핌) [뮤직뱅크/Music Bank] | KBS 250314 방송", "UC_lsf", ["Le Sserafim"]),
            ("[🌈Color Coded Lyric] HOT - LE SSERAFIM 르세라핌 | KBS WORLD TV", "UC_lsf", ["Le Sserafim"]),
            ("'Boyfriend' - POW (파우) [뮤직뱅크/Music Bank] | KBS 241108 방송", "UC_pow", ["Pow"]),
            ("Boyfriend - NAYEON(TWICE) ナヨン 나연 [Music Bank] | KBS WORLD TV 240614", "UC_twice", ["NAYEON"]),
            ("Cool & Hot (feat. 하성운) - 박우진 (AB6IX) [뮤직뱅크/Music Bank] | KBS 250502 방송", "UC_ab6ix", ["AB6IX"]),
        ):
            with self.subTest(title=title):
                song = self.classifier.classify_song(
                    canonical_title=title, channel_id=cid, channel_display_name=self.channel_names[cid],
                )
                self.assertEqual([a.name for a in act_classifier.chart_acts(song)], credited)


if __name__ == "__main__":
    unittest.main()
