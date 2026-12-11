"""evaluate.py: ablation runs, report contents, NO SIGN handling, set naming."""
import json
import os

import pytest

import evaluate
from helpers import spell, stream
from word_assembly import Trie
from word_assembly.pipeline import replay_clip

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = os.path.join(HERE, "word_assembly", "vocabulary.txt")
NAMES = ["full", "no bounce", "no early commit", "no merge", "no correction", "none"]


def write_clip(path, phrase, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "clip", "phrase": phrase}) + "\n")
        for fr in frames:
            f.write(json.dumps(dict(fr, type="frame")) + "\n")
    return str(path)


def letter_clip(tmp_path, name="cat.jsonl", phrase="CAT"):
    return write_clip(tmp_path / name, phrase, stream(spell(phrase.replace(" ", "")) + [(None, 0, 3.5)]))


def letter_hop_clip(tmp_path):
    # LETTER with the double T written by a 0.55 palm hop (55 px at palm 100).
    hop = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)
    segs = (spell("LE") + [("X", 0.4, 0.2), ("T", 0.95, 0.6), ("T", 0.95, 0.5, hop),
            ("X", 0.4, 0.2)] + spell("ER") + [(None, 0, 3.5)])
    return write_clip(tmp_path / "letter.jsonl", "LETTER", stream(segs))


def no_sign_clip(tmp_path):
    # 10 s of relaxed hand: one confident B for long enough to commit, then nothing.
    segs = [(None, 0, 2.0), ("B", 0.95, 0.8), (None, 0, 7.2)]
    return write_clip(tmp_path / "nosign.jsonl", "NO SIGN", stream(segs))


@pytest.fixture(scope="module")
def trie():
    return Trie.from_file(VOCAB)


def test_configs_change_the_settings():
    cfg = dict(evaluate.CONFIGS)
    assert list(cfg) == NAMES
    assert cfg["no bounce"].use_bounce is False
    assert cfg["no early commit"].use_early_commit is False
    assert cfg["no merge"].use_merge is False
    assert cfg["no correction"].use_correction is False
    none = cfg["none"]
    assert not (none.use_bounce or none.use_early_commit or none.use_merge or none.use_correction)
    full = cfg["full"]
    assert full.use_bounce and full.use_early_commit and full.use_merge and full.use_correction


def test_run_matches_replay_clip(tmp_path, trie):
    p = letter_clip(tmp_path)
    _, frames = evaluate.read_clip(p)
    assert evaluate.run(frames, trie, evaluate.Settings()) == replay_clip(p, trie)[1]


def test_all_configs_run_and_appear_in_report(tmp_path, trie):
    p = letter_clip(tmp_path)
    clips = evaluate.evaluate([p], trie)
    assert set(clips[0]["results"]) == set(NAMES)
    assert clips[0]["results"]["full"]["output"] == "CAT"
    assert clips[0]["results"]["full"]["cer"] == 0
    text = evaluate.report(clips, "tuning", "stored predictions", VOCAB)
    for n in NAMES:
        assert f"| {n} |" in text
    assert evaluate.ONE_SIGNER in text
    assert evaluate.TUNING_NOTE in text
    assert "spaces removed" in text
    rows = evaluate.csv_rows(clips, "tuning")
    assert [r["config"] for r in rows] == NAMES
    assert set(rows[0]) == set(evaluate.CSV_FIELDS)


def test_no_bounce_loses_the_double_letter(tmp_path, trie):
    clips = evaluate.evaluate([letter_hop_clip(tmp_path)], trie)
    r = clips[0]["results"]
    assert r["full"]["output"] == "LETTER"
    # Without bounce and without correction the second T is gone.
    assert r["none"]["output"] == "LETER"
    assert r["none"]["cer"] > r["full"]["cer"]
    # Without bounce only, correction may repair LETER, so compare the raw letters.
    no_corr = evaluate.run(evaluate.read_clip(clips[0]["path"])[1], trie,
                           evaluate.replace(evaluate.Settings(), use_correction=False))
    no_both = evaluate.run(evaluate.read_clip(clips[0]["path"])[1], trie,
                           evaluate.replace(evaluate.Settings(), use_correction=False,
                                            use_bounce=False))
    assert no_corr == "LETTER" and no_both == "LETER"


def test_no_bounce_output_differs_from_full(tmp_path, trie):
    # KISS is not in the vocabulary, so correction keeps KIS as signed (it protects
    # names). Only the bounce can write the second S.
    hop = lambda i, n: 300 + 55 * min(1.0, (i + 1) / 8)
    segs = spell("KIS") + [("S", 0.95, 0.5, hop), (None, 0, 3.5)]
    p = write_clip(tmp_path / "kiss.jsonl", "KISS", stream(segs))
    clips = evaluate.evaluate([p], trie)
    r = clips[0]["results"]
    assert r["full"]["output"] == "KISS"
    assert r["no bounce"]["output"] == "KIS"
    assert r["no bounce"]["cer"] == pytest.approx(1 / 4)
    rows = {row["config"]: row for row in evaluate.ablation(clips)}
    assert rows["full"]["mean_cer"] == 0
    assert rows["no bounce"]["del"] == 1
    assert rows["no bounce"]["d_cer"] == pytest.approx(0.25)
    assert rows["no bounce"]["d_wer"] == pytest.approx(1.0)


def test_no_sign_clip_is_scored_as_false_letters(tmp_path, trie):
    ns = no_sign_clip(tmp_path)
    cat = letter_clip(tmp_path)
    clips = evaluate.evaluate([cat, ns], trie)
    nc = clips[1]
    assert nc["ref"] == ""
    assert nc["results"]["full"]["cer"] is None and nc["results"]["full"]["wer"] is None
    fl = evaluate.false_letters(clips)
    assert [r["config"] for r in fl] == NAMES
    full = fl[0]
    assert full["letters"] == 1 and full["output"] == "B"
    assert full["per_minute"] == pytest.approx(1 / (nc["duration"] / 60))
    # The NO SIGN clip does not enter the CER and WER means.
    rows = {r["config"]: r for r in evaluate.ablation(clips)}
    assert rows["full"]["mean_cer"] == 0
    text = evaluate.report(clips, "tuning", "stored predictions", VOCAB)
    assert "NO SIGN clips" in text and "nosign.jsonl" in text
    csv_ns = [r for r in evaluate.csv_rows(clips, "tuning") if r["clip"] == "nosign.jsonl"]
    assert csv_ns[0]["cer"] == "" and csv_ns[0]["output"] == "B"


def test_set_naming(tmp_path):
    test_clip = letter_clip(tmp_path / "recordings" / "clips")
    tuning_clip = letter_clip(tmp_path / "recordings_tuning" / "clips")
    assert evaluate.set_name([test_clip]) == "test"
    assert evaluate.set_name([tuning_clip]) == "tuning"
    assert evaluate.set_name([test_clip, tuning_clip]) == "tuning"
    assert evaluate.set_name([str(tmp_path / "other.jsonl")]) == "tuning"


def test_test_set_report_has_no_tuning_note(tmp_path, trie):
    clips = evaluate.evaluate([letter_clip(tmp_path)], trie)
    text = evaluate.report(clips, "test", "stored predictions", VOCAB)
    assert evaluate.ONE_SIGNER in text
    assert evaluate.TUNING_NOTE not in text


def test_main_writes_md_and_csv_into_out(tmp_path):
    clip_dir = tmp_path / "recordings_tuning" / "clips"
    letter_clip(clip_dir)
    out = tmp_path / "out"
    md, cs = evaluate.main(["--clips", str(clip_dir / "*.jsonl"), "--vocab", VOCAB,
                            "--out", str(out)])
    assert os.path.basename(md).startswith("eval_tuning_") and md.endswith(".md")
    assert os.path.exists(md) and os.path.exists(cs)
    with open(cs, encoding="utf-8") as f:
        assert f.readline().strip() == ",".join(evaluate.CSV_FIELDS)
        assert len(f.readlines()) == len(NAMES)


def test_per_letter_counts_extra_and_replaced():
    clips = [{"ref": "I LOVE", "results": {"full": {"output": "I LOVCE"}}},
             {"ref": "AB", "results": {"full": {"output": "AC"}}}]
    rows = {r["letter"]: r for r in evaluate.per_letter(clips)}
    assert rows["C"]["extra"] == 1
    assert rows["B"]["replaced"] == {"C": 1}
    assert rows["O"]["correct"] == 1


def test_labels_fallback_strips_bom():
    labels = evaluate.load_labels({}, os.path.join(HERE, evaluate.DEFAULT_LABELS))
    assert labels[0] == "A" and len(labels) == 24


REAL_CLIP = os.path.join(HERE, "recordings_tuning", "clips", "sign_tuning_I_LOVE_COFFEE_drop.jsonl")
REAL_MODEL = os.path.join(HERE, "model", "keypoint_classifier", "keypoint_classifier.tflite")


@pytest.mark.skipif(not os.path.exists(REAL_CLIP), reason="tuning clip not present")
def test_reclassifying_real_clip_gives_same_output(trie, monkeypatch):
    pytest.importorskip("tensorflow")
    monkeypatch.chdir(HERE)   # app.py and the model package use paths relative to this folder
    stored = evaluate.evaluate([REAL_CLIP], trie)
    reclassified = evaluate.evaluate([REAL_CLIP], trie, letter_model=REAL_MODEL)
    assert reclassified[0]["results"]["full"]["output"] == stored[0]["results"]["full"]["output"]
    # Frame level check: the same letters as the recorder stored.
    header, frames = evaluate.read_clip(REAL_CLIP)
    new = evaluate.Reclassifier(REAL_MODEL).frames(frames, evaluate.load_labels(header))
    hand = [(a, b) for a, b in zip(frames, new) if a.get("hand")]
    same = sum(a["letter"] == b["letter"] for a, b in hand)
    assert same == len(hand)
