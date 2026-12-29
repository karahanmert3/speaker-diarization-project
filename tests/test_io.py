import pytest

from ee578_diarization.io import (
    as_segments,
    crop_segments,
    read_ami_segments,
    read_segments,
    read_textgrid,
    write_csv,
    write_rttm,
)

ROWS = [{"start": 0.5, "end": 1.25, "speaker": "Mert"},
        {"start": 2.0, "end": 3.0, "speaker": "Çağrı"}]

LONG_TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 5.5
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "speakers"
        xmin = 0
        xmax = 5.5
        intervals: size = 4
        intervals [1]:
            xmin = 0
            xmax = 1
            text = ""
        intervals [2]:
            xmin = 1
            xmax = 2.5
            text = "S1"
        intervals [3]:
            xmin = 2.5
            xmax = 4
            text = "Speaker ""two"" 2"
        intervals [4]:
            xmin = 4
            xmax = 5.5
            text = "OVERLAP"
    item [2]:
        class = "TextTier"
        name = "notes"
        xmin = 0
        xmax = 5.5
        points: size = 1
        points [1]:
            number = 1.5
            mark = "cough"
'''

SHORT_TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

0
3
<exists>
2
"IntervalTier"
"Mert"
0
3
2
0
1
"x"
1
3
""
"IntervalTier"
"Yusuf"
0
3
2
0
2
"sil"
2
3
"x"
'''


@pytest.mark.parametrize("suffix", [".csv", ".rttm"])
def test_round_trip(tmp_path, suffix):
    path = tmp_path / f"a{suffix}"
    if suffix == ".csv":
        write_csv(ROWS, path)
    else:
        write_rttm(ROWS, path, "my recording")
    assert read_segments(path).to_dict("records") == ROWS


def test_csv_column_variants(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Segment_Start, segment_end,Speaker_ID\n0,1,A\n1,2,B\n")
    assert read_segments(path)["speaker"].tolist() == ["A", "B"]


def test_numeric_speaker_names_stay_text(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("start,end,speaker\n0,1,01\n1,2,02\n")
    assert read_segments(path)["speaker"].tolist() == ["01", "02"]


def test_whitespace_text(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.0 1.0 A\n1 1.0 2.0 B\n")
    assert read_segments(path)["end"].tolist() == [1.0, 2.0]


def test_invalid_segments(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("start,stop\n0,1\n")
    with pytest.raises(ValueError, match="missing column"):
        read_segments(path)
    with pytest.raises(ValueError, match="ends before"):
        as_segments([{"start": 2, "end": 1, "speaker": "A"}])
    with pytest.raises(FileNotFoundError):
        read_segments(tmp_path / "missing.csv")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_long_textgrid(tmp_path, encoding):
    path = tmp_path / "a.TextGrid"
    path.write_text(LONG_TEXTGRID, encoding=encoding)
    assert read_segments(path).to_dict("records") == [
        {"start": 1.0, "end": 2.5, "speaker": "S1"},
        {"start": 2.5, "end": 4.0, "speaker": 'Speaker "two" 2'},
        {"start": 4.0, "end": 5.5, "speaker": "OVERLAP"}]


def test_short_textgrid_with_one_tier_per_speaker(tmp_path):
    path = tmp_path / "a.TextGrid"
    path.write_text(SHORT_TEXTGRID)
    assert read_textgrid(path, tier_per_speaker=True).to_dict("records") == [
        {"start": 0.0, "end": 1.0, "speaker": "Mert"},
        {"start": 2.0, "end": 3.0, "speaker": "Yusuf"}]
    with pytest.raises(ValueError, match="several tiers"):
        read_textgrid(path)
    with pytest.raises(ValueError, match="no tier named"):
        read_textgrid(path, tier="nobody")


def test_damaged_textgrid(tmp_path):
    path = tmp_path / "a.TextGrid"
    path.write_text(LONG_TEXTGRID[:400])
    with pytest.raises(ValueError, match="damaged"):
        read_textgrid(path)
    path.write_text("hello")
    with pytest.raises(ValueError, match="not a Praat"):
        read_textgrid(path)


@pytest.fixture
def ami_folder(tmp_path):
    for session, speaker, start in [("ES2003a", "A", 1), ("ES2003b", "A", 5), ("ES2003b", "B", 7)]:
        (tmp_path / f"{session}.{speaker}.segments.xml").write_text(
            '<?xml version="1.0"?><nite:root nite:id="x" xmlns:nite="http://nite.sourceforge.net/">'
            f'<segment nite:id="s" channel="0" transcriber_start="{start}" '
            f'transcriber_end="{start + 2}"/></nite:root>')
    return tmp_path


def test_ami_reads_one_session(ami_folder):
    assert read_ami_segments("ES2003b", ami_folder).to_dict("records") == [
        {"start": 5.0, "end": 7.0, "speaker": "A"}, {"start": 7.0, "end": 9.0, "speaker": "B"}]


def test_ami_refuses_to_mix_sessions(ami_folder):
    with pytest.raises(FileNotFoundError, match="ES2003a"):
        read_ami_segments("ES2003", ami_folder)


def test_crop():
    cropped = crop_segments(as_segments(ROWS), 1.0, 2.5)
    assert cropped[["start", "end"]].values.tolist() == [[0.0, 0.25], [1.0, 1.5]]
    kept = crop_segments(as_segments(ROWS), 1.0, 2.5, shift=False)
    assert kept["start"].tolist() == [1.0, 2.0]
