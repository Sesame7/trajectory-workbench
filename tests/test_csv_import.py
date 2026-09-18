import pandas as pd
import pytest

from algorithms.filtering import kalman_cv
from algorithms.simplification import simplify_lttb
from core.playback import Timeline, current_positions, history_until
from data.csv_import import load_csv_trajectory
from visualization.trajectory_plot import trajectory_figure

HEADER = "track_id,timestamp,x,y\n"


def test_single_track_numeric_csv_preserves_values_order_and_source(tmp_path):
    content = (HEADER + "001,10,1,-2\n001,10.25,3,4\n001,12,5,6\n").encode()
    path = tmp_path / "track.csv"
    path.write_bytes(content)
    track = load_csv_trajectory(path.read_bytes())
    assert path.read_bytes() == content
    assert track["track_id"].tolist() == ["001"] * 3
    assert track["timestamp"].tolist() == [10, 10.25, 12]
    assert track[["x", "y"]].values.tolist() == [[1, -2], [3, 4], [5, 6]]
    timeline = Timeline.from_tracks(track)
    assert timeline.samples == (0, 0.25, 2)
    history = history_until(track, timeline.timestamp_at(0.25))
    assert current_positions(history)["x"].tolist() == [3]
    simplified = simplify_lttb(track, 2).tracks
    filtered = kalman_cv(track).tracks
    assert simplified is not None
    assert filtered is not None
    assert len(simplified) == 2
    assert len(filtered) == 3
    figure = trajectory_figure(track, current_time=10.25).to_plotly_json()
    assert figure["layout"]["yaxis"]["scaleanchor"] == "x"
    assert figure["data"][-1]["name"] == "Current position (sample)"


def test_interleaved_tracks_are_validated_individually():
    track = load_csv_trajectory((HEADER + "a,10,1,2\nb,0,4,5\na,11,2,3\nb,2,6,7\n").encode())
    assert track["track_id"].tolist() == ["a", "b", "a", "b"]
    selected = track.loc[track["track_id"] == "b"].copy()
    assert Timeline.from_tracks(selected).samples == (0, 2)
    assert selected["x"].tolist() == [4, 6]


@pytest.mark.parametrize(
    "stamps",
    [
        ("2026-01-01T12:00:00Z", "2026-01-01T12:00:02.500Z"),
        ("2026-01-01 12:00:00", "2026-01-01 12:00:02.500"),
        ("2026-01-01T13:00:00+01:00", "2026-01-01T12:00:02.500+00:00"),
    ],
)
def test_datetime_csv_supports_playback_and_algorithms(stamps):
    track = load_csv_trajectory((HEADER + f"a,{stamps[0]},1,2\na,{stamps[1]},3,4\n").encode())
    assert str(track["timestamp"].dt.tz) == "UTC"
    timeline = Timeline.from_tracks(track)
    assert timeline.duration == 2.5
    assert timeline.origin == pd.Timestamp("2026-01-01T12:00:00Z")
    assert len(history_until(track, timeline.timestamp_at(1))) == 1
    filtered = kalman_cv(track).tracks
    assert filtered is not None
    assert len(filtered) == 2


def test_bom_quoted_ids_extra_columns_and_single_sample():
    track = load_csv_trajectory(
        '\ufeffy,track_id,x,timestamp,notes\n2,"NA,001",1,-5,ignored\n'.encode()
    )
    assert list(track.columns) == ["track_id", "timestamp", "x", "y"]
    assert track["track_id"].tolist() == ["NA,001"]
    assert Timeline.from_tracks(track).duration == 0


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "CSV is empty"),
        (HEADER, "no trajectory rows"),
        ("timestamp,x,y\n0,1,2", "Missing required CSV columns: track_id"),
        ("track_id,timestamp,x\na,0,1", "Missing required CSV columns: y"),
        ("track_id,timestamp,x,y,x\na,0,1,2,3", "column names must be unique"),
        (HEADER + "a,0,1,2,3", "row 1 has 5 fields"),
        (HEADER + "a,0,1", "row 1 has 3 fields"),
        (HEADER + 'a,0,1,"2', "Malformed CSV"),
        (HEADER + ",0,1,2", "non-empty track_id"),
        (HEADER + " ,0,1,2", "non-empty track_id"),
        (HEADER + "a,0,NaN,2", "Column 'x'.*finite"),
        (HEADER + "a,0,1,inf", "Column 'y'.*finite"),
        (HEADER + "a,0,-inf,2", "Column 'x'.*finite"),
        (HEADER + "a,0,1e999,2", "Column 'x'.*finite"),
        (HEADER + "a,0,text,2", "Column 'x'.*finite"),
        (HEADER + "a,0,1,", "Column 'y'.*finite"),
        (HEADER + "a,,1,2", "Invalid timestamp"),
        (HEADER + "a,not-a-time,1,2", "Invalid timestamp"),
        (HEADER + "a,NaN,1,2", "Invalid timestamp"),
        (HEADER + "a,inf,1,2", "timestamps must be finite"),
        (HEADER + "a,0,1,2\na,2026-01-01,3,4", "mixed or missing"),
        (HEADER + "a,0,1,2\na,,3,4", "mixed or missing"),
        (HEADER + "a,1,1,2\na,0,3,4", "Track 'a'.*strictly increasing"),
        (HEADER + "a,0,1,2\na,0,3,4", "no duplicates"),
        (HEADER + "a,2026-01-02,1,2\na,2026-01-01,3,4", "strictly increasing"),
        (HEADER + "a,2026-02-30,1,2", "Invalid timestamp"),
        (HEADER + "a,0,1,2\nb,1,3,4\nb,0,5,6", "Track 'b'"),
    ],
)
def test_invalid_csv_has_actionable_errors(content, message):
    with pytest.raises(ValueError, match=message):
        load_csv_trajectory(content.encode())


def test_non_utf8_csv_is_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        load_csv_trajectory(b"\xff\xfe")
