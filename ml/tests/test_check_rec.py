from pathlib import Path

import numpy as np
import pytest
from synth import B_WORLD, rotation_device_to_world, write_recording

from ctx.dsp.magnetic import magnetic_components
from ctx.io.annotations import parse_annotation
from ctx.io.check_rec import check_recording, main
from ctx.io.sensorlogger import find_recordings, read_recording, sensor_key


def test_sensor_key_variants():
    assert sensor_key("Magnetometer.csv") == "magnetometer"
    assert sensor_key("MagnetometerUncalibrated.csv") == "magnetometer_uncal"
    assert sensor_key("Accelerometer Uncalibrated.csv") == "accelerometer_uncal"
    assert sensor_key("Metadata.csv") == "metadata"
    assert sensor_key("Camera.csv") is None


def test_reader_uses_column_names(tmp_path):
    rec = read_recording(write_recording(tmp_path / "PILOT_A.zip"))
    t, g = rec.vec("gravity")
    assert t[0] == pytest.approx(0.0)
    assert np.median(np.linalg.norm(g, axis=1)) == pytest.approx(9.80665, abs=1e-3)
    assert rec.standardisation is False
    assert list(rec.annotations["text"]) == ["out walk hand", "lib rot hand", "lib still hand", "x"]


def test_good_recording_is_ok(tmp_path):
    rep = check_recording(write_recording(tmp_path / "PILOT_A.zip"), plot_dir=tmp_path / "png")
    assert rep.verdict == "OK", rep.lines
    assert rep.stats["hz_magnetometer"] == pytest.approx(100.0, rel=0.01)
    assert rep.stats["b_v"] == pytest.approx(40.0, abs=1.0)
    assert rep.stats["b_h"] == pytest.approx(30.0, abs=1.0)
    assert rep.stats["std_abs_cal"] < rep.stats["std_abs_uncal"]
    assert rep.stats["bv_std"] < 0.35 * rep.stats["axis_std"]
    assert rep.plot is not None and rep.plot.is_file()


def test_no_rotation_recording_does_not_claim_calibration(tmp_path):
    # Recording of a place with no `rot` segments and not CAL/PILOT: while walking the field
    # changes because of position, so the validator must NOT issue a calibrated-file verdict
    # (regression of the false "OK calibrated ... when turning" caught by the Batch 0-1 review).
    rec = write_recording(
        tmp_path / "R1lib_A.zip",
        rotate=(1e6, 1e6),  # the phone never turns in a fixed spot
        annotations=[(1.0, "lib walk hand"), (30.0, "lib still hand")],
    )
    rep = check_recording(rec, plot=False)
    assert rep.verdict in ("OK", "OK with warnings"), rep.lines
    joined = "\n".join(rep.lines)
    assert "cannot be determined without fixed-spot turning" in joined
    assert not any("calibrated =" in ln and "when turning" in ln for ln in rep.lines)
    assert "invariance not checked" in joined
    # The calibration verdict must count neither as OK nor as FAIL.
    assert all("calibrated =" not in f for f in rep.fails)


def test_standardisation_on_fails(tmp_path):
    rep = check_recording(write_recording(tmp_path / "bad.zip", standardisation=True), plot=False)
    assert rep.verdict == "FAIL"
    assert any("Standardise" in f for f in rep.fails)
    assert any("B_v negative" in f for f in rep.fails)


def test_low_rate_fails(tmp_path):
    rep = check_recording(write_recording(tmp_path / "slow.zip", hz=20.0), plot=False)
    assert rep.verdict == "FAIL"


def test_find_zip_and_folder(tmp_path):
    write_recording(tmp_path / "A" / "R1lib_A.zip")
    write_recording(tmp_path / "B" / "R1lib_B", as_zip=False)
    found = find_recordings(tmp_path)
    assert {p.name for p in found} == {"R1lib_A.zip", "R1lib_B"}
    assert main([str(tmp_path), "--no-plot"]) == 0


def test_parse_annotation_codes():
    lab = parse_annotation(" lib still hand ")
    assert (lab.kind, lab.place, lab.activity, lab.placement) == ("state", "library", "still", "hand")
    assert parse_annotation("out veh pkt").activity == "vehicle"
    assert parse_annotation("x").kind == "discard"
    assert parse_annotation("test").kind == "test"
    assert parse_annotation("lib stil hand").kind == "unknown"


def test_magnetic_components_are_rotation_invariant():
    rng = np.random.default_rng(1)
    n = 500
    r = rotation_device_to_world(*(rng.uniform(-np.pi, np.pi, n) for _ in range(3)))
    b_d = np.einsum("nji,j->ni", r, B_WORLD)
    down_d = np.einsum("nji,j->ni", r, np.array([0.0, 0.0, -1.0]))
    comps = magnetic_components(b_d, down_d)
    np.testing.assert_allclose(comps[:, 0], 40.0, atol=1e-9)
    np.testing.assert_allclose(comps[:, 1], 30.0, atol=1e-9)
    np.testing.assert_allclose(comps[:, 2], 50.0, atol=1e-9)


@pytest.mark.skipif(not Path(__file__).resolve().parents[2].joinpath("data", "samples").is_dir(),
                    reason="no data/samples/")
def test_team_samples_are_readable():
    samples = Path(__file__).resolve().parents[2] / "data" / "samples"
    for path in find_recordings(samples):
        rec = read_recording(path)
        assert rec.tables, f"{path} has no readable CSVs"
