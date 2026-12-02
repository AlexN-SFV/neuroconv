"""Tests for the EEGLABRecordingInterface.

These tests build small synthetic EEGLAB datasets (both the self-contained ``.set`` layout and the
``.set`` + ``.fdt`` pair layout) so they run without any external data or network access.
"""

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pynwb import NWBHDF5IO
from scipy.io import savemat

from neuroconv.datainterfaces import EEGLABRecordingInterface

SAMPLING_FREQUENCY = 128.0
NUMBER_OF_CHANNELS = 4
NUMBER_OF_POINTS = 500
CHANNEL_LABELS = ["Fz", "Cz", "Pz", "Oz"]


def _make_eeg_struct(data_field, *, with_events: bool = True, trials: int = 1) -> dict:
    """Build a MATLAB-style EEG struct dict. ``data_field`` is either an array (inline) or a filename."""
    chanlocs = dict(
        labels=CHANNEL_LABELS,
        X=np.arange(NUMBER_OF_CHANNELS, dtype="float64"),
        Y=np.arange(NUMBER_OF_CHANNELS, dtype="float64") + 10.0,
        Z=np.arange(NUMBER_OF_CHANNELS, dtype="float64") + 20.0,
    )
    eeg = dict(
        setname="synthetic",
        srate=SAMPLING_FREQUENCY,
        nbchan=NUMBER_OF_CHANNELS,
        pnts=NUMBER_OF_POINTS,
        trials=trials,
        xmin=0.0,
        data=data_field,
        chanlocs=chanlocs,
    )
    if with_events:
        eeg["event"] = dict(
            type=["stim", "resp", "stim"],
            latency=np.array([1.0, 129.0, 257.0]),  # 1-based sample indices
        )
    return eeg


def _make_epoched_eeg_struct(traces_3d, urevent_latencies, xmin) -> dict:
    """Build an epoched EEG struct (with ``urevent``) so real per-epoch onsets are recoverable.

    ``traces_3d`` is ``(n_channels, n_points, n_trials)``; ``urevent_latencies`` are the 1-based
    original-recording sample latencies of each epoch's time-locking event.
    """
    number_of_channels, number_of_points, number_of_trials = traces_3d.shape
    chanlocs = dict(
        labels=CHANNEL_LABELS,
        X=np.arange(number_of_channels, dtype="float64"),
        Y=np.arange(number_of_channels, dtype="float64") + 10.0,
        Z=np.arange(number_of_channels, dtype="float64") + 20.0,
    )
    lock_within_sample = 1.0 - xmin * SAMPLING_FREQUENCY  # 1-based within-epoch sample at t_rel == 0
    # One time-locking event per epoch; its concatenated latency is (epoch)*pnts + within-epoch sample.
    event = dict(
        type=["stim"] * number_of_trials,
        latency=np.array([epoch * number_of_points + lock_within_sample for epoch in range(number_of_trials)]),
        epoch=np.arange(1, number_of_trials + 1),
        urevent=np.arange(1, number_of_trials + 1),
    )
    urevent = dict(type=["stim"] * number_of_trials, latency=np.asarray(urevent_latencies, dtype="float64"))
    return dict(
        setname="synthetic-epoched",
        srate=SAMPLING_FREQUENCY,
        nbchan=number_of_channels,
        pnts=number_of_points,
        trials=number_of_trials,
        xmin=xmin,
        data=traces_3d,
        chanlocs=chanlocs,
        event=event,
        urevent=urevent,
    )


@pytest.fixture
def microvolt_traces() -> np.ndarray:
    """Deterministic (n_channels, n_points) traces in microvolts."""
    rng = np.random.default_rng(seed=0)
    return (rng.standard_normal((NUMBER_OF_CHANNELS, NUMBER_OF_POINTS)) * 20.0).astype("float32")


@pytest.fixture
def pair_set_path(tmp_path, microvolt_traces):
    """A .set file referencing an external .fdt file."""
    fdt_path = tmp_path / "pair.fdt"
    # EEGLAB .fdt is float32 in column-major (n_channels, n_points) order.
    microvolt_traces.T.astype("<f4").tofile(fdt_path)
    set_path = tmp_path / "pair.set"
    savemat(str(set_path), {"EEG": _make_eeg_struct("pair.fdt")}, do_compression=True)
    return set_path


@pytest.fixture
def inline_set_path(tmp_path, microvolt_traces):
    """A self-contained .set file with inline data."""
    set_path = tmp_path / "inline.set"
    savemat(str(set_path), {"EEG": _make_eeg_struct(microvolt_traces)}, do_compression=True)
    return set_path


def _session_metadata(interface):
    metadata = interface.get_metadata()
    metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return metadata


class TestEEGLABRecordingInterface:
    def test_inline_layout_traces_and_events(self, inline_set_path, microvolt_traces, tmp_path):
        interface = EEGLABRecordingInterface(file_path=inline_set_path)
        nwbfile_path = tmp_path / "inline.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=_session_metadata(interface), overwrite=True)

        with NWBHDF5IO(path=str(nwbfile_path), mode="r") as io:
            nwbfile = io.read()
            electrical_series = nwbfile.acquisition["ElectricalSeries"]
            # Data is written in volts; the source is in microvolts.
            written_microvolts = electrical_series.data[:] * electrical_series.conversion * 1e6
            np.testing.assert_allclose(written_microvolts, microvolt_traces.T, atol=1e-2)

            # Channel names and locations land in the electrodes table.
            electrodes = nwbfile.electrodes.to_dataframe()
            assert list(electrodes["channel_name"]) == CHANNEL_LABELS
            assert {"rel_x", "rel_y", "rel_z"}.issubset(electrodes.columns)

            # Events are written to a TimeIntervals table.
            events = nwbfile.intervals["events"]
            assert list(events["label"][:]) == ["stim", "resp", "stim"]
            np.testing.assert_allclose(
                events["start_time"][:], [0.0, 128.0 / SAMPLING_FREQUENCY, 256.0 / SAMPLING_FREQUENCY]
            )

    def test_pair_and_inline_layouts_match(self, pair_set_path, inline_set_path):
        """Both EEGLAB layouts must produce equivalent recordings."""
        pair_interface = EEGLABRecordingInterface(file_path=pair_set_path)
        inline_interface = EEGLABRecordingInterface(file_path=inline_set_path)

        np.testing.assert_allclose(
            pair_interface.recording_extractor.get_traces(),
            inline_interface.recording_extractor.get_traces(),
            atol=1e-3,
        )
        assert list(pair_interface.recording_extractor.get_channel_ids()) == CHANNEL_LABELS
        assert list(inline_interface.recording_extractor.get_channel_ids()) == CHANNEL_LABELS
        assert len(pair_interface._eeglab_events) == len(inline_interface._eeglab_events) == 3

    def test_write_events_false(self, inline_set_path):
        interface = EEGLABRecordingInterface(file_path=inline_set_path)
        nwbfile = interface.create_nwbfile(metadata=_session_metadata(interface), write_events=False)
        assert nwbfile.intervals is None or "events" not in nwbfile.intervals

    def test_epoched_writes_one_series_per_epoch_in_one_file(self, tmp_path):
        """Epoched data → one ElectricalSeries per epoch in a single file, on the shared real timeline."""
        number_of_trials = 3
        xmin = -1.0
        rng = np.random.default_rng(seed=1)
        traces = (rng.standard_normal((NUMBER_OF_CHANNELS, NUMBER_OF_POINTS, number_of_trials)) * 20.0).astype(
            "float32"
        )
        # Real (original-recording) latencies of each epoch's time-locking event — distinct and ordered.
        urevent_latencies = [129.0, 2000.0, 5000.0]
        set_path = tmp_path / "epoched.set"
        savemat(str(set_path), {"EEG": _make_epoched_eeg_struct(traces, urevent_latencies, xmin)}, do_compression=True)

        interface = EEGLABRecordingInterface(file_path=set_path)
        assert interface.is_epoched

        nwbfile_path = tmp_path / "epoched.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=_session_metadata(interface), overwrite=True)

        expected_onsets = [(latency - 1.0) / SAMPLING_FREQUENCY + xmin for latency in urevent_latencies]
        with NWBHDF5IO(path=str(nwbfile_path), mode="r") as io:
            nwbfile = io.read()
            # One ElectricalSeries per epoch (marked with "Epoch"), all in the same file.
            names = sorted(nwbfile.acquisition.keys())
            assert names == ["ElectricalSeriesEpoch0", "ElectricalSeriesEpoch1", "ElectricalSeriesEpoch2"]
            # A single shared electrodes table.
            assert len(nwbfile.electrodes) == NUMBER_OF_CHANNELS
            for index, name in enumerate(names):
                electrical_series = nwbfile.acquisition[name]
                assert electrical_series.data.shape == (NUMBER_OF_POINTS, NUMBER_OF_CHANNELS)
                # Real per-epoch start time on the shared session timeline (starting_time + rate).
                assert electrical_series.starting_time == pytest.approx(expected_onsets[index], abs=1e-6)
                assert electrical_series.rate == pytest.approx(SAMPLING_FREQUENCY)
                written_microvolts = electrical_series.data[:] * electrical_series.conversion * 1e6
                np.testing.assert_allclose(written_microvolts, traces[:, :, index].T, atol=1e-2)

            # Per-epoch boundaries in the epochs table (real times + locking-event label).
            epochs = nwbfile.epochs.to_dataframe()
            assert len(epochs) == number_of_trials
            np.testing.assert_allclose(epochs["start_time"], expected_onsets, atol=1e-6)
            assert list(epochs["epoch_index"]) == [0, 1, 2]
            assert list(epochs["label"]) == ["stim", "stim", "stim"]

            # Events come from urevent (unique) at real times.
            events = nwbfile.intervals["events"]
            assert len(events) == number_of_trials
            np.testing.assert_allclose(
                events["start_time"][:],
                [(latency - 1.0) / SAMPLING_FREQUENCY for latency in urevent_latencies],
                atol=1e-6,
            )

    def test_epoched_write_epochs_false(self, tmp_path):
        rng = np.random.default_rng(seed=2)
        traces = (rng.standard_normal((NUMBER_OF_CHANNELS, NUMBER_OF_POINTS, 2)) * 20.0).astype("float32")
        set_path = tmp_path / "epoched.set"
        savemat(str(set_path), {"EEG": _make_epoched_eeg_struct(traces, [129.0, 2000.0], -1.0)}, do_compression=True)

        interface = EEGLABRecordingInterface(file_path=set_path)
        nwbfile = interface.create_nwbfile(metadata=_session_metadata(interface), write_epochs=False)
        assert nwbfile.epochs is None
        assert len(nwbfile.acquisition) == 2

    def test_continuous_has_no_epochs_table(self, inline_set_path):
        interface = EEGLABRecordingInterface(file_path=inline_set_path)
        nwbfile = interface.create_nwbfile(metadata=_session_metadata(interface))
        assert list(nwbfile.acquisition.keys()) == ["ElectricalSeries"]
        assert nwbfile.epochs is None

    def test_subject_id_from_eeg_subject_by_default(self, tmp_path, microvolt_traces):
        """By default subject_id comes from EEG.subject and BIDS.pInfo demographics are NOT imported."""
        eeg = _make_eeg_struct(microvolt_traces)
        eeg["subject"] = "S07"
        eeg["BIDS"] = dict(pInfo=[["participant_id", "Gender", "Age"], ["S07", "F", 34]])
        set_path = tmp_path / "with_subject.set"
        savemat(str(set_path), {"EEG": eeg}, do_compression=True)

        subject = EEGLABRecordingInterface(file_path=set_path).get_metadata()["Subject"]
        assert subject["subject_id"] == "S07"
        # pInfo demographics are opt-in, so sex/age are NOT read from BIDS (only the default sex).
        assert subject["sex"] == "U"
        assert "age" not in subject

    def test_bids_demographics_imported_when_opted_in(self, tmp_path, microvolt_traces):
        eeg = _make_eeg_struct(microvolt_traces)
        eeg["subject"] = "S07"
        eeg["BIDS"] = dict(pInfo=[["participant_id", "Gender", "Age"], ["S07", "F", 34]])
        set_path = tmp_path / "with_subject.set"
        savemat(str(set_path), {"EEG": eeg}, do_compression=True)

        interface = EEGLABRecordingInterface(file_path=set_path, import_bids_subject_metadata=True)
        subject = interface.get_metadata()["Subject"]
        assert subject["subject_id"] == "S07"
        assert subject["sex"] == "F"
        assert subject["age"] == "P34Y"

    def test_opted_in_but_bids_empty_yields_only_subject_id(self, tmp_path, microvolt_traces):
        """Opting in but with an empty pInfo (ds004588-style) still yields only subject_id + defaults."""
        eeg = _make_eeg_struct(microvolt_traces)
        eeg["subject"] = "S01"
        eeg["BIDS"] = dict(pInfo=[["participant_id", "Gender", "Age"], ["S1", np.array([]), np.array([])]])
        set_path = tmp_path / "partial_subject.set"
        savemat(str(set_path), {"EEG": eeg}, do_compression=True)

        subject = EEGLABRecordingInterface(file_path=set_path, import_bids_subject_metadata=True).get_metadata()[
            "Subject"
        ]
        assert subject["subject_id"] == "S01"  # from EEG.subject
        assert subject["sex"] == "U"
        assert subject["species"] == "Unknown species"
        assert "age" not in subject

    def test_no_subject_metadata_when_absent(self, inline_set_path):
        """No Subject block is fabricated when the .set has no subject info."""
        metadata = EEGLABRecordingInterface(file_path=inline_set_path).get_metadata()
        assert "subject_id" not in metadata.get("Subject", {})

    def test_missing_channel_locations(self, tmp_path, microvolt_traces):
        """Channels lacking a location (e.g. EOG) are handled without error."""
        eeg = _make_eeg_struct(microvolt_traces)
        # Emulate EEGLAB storing an empty coordinate for a channel without a location.
        eeg["chanlocs"]["X"] = [0.0, np.array([]), 2.0, 3.0]
        eeg["chanlocs"]["Y"] = [10.0, np.array([]), 12.0, 13.0]
        eeg["chanlocs"]["Z"] = [20.0, np.array([]), 22.0, 23.0]
        set_path = tmp_path / "missing_loc.set"
        savemat(str(set_path), {"EEG": eeg}, do_compression=True)

        interface = EEGLABRecordingInterface(file_path=set_path)
        nwbfile = interface.create_nwbfile(metadata=_session_metadata(interface))
        electrodes = nwbfile.electrodes.to_dataframe()
        assert np.isnan(electrodes["rel_x"].iloc[1])
        assert not np.isnan(electrodes["rel_x"].iloc[0])

    def test_missing_fdt_raises(self, tmp_path):
        set_path = tmp_path / "broken.set"
        savemat(str(set_path), {"EEG": _make_eeg_struct("does_not_exist.fdt")}, do_compression=True)
        with pytest.raises(FileNotFoundError, match="does_not_exist.fdt"):
            EEGLABRecordingInterface(file_path=set_path)


def _write_epoched_set(path, *, seed, label, urevent_latencies=(129.0, 2000.0)):
    """An epoched .set whose time-locking events all have type ``label``."""
    rng = np.random.default_rng(seed=seed)
    traces = (rng.standard_normal((NUMBER_OF_CHANNELS, NUMBER_OF_POINTS, len(urevent_latencies))) * 20.0).astype(
        "float32"
    )
    eeg = _make_epoched_eeg_struct(traces, list(urevent_latencies), -1.0)
    eeg["event"]["type"] = [label] * len(urevent_latencies)
    eeg["urevent"]["type"] = [label] * len(urevent_latencies)
    savemat(str(path), {"EEG": eeg}, do_compression=True)
    return path


def _convert_through_pipe(tmp_path, interfaces):
    """Write the interfaces into one NWB file through a ConverterPipe; return its events and epochs tables."""
    from neuroconv import ConverterPipe

    converter = ConverterPipe(data_interfaces={interface.metadata_key: interface for interface in interfaces})
    metadata = converter.get_metadata()
    metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for interface in interfaces:
        metadata["Ecephys"]["ElectricalSeries"][interface.metadata_key]["name"] = f"{interface.metadata_key}_series"

    nwbfile_path = tmp_path / "pipe.nwb"
    converter.run_conversion(nwbfile_path=str(nwbfile_path), metadata=metadata, overwrite=True)
    with NWBHDF5IO(str(nwbfile_path), "r") as io:
        nwbfile = io.read()
        # Every epoch of every interface reaches the file as its own series, whatever happens to the tables.
        assert len(nwbfile.acquisition) == sum(
            interface.recording_extractor.get_num_segments() for interface in interfaces
        )
        epochs = nwbfile.epochs.to_dataframe() if nwbfile.epochs is not None else None
        return nwbfile.intervals["events"].to_dataframe(), epochs


class TestEEGLABInterfacesSharingOneNWBFile:
    def test_two_continuous_files_in_one_converter_pipe_keep_both_files_events(self, tmp_path, microvolt_traces):
        """The second file's events table used to be added under the same name, which raised."""
        first = tmp_path / "first.set"
        savemat(str(first), {"EEG": _make_eeg_struct(microvolt_traces)}, do_compression=True)
        eeg = _make_eeg_struct(microvolt_traces * 2)
        eeg["event"] = dict(type=["blink"], latency=np.array([65.0]))
        second = tmp_path / "second.set"
        savemat(str(second), {"EEG": eeg}, do_compression=True)

        interfaces = [
            EEGLABRecordingInterface(file_path=first, metadata_key="first"),
            EEGLABRecordingInterface(file_path=second, metadata_key="second"),
        ]
        events, epochs = _convert_through_pipe(tmp_path, interfaces)

        assert list(events["label"]) == ["stim", "resp", "stim", "blink"]
        assert list(events["source_file"]) == ["first.set"] * 3 + ["second.set"]
        np.testing.assert_allclose(events["start_time"], [0.0, 1.0, 2.0, 0.5])
        assert epochs is None

    def test_two_epoched_files_share_the_epochs_table(self, tmp_path):
        """Both files' epochs are kept, and source_file tells apart the two epoch 0s."""
        interfaces = [
            EEGLABRecordingInterface(
                file_path=_write_epoched_set(tmp_path / "a.set", seed=1, label="go"), metadata_key="a"
            ),
            EEGLABRecordingInterface(
                file_path=_write_epoched_set(
                    tmp_path / "b.set", seed=2, label="stop", urevent_latencies=(500.0, 900.0)
                ),
                metadata_key="b",
            ),
        ]
        events, epochs = _convert_through_pipe(tmp_path, interfaces)

        assert list(epochs["epoch_index"]) == [0, 1, 0, 1]
        assert list(epochs["label"]) == ["go", "go", "stop", "stop"]
        assert list(epochs["source_file"]) == ["a.set", "a.set", "b.set", "b.set"]
        np.testing.assert_allclose(
            epochs["start_time"], [0.0, 1999.0 / 128 - 1.0, 499.0 / 128 - 1.0, 899.0 / 128 - 1.0]
        )
        assert list(events["source_file"]) == ["a.set", "a.set", "b.set", "b.set"]

    def test_separately_built_interfaces_over_one_file_write_its_rows_once(self, tmp_path):
        """Two interfaces over one .set file, reached by different paths, share its events and epochs."""
        path = _write_epoched_set(tmp_path / "epoched.set", seed=1, label="go")
        interfaces = [
            EEGLABRecordingInterface(file_path=path, metadata_key="eeg"),
            EEGLABRecordingInterface(file_path=tmp_path / "." / "epoched.set", metadata_key="again"),
        ]
        events, epochs = _convert_through_pipe(tmp_path, interfaces)

        assert list(events["label"]) == ["go", "go"]
        assert list(epochs["epoch_index"]) == [0, 1]
        assert list(epochs["source_file"]) == ["epoched.set"] * 2

    def test_split_by_offset_leaves_an_eeglab_recording_whole(self, tmp_path):
        """The reader sets every channel offset to 0, so there is never more than one partition."""
        interface = EEGLABRecordingInterface(file_path=_write_epoched_set(tmp_path / "e.set", seed=1, label="go"))
        assert interface.split_by_offset() == [interface]

    def test_split_by_offset_partitions_write_rows_once(self, tmp_path):
        """
        Were a recording ever partitioned, its partitions would share its events and epochs.

        The offsets are set by hand, since the reader never gives a recording more than one.
        """
        interface = EEGLABRecordingInterface(file_path=_write_epoched_set(tmp_path / "e.set", seed=1, label="go"))
        interface.recording_extractor.set_channel_offsets(offsets=[0.0, 0.0, 5.0, 5.0])
        sub_interfaces = interface.split_by_offset()
        assert len(sub_interfaces) == 2
        events, epochs = _convert_through_pipe(tmp_path, sub_interfaces)

        assert list(events["label"]) == ["go", "go"]
        assert list(epochs["epoch_index"]) == [0, 1]

    def test_foreign_events_table_is_left_alone_with_a_warning(self, tmp_path, inline_set_path):
        from pynwb.epoch import TimeIntervals
        from pynwb.testing.mock.file import mock_NWBFile

        interface = EEGLABRecordingInterface(file_path=inline_set_path)
        nwbfile = mock_NWBFile()
        foreign = TimeIntervals(name="events", description="Someone else's events.")
        foreign.add_column(name="note", description="A note.")
        foreign.add_row(start_time=0.0, stop_time=1.0, note="theirs")
        nwbfile.add_time_intervals(foreign)

        with pytest.warns(UserWarning, match="already has an intervals table named 'events'"):
            interface.add_to_nwbfile(nwbfile=nwbfile, metadata=_session_metadata(interface))

        assert list(nwbfile.intervals["events"].to_dataframe()["note"]) == ["theirs"]
        assert "ElectricalSeries" in nwbfile.acquisition

    def test_pre_existing_epochs_do_not_break_the_conversion(self, tmp_path):
        """
        add_epoch_column raised once the shared epochs table had rows.

        Reachable from any ConverterPipe where another interface writes epochs first, or from a caller passing a
        pre-built NWBFile.
        """
        from pynwb.testing.mock.file import mock_NWBFile

        interface = EEGLABRecordingInterface(file_path=_write_epoched_set(tmp_path / "e.set", seed=1, label="go"))
        nwbfile = mock_NWBFile()
        nwbfile.add_epoch(start_time=0.0, stop_time=1.0, tags=["baseline"])

        with pytest.warns(UserWarning, match="already has an intervals table named 'epochs'"):
            interface.add_to_nwbfile(nwbfile=nwbfile, metadata=_session_metadata(interface))

        # The caller's epoch is untouched, and the events and every epoch's series are still written.
        assert list(nwbfile.epochs.to_dataframe()["tags"]) == [["baseline"]]
        assert list(nwbfile.intervals["events"].to_dataframe()["label"]) == ["go", "go"]
        assert len(nwbfile.acquisition) == 2


class TestRepeatedChannelLabels:
    def test_a_repeat_is_renamed_and_written(self, tmp_path, microvolt_traces):
        eeg = _make_eeg_struct(microvolt_traces, with_events=False)
        eeg["chanlocs"]["labels"] = ["Fz", "Cz", "Fz", "Oz"]
        set_path = tmp_path / "repeated.set"
        savemat(str(set_path), {"EEG": eeg}, do_compression=True)

        with pytest.warns(UserWarning, match="'Fz' -> 'Fz_2'") as caught:
            interface = EEGLABRecordingInterface(file_path=set_path)
        # EEGLAB takes no channels_to_skip, so the warning does not offer it.
        assert not any("channels_to_skip" in str(warning.message) for warning in caught)
        # And it names this line, not a frame inside neuroconv.
        assert {warning.filename for warning in caught if "renamed" in str(warning.message)} == {__file__}
        recording = interface.recording_extractor
        assert list(recording.get_channel_ids()) == ["Fz", "Cz", "Fz_2", "Oz"]
        np.testing.assert_allclose(recording.get_traces(channel_ids=["Fz_2"])[:, 0], microvolt_traces[2])

        nwbfile_path = tmp_path / "repeated.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=_session_metadata(interface), overwrite=True)
        with NWBHDF5IO(nwbfile_path, "r") as io:
            electrodes = io.read().electrodes.to_dataframe()
        assert list(electrodes["channel_name"]) == ["Fz", "Cz", "Fz_2", "Oz"]
        assert list(electrodes["original_channel_name"]) == ["Fz", "Cz", "Fz", "Oz"]


def _one_channel_struct(traces, *, label="F3", xmin=0.0):
    """An EEG struct for one channel: ``traces`` is ``(n_points,)`` or ``(n_points, n_trials)`` in microvolts."""
    traces = traces[np.newaxis] if traces.ndim == 1 else traces[np.newaxis, :, :]
    number_of_trials = traces.shape[2] if traces.ndim == 3 else 1
    eeg = dict(
        setname="one-channel",
        srate=SAMPLING_FREQUENCY,
        nbchan=1,
        pnts=traces.shape[1],
        trials=number_of_trials,
        xmin=xmin,
        data=traces,
        chanlocs=dict(labels=label),
    )
    if number_of_trials > 1:
        # Epoched without urevent, as EEGLAB leaves it after some pipelines: epochs fall back to xmin.
        eeg["event"] = dict(
            type=["stim"] * number_of_trials,
            latency=np.array([epoch * traces.shape[1] + 1.0 for epoch in range(number_of_trials)]),
            epoch=np.arange(1, number_of_trials + 1),
        )
    return eeg


class TestOneChannel:
    """
    pymatreader squeezes a one-channel dataset's channel axis away.

    An epoched one is read back as ``(n_points, n_trials)``, which the inline-data reader took for a transposed
    ``(n_points, n_channels)`` recording: every epoch was written with samples from other epochs.
    """

    @pytest.mark.parametrize("layout", ["EEG struct", "top-level variables"])
    def test_epoched_traces_are_each_epochs_own(self, tmp_path, layout):
        rng = np.random.default_rng(seed=3)
        number_of_trials = 5
        traces = (rng.standard_normal((NUMBER_OF_POINTS, number_of_trials)) * 20.0).astype("float32")
        eeg = _one_channel_struct(traces, xmin=-1.0)
        set_path = tmp_path / "one_channel_epoched.set"
        # Newer EEGLAB saves the struct's members as the MAT-file's own variables, with no EEG variable.
        savemat(str(set_path), {"EEG": eeg} if layout == "EEG struct" else eeg, do_compression=True)

        interface = EEGLABRecordingInterface(file_path=set_path)
        recording = interface.recording_extractor
        assert recording.get_num_segments() == number_of_trials
        assert list(recording.get_channel_ids()) == ["F3"]
        for epoch in range(number_of_trials):
            np.testing.assert_array_equal(recording.get_traces(segment_index=epoch)[:, 0], traces[:, epoch])

        nwbfile_path = tmp_path / "one_channel_epoched.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=_session_metadata(interface), overwrite=True)
        with NWBHDF5IO(path=str(nwbfile_path), mode="r") as io:
            nwbfile = io.read()
            assert len(nwbfile.acquisition) == number_of_trials
            for epoch in range(number_of_trials):
                electrical_series = nwbfile.acquisition[f"ElectricalSeriesEpoch{epoch}"]
                assert electrical_series.data.shape == (NUMBER_OF_POINTS, 1)
                written_microvolts = electrical_series.data[:, 0] * electrical_series.conversion * 1e6
                np.testing.assert_allclose(written_microvolts, traces[:, epoch], atol=1e-2)
            assert list(nwbfile.electrodes.to_dataframe()["channel_name"]) == ["F3"]

    def test_continuous_trace_and_label(self, tmp_path):
        """The continuous case read right before; its label fell back to "0" (the label's length is 2)."""
        traces = (np.random.default_rng(seed=4).standard_normal(NUMBER_OF_POINTS) * 20.0).astype("float32")
        set_path = tmp_path / "one_channel.set"
        savemat(str(set_path), _one_channel_struct(traces), do_compression=True)

        recording = EEGLABRecordingInterface(file_path=set_path).recording_extractor
        assert recording.get_num_segments() == 1
        assert list(recording.get_channel_ids()) == ["F3"]
        np.testing.assert_array_equal(recording.get_traces()[:, 0], traces)


class TestInlineDataShapes:
    """``_get_inline_data`` restores the axes pymatreader squeezes away and refuses any other shape."""

    @pytest.mark.parametrize(
        "channels, points, trials",
        [(4, 6, 1), (4, 6, 3), (1, 6, 3), (1, 6, 1), (4, 1, 3)],
    )
    def test_a_squeezed_array_gets_its_axes_back_in_order(self, channels, points, trials):
        from neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface import _get_inline_data

        full = np.arange(channels * points * trials, dtype="float64").reshape((channels, points, trials))
        restored = _get_inline_data(Path("rec.set"), full.squeeze(), channels, points, trials)
        np.testing.assert_array_equal(restored, full)

    def test_a_transposed_continuous_recording_is_turned_back(self):
        from neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface import _get_inline_data

        full = np.arange(4 * 6, dtype="float64").reshape((4, 6))
        np.testing.assert_array_equal(_get_inline_data(Path("rec.set"), full.T, 4, 6, 1)[:, :, 0], full)

    @pytest.mark.parametrize("channels", [4, 1])
    def test_concatenated_epochs_are_restored_in_matlab_order(self, channels):
        """EEGLAB accepts epochs stored 2-D as (nbchan, pnts*trials), column t*pnts + p being sample p of epoch t;
        ``eeg_checkset`` makes them 3-D on load. One channel arrives squeezed to 1-D."""
        from neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface import _get_inline_data

        full = np.arange(channels * 6 * 3, dtype="float64").reshape((channels, 6, 3))
        concatenated = np.concatenate([full[:, :, trial] for trial in range(3)], axis=1)
        assert concatenated.shape == (channels, 18)
        restored = _get_inline_data(Path("rec.set"), concatenated.squeeze(), channels, 6, 3)
        np.testing.assert_array_equal(restored, full)

    def test_an_unexplained_shape_is_refused_with_the_file_named(self):
        """A shape no layout explains raises, naming the file, rather than being reshaped into the wrong samples."""
        from neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface import _get_inline_data

        with pytest.raises(ValueError, match=r"'rec\.set' has a data array of shape \(4, 19\)"):
            _get_inline_data(Path("rec.set"), np.zeros((4, 19)), 4, 6, 3)


def _cut_epochs(urevent_types, urevent_latencies, locking, *, xmin, points, pointers=True, channels=1):
    """
    An epoched EEG struct cut from a synthetic continuous recording, as EEGLAB's ``pop_epoch`` cuts one.

    Each epoch is around the urevent at the 0-based index in ``locking``. As in EEGLAB's ``epoch.m``, its first
    sample is ``floor(locking latency) + round(xmin * srate)`` and it holds the urevents from
    ``floor(locking latency) + xmin * srate`` up to ``points`` samples on; as ``pop_epoch.m`` writes them, the
    locking event is at exactly ``1 - xmin * srate`` within the epoch and the others keep their distance to it,
    fraction and all. The recording is a ramp whose every sample is its own 0-based index, so a sample read back
    says where it came from.
    """
    urevent_latencies = np.asarray(urevent_latencies, dtype="float64")
    offset = round(xmin * SAMPLING_FREQUENCY)
    events = dict(type=[], latency=[], epoch=[], urevent=[])
    traces = np.empty((channels, points, len(locking)), dtype="float32")
    for epoch, lock in enumerate(locking):
        locking_sample = math.floor(urevent_latencies[lock])
        first = locking_sample + offset  # 1-based recording latency of the epoch's first sample
        traces[:, :, epoch] = np.arange(first - 1, first - 1 + points, dtype="float32")
        for index, latency in enumerate(urevent_latencies):
            within = latency - urevent_latencies[lock] - offset + 1
            if locking_sample + offset <= latency < locking_sample + offset + points:
                events["type"].append(urevent_types[index])
                events["latency"].append(epoch * points + within)
                events["epoch"].append(epoch + 1)
                events["urevent"].append(index + 1)
    if not pointers:
        del events["urevent"]
    eeg = dict(
        setname="synthetic-epoched",
        srate=SAMPLING_FREQUENCY,
        nbchan=channels,
        pnts=points,
        trials=len(locking),
        xmin=xmin,
        data=traces if channels > 1 else traces[0],
        chanlocs=dict(labels=CHANNEL_LABELS[:channels] if channels > 1 else "Cz"),
        event={key: np.asarray(value) if key != "type" else value for key, value in events.items()},
        urevent=dict(type=list(urevent_types), latency=urevent_latencies),
    )
    return eeg


def _interface(tmp_path, eeg, name="epoched.set"):
    set_path = tmp_path / name
    savemat(str(set_path), {"EEG": eeg}, do_compression=True)
    return EEGLABRecordingInterface(file_path=set_path)


def _assert_one_timeline(interface):
    """The series start where the epochs table says, and every event lies inside one of them."""
    recording = interface.recording_extractor
    epochs = interface._eeglab_epochs
    starts = [recording.get_times(segment_index=index)[0] for index in range(recording.get_num_segments())]
    np.testing.assert_allclose(starts, [epoch["start_time"] for epoch in epochs])
    for event in interface._eeglab_events:
        assert any(epoch["start_time"] <= event["start_time"] < epoch["stop_time"] for epoch in epochs), event


def _assert_laid_out(interface, points):
    """Epochs end to end from 0 in epoch order, a second apart, each with its own samples."""
    epochs = interface._eeglab_epochs
    step = (points + SAMPLING_FREQUENCY) / SAMPLING_FREQUENCY
    np.testing.assert_allclose(
        [epoch["start_time"] for epoch in epochs], [index * step for index in range(len(epochs))]
    )
    assert {epoch["time_basis"] for epoch in epochs} == {"laid out"}
    assert min(event["start_time"] for event in interface._eeglab_events) >= 0.0
    _assert_one_timeline(interface)


# A recording of "go" and "stop" urevents: the go cues at 557 and 1069 have a stop signal 0.5 s after them.
_TYPES = ["go", "go", "stop", "go", "go", "stop", "go", "go"]
_LATENCIES = [301.0, 557.0, 621.0, 813.0, 1069.0, 1133.0, 1325.0, 1700.0]


class TestEpochTimeline:
    """
    The epochs, their series and the events share one timeline: the recording's where the file says where
    the epochs were, and otherwise one with the epochs laid out end to end from 0 (never all at ``EEG.xmin``).
    """

    def test_pointers_place_epochs_at_their_recording_samples(self, tmp_path):
        eeg = _cut_epochs(_TYPES, _LATENCIES, [0, 1, 3, 4], xmin=-0.5, points=192)
        interface = _interface(tmp_path, eeg)
        recording = interface.recording_extractor
        for segment in range(recording.get_num_segments()):
            # Each sample is its recording sample index: placed on the recording's sample grid exactly.
            np.testing.assert_array_equal(
                np.round(recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY),
                recording.get_traces(segment_index=segment)[:, 0],
            )
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        assert [epoch["label"] for epoch in interface._eeglab_epochs] == ["go"] * 4
        # The events are the unique urevents, at their recording times.
        np.testing.assert_allclose(
            [event["start_time"] for event in interface._eeglab_events],
            (np.asarray(_LATENCIES) - 1.0) / SAMPLING_FREQUENCY,
        )

    @pytest.mark.parametrize("fraction", [0.4, 0.6])
    @pytest.mark.parametrize("pointers", [True, False], ids=["pointers", "matching"])
    def test_a_fractional_urevent_latency_still_puts_the_epoch_on_the_sample_grid(self, tmp_path, fraction, pointers):
        """
        EEGLAB starts the epoch at floor(301.x) - 64 and writes its locking event at exactly 65 within it, so the
        urevent's fraction is not the epoch's: the epoch starts at 0-based sample 236 either way.
        """
        latencies = [301.0 + fraction, 685.0, 1069.0]
        eeg = _cut_epochs(["go"] * 3, latencies, [0, 1, 2], xmin=-0.5, points=192, pointers=pointers)
        assert eeg["event"]["latency"][0] == 65.0
        interface = _interface(tmp_path, eeg)
        recording = interface.recording_extractor
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        for segment in range(recording.get_num_segments()):
            np.testing.assert_array_equal(
                recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY,
                recording.get_traces(segment_index=segment)[:, 0],
            )
        assert recording.get_times(segment_index=0)[0] * SAMPLING_FREQUENCY == 236.0

    def test_without_pointers_epochs_are_matched_to_urevents(self, tmp_path):
        """
        Every go cue but the one at 557 is epoched (rejected, say): which go cue each epoch is, is still clear.

        A lone go cue's epoch cannot be the 557 or 1069 one, whose spans hold a stop signal; the epoch holding a
        stop signal comes after two lone ones, so it is 1069's; and the last two are the last two go cues.
        """
        eeg = _cut_epochs(_TYPES, _LATENCIES, [0, 3, 4, 6, 7], xmin=-0.5, points=192, pointers=False)
        assert "urevent" not in eeg["event"]
        interface = _interface(tmp_path, eeg)
        recording = interface.recording_extractor
        for segment in range(recording.get_num_segments()):
            np.testing.assert_array_equal(
                np.round(recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY),
                recording.get_traces(segment_index=segment)[:, 0],
            )
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        assert len(interface._eeglab_events) == len(_LATENCIES)

    def test_without_pointers_epochs_locked_to_different_types_are_matched(self, tmp_path):
        """A trial cut twice, around its go cue and around its stop signal, as a stop-signal analysis does."""
        eeg = _cut_epochs(_TYPES, _LATENCIES, [1, 2, 4, 5], xmin=-1.0, points=256, pointers=False)
        interface = _interface(tmp_path, eeg)
        epochs = interface._eeglab_epochs
        assert [epoch["label"] for epoch in epochs] == ["go", "stop", "go", "stop"]
        assert {epoch["time_basis"] for epoch in epochs} == {"recording"}
        recording = interface.recording_extractor
        for segment in range(recording.get_num_segments()):
            np.testing.assert_array_equal(
                np.round(recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY),
                recording.get_traces(segment_index=segment)[:, 0],
            )

    def test_without_pointers_a_match_left_open_lays_the_epochs_out(self, tmp_path):
        """As above, without the last go cue's epoch: the one before could be either of the last two."""
        eeg = _cut_epochs(_TYPES, _LATENCIES, [0, 3, 4, 6], xmin=-0.5, points=192, pointers=False)
        _assert_laid_out(_interface(tmp_path, eeg), points=192)

    def test_without_pointers_an_ambiguous_match_lays_the_epochs_out(self, tmp_path):
        """
        Two of three lone go cues, 3 s apart, could be any two of them: their recording times are unknown.

        The urevents are left out of the events too, rather than put at recording times beside laid-out epochs.
        """
        latencies = [301.0, 685.0, 1069.0]
        eeg = _cut_epochs(["go"] * 3, latencies, [0, 2], xmin=-0.5, points=192, pointers=False)
        interface = _interface(tmp_path, eeg)
        _assert_laid_out(interface, points=192)
        assert len(interface._eeglab_events) == 2
        assert [event["start_time"] for event in interface._eeglab_events] == pytest.approx([0.5, 0.5 + 192 / 128 + 1])

    def test_without_pointers_every_urevent_epoched_is_matched(self, tmp_path):
        """With as many epochs as candidate urevents, in order, there is one assignment."""
        latencies = [301.0, 685.0, 1069.0]
        eeg = _cut_epochs(["go"] * 3, latencies, [0, 1, 2], xmin=-0.5, points=192, pointers=False)
        interface = _interface(tmp_path, eeg)
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        np.testing.assert_allclose(
            [epoch["start_time"] for epoch in interface._eeglab_epochs],
            (np.asarray(latencies) - 1.0) / SAMPLING_FREQUENCY - 0.5,
        )

    def test_without_pointers_urevents_of_other_types_lay_the_epochs_out(self, tmp_path):
        """The epochs' events were rewritten after epoching, so no urevent is of their types."""
        eeg = _cut_epochs(_TYPES, _LATENCIES, [0, 1, 3], xmin=-0.5, points=192, pointers=False)
        eeg["urevent"]["type"] = ["trigger on"] * len(_LATENCIES)
        interface = _interface(tmp_path, eeg)
        _assert_laid_out(interface, points=192)
        assert {event["label"] for event in interface._eeglab_events} == {"go", "stop"}

    def test_epochs_in_another_order_than_the_recording_are_laid_out(self, tmp_path):
        """The epoch holding the stop signal can only be the second go cue's, the other only the first one's."""
        eeg = _cut_epochs(_TYPES[:3], _LATENCIES[:3], [1, 0], xmin=-0.5, points=192, pointers=False)
        _assert_laid_out(_interface(tmp_path, eeg), points=192)

    def test_an_epoch_without_pointers_is_matched_around_the_epochs_with_them(self, tmp_path):
        """
        Epochs 0 and 2 point to the first and third of four lone go cues, so epoch 1 can only be the second.

        Without its pointer this file used to leave every epoch at xmin, with the urevents at recording times.
        """
        latencies = [301.0, 685.0, 1069.0, 1453.0]
        eeg = _cut_epochs(["go"] * 4, latencies, [0, 1, 2], xmin=-0.5, points=192)
        eeg["event"]["urevent"] = np.array([1.0, np.nan, 3.0])
        interface = _interface(tmp_path, eeg)
        recording = interface.recording_extractor
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        for segment in range(recording.get_num_segments()):
            np.testing.assert_array_equal(
                recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY,
                recording.get_traces(segment_index=segment)[:, 0],
            )
        assert len(interface._eeglab_events) == 4

    def test_epochs_without_pointers_that_cannot_be_matched_lay_every_epoch_out(self, tmp_path):
        """Only epoch 0 points to its urevent: epochs 1 and 2 could be any two of the three go cues after it."""
        latencies = [301.0, 685.0, 1069.0, 1453.0]
        eeg = _cut_epochs(["go"] * 4, latencies, [0, 1, 2], xmin=-0.5, points=192)
        eeg["event"]["urevent"] = np.array([1.0, np.nan, np.nan])
        interface = _interface(tmp_path, eeg)
        _assert_laid_out(interface, points=192)
        assert len(interface._eeglab_events) == 3

    def test_pointers_that_disagree_are_not_trusted(self, tmp_path):
        """
        Epoch 0's go cue points to the second go-with-stop trial, its stop signal to the first: no pointer is
        trusted, and matching places both epochs (each could be either trial, but only one order fits).
        """
        from neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface import (
            _first_samples_from_urevent_pointers,
            _locking_event,
            _read_epoch_events,
            _read_urevents,
        )

        eeg = _cut_epochs(_TYPES, _LATENCIES, [1, 4], xmin=-0.5, points=192)
        eeg["event"]["urevent"] = np.array([5, 3, 5, 6])

        events, urevents = _read_epoch_events(eeg, 192), _read_urevents(eeg)
        members = [np.where(events["epoch"] == epoch)[0] for epoch in (1, 2)]
        locking = [_locking_event(events, indices, 65.0) for indices in members]
        assert _first_samples_from_urevent_pointers(events, urevents, members, locking) is None

        interface = _interface(tmp_path, eeg)
        recording = interface.recording_extractor
        assert {epoch["time_basis"] for epoch in interface._eeglab_epochs} == {"recording"}
        np.testing.assert_array_equal(
            [recording.get_times(segment_index=segment)[0] * SAMPLING_FREQUENCY for segment in (0, 1)], [492, 1004]
        )
        for segment in (0, 1):
            np.testing.assert_array_equal(
                recording.get_times(segment_index=segment) * SAMPLING_FREQUENCY,
                recording.get_traces(segment_index=segment)[:, 0],
            )

    def test_an_epoch_placed_before_the_recording_lays_the_epochs_out(self, tmp_path):
        eeg = _cut_epochs(["go"] * 3, [301.0, 685.0, 1069.0], [0, 1, 2], xmin=-0.5, points=192)
        eeg["urevent"]["latency"] = np.asarray([30.0, 685.0, 1069.0])
        _assert_laid_out(_interface(tmp_path, eeg), points=192)

    def test_no_urevent_lays_the_epochs_out_with_their_events_inside(self, tmp_path):
        """
        Every epoch used to start at xmin, so they lay on top of each other and events before their epoch's
        locking event were before 0.
        """
        eeg = _cut_epochs(_TYPES, _LATENCIES, [1, 2, 4, 5], xmin=-1.0, points=256, pointers=False)
        del eeg["urevent"]
        interface = _interface(tmp_path, eeg)
        _assert_laid_out(interface, points=256)
        # Each epoch holds its own copy of an event two epochs share, at the same place within it.
        events = interface._eeglab_events
        assert [event["label"] for event in events] == ["go", "stop", "go", "stop", "go", "stop", "go", "stop"]
        step = (256 + SAMPLING_FREQUENCY) / SAMPLING_FREQUENCY
        np.testing.assert_allclose(
            [event["start_time"] for event in events],
            [1.0, 1.5, step + 0.5, step + 1.0, 2 * step + 1.0, 2 * step + 1.5, 3 * step + 0.5, 3 * step + 1.0],
        )

    def test_laid_out_epochs_say_so_in_the_file(self, tmp_path):
        eeg = _cut_epochs(["go"] * 3, [301.0, 685.0, 1069.0], [0, 2], xmin=-0.5, points=192, channels=4)
        del eeg["urevent"]
        interface = _interface(tmp_path, eeg)
        nwbfile_path = tmp_path / "laid_out.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=_session_metadata(interface), overwrite=True)
        with NWBHDF5IO(path=str(nwbfile_path), mode="r") as io:
            nwbfile = io.read()
            epochs = nwbfile.epochs.to_dataframe()
            assert list(epochs["time_basis"]) == ["laid out", "laid out"]
            np.testing.assert_allclose(epochs["start_time"], [0.0, (192 + 128) / 128])
            assert "laid out" in nwbfile.epochs["time_basis"].description
            for name, start in zip(sorted(nwbfile.acquisition), epochs["start_time"]):
                series = nwbfile.acquisition[name]
                assert series.starting_time == pytest.approx(start)
                assert "not recording times" in series.description

    def test_recording_epochs_say_so_in_the_file(self, tmp_path):
        eeg = _cut_epochs(["go"] * 3, [301.0, 685.0, 1069.0], [0, 2], xmin=-0.5, points=192, channels=4)
        interface = _interface(tmp_path, eeg)
        nwbfile = interface.create_nwbfile(metadata=_session_metadata(interface))
        assert list(nwbfile.epochs.to_dataframe()["time_basis"]) == ["recording", "recording"]
        assert all("not recording times" not in series.description for series in nwbfile.acquisition.values())
