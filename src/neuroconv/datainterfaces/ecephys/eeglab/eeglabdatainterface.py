import copy
from pathlib import Path

import numpy as np
from pydantic import FilePath
from pynwb import NWBFile

from .._channel_ids import set_original_channel_names, unique_channel_ids, warn_about_renamed_channels
from .._intervals_tables import add_rows_to_intervals_table
from ..baserecordingextractorinterface import BaseRecordingExtractorInterface
from ....tools import get_package
from ....utils import DeepDict

_SOURCE_FILE_DESCRIPTION = "Name of the EEGLAB .set file the row was read from."


def _load_eeg_struct(file_path: FilePath) -> dict:
    """Load the EEGLAB ``EEG`` structure from a ``.set`` file using pymatreader."""
    get_package(package_name="pymatreader")
    from pymatreader import read_mat

    contents = read_mat(str(file_path))
    # The struct is normally stored under the top-level "EEG" key, but some files
    # store the fields directly at the top level.
    return contents.get("EEG", contents)


def _read_fdt_data(
    set_path: Path, data_filename: str, number_of_channels: int, number_of_points: int, number_of_trials: int
) -> np.ndarray:
    """
    Read the external ``.fdt`` binary referenced by an EEGLAB ``.set`` file.

    The ``.fdt`` is written by EEGLAB's ``floatwrite`` as little-endian ``float32`` in MATLAB
    column-major order of a ``(n_channels, n_points, n_trials)`` array, i.e. the channel index
    varies fastest, then the sample index, then the trial index.

    Returns
    -------
    numpy.ndarray
        Data with shape ``(n_channels, n_points, n_trials)``.
    """
    # EEGLAB may store a full or relative path in EEG.data; only the file name is meaningful here.
    candidate = set_path.parent / Path(data_filename).name
    if not candidate.exists():
        # Fall back to the EEGLAB convention of matching the .set stem with a .fdt extension.
        candidate = set_path.with_suffix(".fdt")
    if not candidate.exists():
        raise FileNotFoundError(
            f"The EEGLAB file '{set_path.name}' references external data file '{data_filename}', but it was not "
            f"found next to the .set file (looked for '{set_path.parent / Path(data_filename).name}'). "
            "The .set and .fdt files must be kept together."
        )

    flat = np.fromfile(candidate, dtype="<f4")
    expected_size = number_of_channels * number_of_points * number_of_trials
    if flat.size != expected_size:
        raise ValueError(
            f"The EEGLAB data file '{candidate.name}' has {flat.size} samples but the header "
            f"(nbchan={number_of_channels}, pnts={number_of_points}, trials={number_of_trials}) "
            f"implies {expected_size}."
        )
    # Column-major write of (n_channels, n_points, n_trials) -> reverse-shape C-order then transpose back.
    return flat.reshape((number_of_trials, number_of_points, number_of_channels)).transpose(2, 1, 0).astype("float64")


def _get_inline_data(
    set_path: Path, data, number_of_channels: int, number_of_points: int, number_of_trials: int
) -> np.ndarray:
    """
    Normalize an inline ``EEG.data`` array to shape ``(n_channels, n_points, n_trials)``.

    pymatreader squeezes singleton dimensions, so a dataset with one channel or one trial arrives
    without that axis: one-channel epoched data is ``(n_points, n_trials)``, one-channel continuous data
    ``(n_points,)``. Putting the size-1 axes back is a reshape that moves no sample. Epoched data may
    also be stored 2-D as ``(n_channels, n_points * n_trials)``, which EEGLAB's ``eeg_checkset`` makes
    3-D on load; it is restored in MATLAB's column-major order. Any other shape is refused, since
    reshaping it would reorder samples silently.
    """
    array = np.asarray(data, dtype="float64")
    expected = (number_of_channels, number_of_points, number_of_trials)
    if array.shape == expected:
        return array
    if array.shape == tuple(size for size in expected if size != 1):
        return array.reshape(expected)
    concatenated = (number_of_channels, number_of_points * number_of_trials)
    if number_of_trials > 1 and array.shape in (concatenated, tuple(size for size in concatenated if size != 1)):
        # Column (sample) index t * pnts + p of a MATLAB (nbchan, pnts*trials) array is sample p of epoch t.
        return array.reshape((number_of_channels, number_of_trials, number_of_points)).transpose(0, 2, 1)
    if number_of_trials == 1 and array.shape == (number_of_points, number_of_channels):
        # A continuous recording stored transposed, as (n_points, n_channels).
        return array.T[:, :, np.newaxis]
    raise ValueError(
        f"The EEGLAB file '{set_path.name}' has a data array of shape {array.shape}, which is neither "
        f"(nbchan, pnts, trials) = {expected}, nor (nbchan, pnts * trials) = {concatenated}, nor either with "
        "its size-1 dimensions removed."
    )


def _extract_channel_info(eeg_struct: dict, number_of_channels: int):
    """Return ``(channel_names, locations)`` from the EEGLAB ``chanlocs`` struct."""
    channel_locations = eeg_struct.get("chanlocs")
    channel_locations = channel_locations if isinstance(channel_locations, dict) else dict()

    labels = channel_locations.get("labels")
    if isinstance(labels, str):
        # One channel: pymatreader turns the 1x1 chanlocs struct's label into a bare string, whose
        # length is the number of characters, not of channels.
        labels = [labels]
    if labels is not None and len(labels) == number_of_channels:
        channel_names = [str(label).strip() for label in labels]
    else:
        channel_names = [str(index) for index in range(number_of_channels)]

    locations = None
    if all(key in channel_locations for key in ("X", "Y", "Z")):
        x = _coerce_coordinate(channel_locations["X"], number_of_channels)
        y = _coerce_coordinate(channel_locations["Y"], number_of_channels)
        z = _coerce_coordinate(channel_locations["Z"], number_of_channels)
        if x is not None and y is not None and z is not None:
            locations = np.column_stack([x, y, z])

    return channel_names, locations


def _coerce_coordinate(values, number_of_channels: int):
    """
    Coerce a chanlocs coordinate field to a float array of length ``number_of_channels``.

    EEGLAB stores a missing per-channel coordinate (e.g. for EOG channels) as an empty value, which
    makes the field an inhomogeneous array. Missing entries are filled with ``NaN``. Returns ``None``
    if the field cannot be aligned to the channels.
    """
    # ``values`` may be an inhomogeneous Python list (scalars mixed with empty entries for channels
    # that lack a location), so iterate the raw sequence rather than array-ifying it wholesale.
    values = list(values) if isinstance(values, (list, tuple)) else list(np.atleast_1d(values))
    if len(values) != number_of_channels:
        return None
    coordinate = np.full(number_of_channels, fill_value=np.nan, dtype="float64")
    for index, value in enumerate(values):
        scalar = np.atleast_1d(value).ravel()
        if scalar.size == 1 and not isinstance(scalar[0], (str, bytes)):
            coordinate[index] = float(scalar[0])
    return coordinate


# Epochs whose recording times a file does not give are laid out end to end from 0, this far apart, so the gap
# between them shows they were not recorded back to back.
_LAID_OUT_EPOCH_GAP_SECONDS = 1.0
# How far apart, in samples, two latencies of one event may be and still be taken as the same. pop_epoch keeps
# the distances between an epoch's events exactly (and pop_resample clears EEG.urevent of epoched data, so it
# cannot leave the two out of step), but the latencies pass through floating-point arithmetic in every tool that
# touches them, and writers other than pop_epoch need not put the locking event at exactly 1 - xmin * srate.
_LATENCY_TOLERANCE_SAMPLES = 1.0

RECORDING_TIME_BASIS = "recording"
LAID_OUT_TIME_BASIS = "laid out"


def _as_float_array(values) -> np.ndarray:
    """
    Coerce a struct-array field to a float array, with ``NaN`` where an entry is empty or not a number.

    pymatreader gives a field one entry per struct element, as a bare scalar for one element and as a list
    when some entries are empty (an event added after epoching has no ``urevent``, for instance).
    """
    if isinstance(values, (list, tuple)):
        entries = list(values)
    else:
        entries = list(np.atleast_1d(np.asarray(values, dtype=object)).ravel())
    array = np.full(len(entries), fill_value=np.nan, dtype="float64")
    for index, entry in enumerate(entries):
        scalar = np.atleast_1d(entry).ravel()
        if scalar.size == 0 or isinstance(scalar[0], (str, bytes)):
            continue
        try:
            array[index] = float(scalar[0])
        except (TypeError, ValueError):
            pass
    return array


def _as_labels(values, length: int) -> list[str]:
    """The event types of a struct array as strings, ``""`` where a type is missing."""
    if values is None:
        return [""] * length
    if isinstance(values, (str, bytes)) or np.ndim(values) == 0:
        entries = [values]
    else:
        entries = list(values)
    labels = []
    for entry in entries[:length]:
        scalar = entry if isinstance(entry, (str, bytes)) else np.atleast_1d(entry).ravel()
        if not isinstance(scalar, (str, bytes)):
            scalar = scalar[0] if scalar.size else ""
        if isinstance(scalar, bytes):
            scalar = scalar.decode(errors="ignore")
        labels.append(str(scalar).strip())
    return labels + [""] * (length - len(labels))


def _type_key(label: str) -> str:
    """A type as compared between ``EEG.event`` and ``EEG.urevent``, which may store a numeric type as 1 or 1.0."""
    try:
        number = float(label)
    except ValueError:
        return label
    return str(int(number)) if number.is_integer() else label


def _read_epoch_events(eeg_struct: dict, number_of_points: int) -> "dict | None":
    """
    Read ``EEG.event`` of an epoched dataset as arrays, one entry per event.

    Returns ``None`` if there are no events with latencies. ``within`` is the event's 1-based sample within
    its epoch, ``epoch`` its 1-based epoch and ``urevent`` its 1-based ``EEG.urevent`` index (``NaN`` where the
    event has none, and all ``NaN`` where the field is absent).
    """
    event_struct = eeg_struct.get("event")
    if not isinstance(event_struct, dict) or "latency" not in event_struct:
        return None
    latencies = _as_float_array(event_struct["latency"])
    number_of_events = len(latencies)
    if number_of_events == 0:
        return None

    from_latency = np.floor((latencies - 1.0) / number_of_points) + 1.0
    epochs = _as_float_array(event_struct["epoch"]) if "epoch" in event_struct else from_latency
    epochs = np.where(np.isfinite(epochs), epochs, from_latency)
    urevents = (
        _as_float_array(event_struct["urevent"])
        if "urevent" in event_struct
        else np.full(number_of_events, fill_value=np.nan)
    )
    return dict(
        latency=latencies,
        epoch=epochs,
        within=latencies - (epochs - 1.0) * number_of_points,
        urevent=urevents,
        label=_as_labels(event_struct.get("type"), number_of_events),
    )


def _read_urevents(eeg_struct: dict) -> "dict | None":
    """Read ``EEG.urevent`` as arrays, or ``None`` if it has no latencies."""
    urevent_struct = eeg_struct.get("urevent")
    if not isinstance(urevent_struct, dict) or "latency" not in urevent_struct:
        return None
    latencies = _as_float_array(urevent_struct["latency"])
    if len(latencies) == 0 or not np.isfinite(latencies).any():
        return None
    return dict(latency=latencies, label=_as_labels(urevent_struct.get("type"), len(latencies)))


def _locking_event(events: dict, indices: np.ndarray, lock_within_sample: float) -> "int | None":
    """The index of the epoch's time-locking event, the one at epoch time 0, or ``None`` if it has none."""
    if len(indices) == 0:
        return None
    distances = np.abs(events["within"][indices] - lock_within_sample)
    nearest = int(np.argmin(distances))
    return int(indices[nearest]) if distances[nearest] <= _LATENCY_TOLERANCE_SAMPLES else None


def _first_samples_from_urevent_pointers(
    events: dict, urevents: dict, epoch_members: list, locking: list
) -> "list[float | None] | None":
    """
    Where each epoch's first sample sat in the recording, from the ``EEG.event`` -> ``EEG.urevent`` pointers.

    Every event of an epoch that points to a ``urevent`` says where the epoch started: the urevent's latency
    less the event's latency within the epoch (see ``_epoch_timeline`` for the fraction this leaves). They must
    agree. Returns, for each epoch, that latency, or ``None`` for an epoch none of whose events points to a
    ``urevent``; or ``None`` altogether if an epoch's pointers disagree, since then none can be trusted.
    """
    urevent_latencies = urevents["latency"]
    first_samples = []
    for indices, lock in zip(epoch_members, locking):
        pointers = events["urevent"][indices]
        valid = np.isfinite(pointers) & (pointers >= 1) & (pointers <= len(urevent_latencies))
        indices = indices[valid]
        starts = urevent_latencies[pointers[valid].astype("int64") - 1] - events["within"][indices]
        indices, starts = indices[np.isfinite(starts)], starts[np.isfinite(starts)]
        if len(starts) == 0:
            first_samples.append(None)
            continue
        if np.ptp(starts) > _LATENCY_TOLERANCE_SAMPLES:
            return None
        # The time-locking event's own pointer, where it has one, is what EEGLAB cut the epoch around.
        from_lock = starts[indices == lock]
        first_samples.append(float(from_lock[0] if len(from_lock) else np.median(starts)))
    return first_samples


def _first_samples_from_urevent_matching(
    events: dict, urevents: dict, epoch_members: list, locking: list, number_of_points: int, known: list
) -> "list[float] | None":
    """
    Where each epoch's first sample sat in the recording, found by matching epochs to ``EEG.urevent`` without
    the ``EEG.event`` -> ``EEG.urevent`` pointers.

    An epoch matches a urevent of its time-locking event's type when the recording around that urevent looks
    like the epoch: every event of the epoch has a urevent of its type at the same distance from the
    time-locking one, and every urevent inside the epoch's span, of a type ``EEG.event`` still holds, is one
    of the epoch's events. An epoch whose start ``known`` gives (from its pointers) matches only the urevent
    there. Epochs are in recording order, so each must match a later urevent than the epoch before it. The
    match is used only if exactly one such assignment exists. Returns the latency less the time-locking
    event's latency within its epoch, for each epoch, as ``_first_samples_from_urevent_pointers`` does; or
    ``None``.
    """
    tolerance = _LATENCY_TOLERANCE_SAMPLES
    finite = np.isfinite(urevents["latency"])
    order = np.argsort(urevents["latency"][finite], kind="stable")
    latencies = urevents["latency"][finite][order]
    keys = [_type_key(label) for label in np.asarray(urevents["label"], dtype=object)[finite][order]]
    by_type = dict()
    for position, key in enumerate(keys):
        by_type.setdefault(key, []).append(position)
    by_type = {key: np.asarray(positions, dtype="int64") for key, positions in by_type.items()}
    latencies_by_type = {key: latencies[positions] for key, positions in by_type.items()}
    event_keys = [_type_key(label) for label in events["label"]]
    kept_types = [key for key in dict.fromkeys(event_keys) if key in by_type]

    def count(key, anchors, low, high):
        """How many urevents of type ``key`` lie from ``low`` to ``high`` samples after each anchor latency."""
        of_type = latencies_by_type[key]
        return np.searchsorted(of_type, anchors + high, side="right") - np.searchsorted(of_type, anchors + low)

    candidates = []
    for indices, lock, start in zip(epoch_members, locking, known):
        if lock is None:
            return None
        anchors = by_type.get(event_keys[lock], np.array([], dtype="int64"))
        if start is not None:
            # Its pointers say where it is: only the urevent of its locking event's type there.
            anchors = anchors[np.abs(latencies[anchors] - events["within"][lock] - start) <= tolerance]
            if len(anchors) == 0:
                return None
            candidates.append(anchors)
            continue
        offsets = dict()
        for index in indices:
            offsets.setdefault(event_keys[index], []).append(events["within"][index] - events["within"][lock])
        # Every event of the epoch has a urevent of its type at its distance from the time-locking one.
        for key, distances in offsets.items():
            for distance in distances:
                if key not in by_type:
                    return None
                anchors = anchors[count(key, latencies[anchors], distance - tolerance, distance + tolerance) > 0]
        # And every urevent inside the epoch, of a type EEG.event holds, is one of its events: as many lie
        # inside as lie near the epoch's events of that type (whose neighbourhoods are merged, not to count twice).
        low = -(events["within"][lock] - 1.0) + tolerance
        high = low - 2 * tolerance + number_of_points - 1
        for key in kept_types:
            inside = count(key, latencies[anchors], low, high)
            near = np.zeros(len(anchors), dtype="int64")
            for start, stop in _merged_intervals(offsets.get(key, []), tolerance):
                if max(start, low) <= min(stop, high):
                    near += count(key, latencies[anchors], max(start, low), min(stop, high))
            anchors = anchors[inside == near]
        if len(anchors) == 0:
            return None
        candidates.append(anchors)

    # The earliest and the latest increasing assignments bound every other; if they agree, it is the only one.
    earliest, previous = [], -1
    for anchors in candidates:
        found = np.searchsorted(anchors, previous, side="right")
        if found == len(anchors):
            return None
        previous = int(anchors[found])
        earliest.append(previous)
    latest, following = [], len(latencies)
    for anchors in reversed(candidates):
        found = np.searchsorted(anchors, following) - 1
        if found < 0:
            return None
        following = int(anchors[found])
        latest.append(following)
    if earliest != latest[::-1]:
        return None
    return [float(latencies[position] - events["within"][lock]) for position, lock in zip(earliest, locking)]


def _merged_intervals(centers: list, half_width: float) -> list:
    """The union of the intervals ``half_width`` either side of each center, as disjoint ``(start, stop)`` pairs."""
    merged = []
    for center in sorted(centers):
        if merged and center - half_width <= merged[-1][1]:
            merged[-1][1] = center + half_width
        else:
            merged.append([center - half_width, center + half_width])
    return [tuple(interval) for interval in merged]


def _epoch_timeline(
    eeg_struct: dict,
    sampling_frequency: float,
    number_of_points: int,
    number_of_trials: int,
    epoch_start_time: float,
) -> dict:
    """
    Place the epochs of an epoched dataset on one timeline, shared with their events.

    The epochs are placed at their times in the recording they were cut from when the file says where that
    was: from the ``EEG.event`` -> ``EEG.urevent`` pointers, or, without them, by matching the epochs' events
    to ``EEG.urevent`` where that match is unambiguous. The events are then the unique ``EEG.urevent``
    events, at their recording times.

    Otherwise the recording times are unknown, and the epochs are laid out end to end from 0 in epoch order,
    ``_LAID_OUT_EPOCH_GAP_SECONDS`` apart, with each epoch's ``EEG.event`` events inside it. Epochs are never
    left on top of each other at ``EEG.xmin``, and real-time ``EEG.urevent`` events are never put beside
    laid-out epochs.

    Returns
    -------
    dict
        ``onsets`` (seconds, the time of each epoch's first sample), ``labels`` (the type of each epoch's
        time-locking event, ``""`` if it has none), ``time_basis`` (``RECORDING_TIME_BASIS`` or
        ``LAID_OUT_TIME_BASIS``) and ``events_from_urevent``.
    """
    events = _read_epoch_events(eeg_struct=eeg_struct, number_of_points=number_of_points)
    urevents = _read_urevents(eeg_struct=eeg_struct)
    # 1-based within-epoch sample at the time-locking event (epoch-relative t == 0).
    lock_within_sample = 1.0 - epoch_start_time * sampling_frequency

    epoch_members, locking, labels = [], [], []
    for epoch in range(1, number_of_trials + 1):
        indices = np.where(events["epoch"] == epoch)[0] if events is not None else np.array([], dtype="int64")
        epoch_members.append(indices)
        lock = _locking_event(events, indices, lock_within_sample) if events is not None else None
        locking.append(lock)
        labels.append(events["label"][lock] if lock is not None else "")

    first_samples = None
    if events is not None and urevents is not None:
        known = _first_samples_from_urevent_pointers(events, urevents, epoch_members, locking)
        if known is not None and all(start is not None for start in known):
            first_samples = known
        else:
            # Epochs some of whose pointers are missing are matched, around the ones the pointers place.
            first_samples = _first_samples_from_urevent_matching(
                events,
                urevents,
                epoch_members,
                locking,
                number_of_points,
                known=known if known is not None else [None] * number_of_trials,
            )
    if first_samples is not None:
        # EEGLAB's epoch() starts an epoch at floor(locking latency) + round(xmin * srate), and pop_epoch writes the
        # locking event at exactly 1 - xmin * srate within it, so a latency less its latency within the epoch is
        # the epoch's 0-based first sample plus the fraction of the locking latency: floor it away (the 1e-6
        # keeps a latency computed a hair under a whole sample on that sample).
        samples = np.floor(np.asarray(first_samples, dtype="float64") + 1e-6)
        if np.all(samples >= 0):
            return dict(
                onsets=list(samples / sampling_frequency),
                labels=labels,
                time_basis=RECORDING_TIME_BASIS,
                events_from_urevent=True,
            )

    step = number_of_points + round(_LAID_OUT_EPOCH_GAP_SECONDS * sampling_frequency)
    return dict(
        onsets=[index * step / sampling_frequency for index in range(number_of_trials)],
        labels=labels,
        time_basis=LAID_OUT_TIME_BASIS,
        events_from_urevent=False,
    )


def _events_from_struct(struct: dict, sampling_frequency: float, latency_to_time) -> list[dict]:
    """Build event dicts from an EEGLAB event-like struct (``EEG.event`` or ``EEG.urevent``)."""
    latencies = np.atleast_1d(struct["latency"])
    types = np.atleast_1d(struct.get("type", np.full(len(latencies), "")))
    durations = struct.get("duration")
    durations = np.atleast_1d(durations) if durations is not None else np.zeros(len(latencies))

    events = []
    for index, latency in enumerate(latencies):
        duration_in_samples = float(durations[index]) if index < len(durations) else 0.0
        duration_in_samples = 0.0 if np.isnan(duration_in_samples) else duration_in_samples
        start_time = latency_to_time(index, float(latency))
        stop_time = start_time + duration_in_samples / sampling_frequency
        label = str(types[index] if index < len(types) else "").strip()
        events.append(dict(start_time=start_time, stop_time=stop_time, label=label))
    return events


def _extract_events(
    eeg_struct: dict,
    sampling_frequency: float,
    number_of_points: int,
    number_of_trials: int,
    epoch_onsets: list,
    events_from_urevent: bool = False,
) -> list[dict]:
    """
    Convert EEGLAB events into a list of ``{start_time, stop_time, label}`` dicts on the shared timeline.

    For epoched data, ``EEG.event`` lists each event once per *containing* epoch, so overlapping epochs
    duplicate events; ``EEG.urevent`` holds the unique original events at their recording latencies, so it is
    used when the epochs are at their recording times (``events_from_urevent``). Otherwise ``EEG.event`` is
    used: for epoched data each event is placed at its epoch's onset plus its within-epoch offset; for
    continuous data at its latency in seconds.
    """
    is_epoched = number_of_trials > 1
    urevent_struct = eeg_struct.get("urevent")
    if is_epoched and events_from_urevent:
        # urevent latencies are 1-based samples in the original continuous recording.
        return _events_from_struct(
            urevent_struct, sampling_frequency, lambda index, latency: (latency - 1.0) / sampling_frequency
        )

    event_struct = eeg_struct.get("event")
    if not isinstance(event_struct, dict) or "latency" not in event_struct:
        return []

    if not is_epoched:
        return _events_from_struct(
            event_struct,
            sampling_frequency,
            lambda index, latency: epoch_onsets[0] + (latency - 1.0) / sampling_frequency,
        )

    parsed = _read_epoch_events(eeg_struct=eeg_struct, number_of_points=number_of_points)

    def latency_to_time(index, latency):
        return epoch_onsets[int(parsed["epoch"][index]) - 1] + (parsed["within"][index] - 1.0) / sampling_frequency

    return _events_from_struct(event_struct, sampling_frequency, latency_to_time)


def _clean_cell(value):
    """Coerce a (possibly empty / numpy-wrapped) MATLAB cell value to a clean string, or ``None``."""
    if value is None:
        return None
    array = np.atleast_1d(value).ravel()
    if array.size == 0:
        return None
    scalar = array[0]
    if isinstance(scalar, bytes):
        scalar = scalar.decode(errors="ignore")
    text = str(scalar).strip()
    if not text or text.lower() == "n/a":
        return None
    return text


def _parse_bids_pinfo(pinfo) -> dict:
    """Parse the EEGLAB ``BIDS.pInfo`` table (header row + one row per subject) into a dict."""
    if pinfo is None:
        return dict()
    rows = list(pinfo)
    if len(rows) < 2:
        return dict()
    header = [str(name).strip() for name in rows[0]]
    values = rows[1]  # single-subject .set files have one data row
    return {column: value for column, value in zip(header, values)}


def _map_sex(value) -> "str | None":
    """Map an EEGLAB/BIDS gender value to an NWB sex code (``M``/``F``/``O``/``U``)."""
    text = _clean_cell(value)
    if text is None:
        return None
    mapping = {"MALE": "M", "FEMALE": "F", "OTHER": "O", "UNKNOWN": "U"}
    if text.upper() in mapping:
        return mapping[text.upper()]
    if text[0].upper() in ("M", "F", "O", "U"):
        return text[0].upper()
    return None


def _to_iso_age(value) -> "str | None":
    """Convert an age in years to an ISO 8601 duration string (e.g. ``35`` -> ``P35Y``)."""
    text = _clean_cell(value)
    if text is None:
        return None
    try:
        years = float(text)
    except ValueError:
        return None
    if years <= 0:
        return None
    return f"P{int(years)}Y" if years == int(years) else f"P{years}Y"


def _extract_subject_metadata(eeg_struct: dict) -> dict:
    """Extract subject info from the ``.set`` struct.

    Returns ``{"subject_id": <str|None>, "bids": {...}}`` where ``subject_id`` is the always-available
    ``EEG.subject`` identity, and ``bids`` holds demographics parsed from ``EEG.BIDS.pInfo``. That
    ``pInfo`` is just the ``participants.tsv`` header row plus this subject's row that ``pop_importbids``
    copies into the ``.set``; it is only merged into the NWB Subject when the caller opts in (many BIDS
    datasets, e.g. ds004588, have a ``participants.tsv`` with no demographics, so it adds nothing).
    """
    subject = eeg_struct.get("subject")
    subject_id = _clean_cell(subject) if not isinstance(subject, str) else (subject.strip() or None)

    bids_info = dict()
    bids = eeg_struct.get("BIDS")
    if isinstance(bids, dict):
        fields = _parse_bids_pinfo(bids.get("pInfo"))
        participant_id = _clean_cell(fields.get("participant_id"))
        if participant_id:
            bids_info["subject_id"] = participant_id
        sex = _map_sex(fields.get("Gender") if "Gender" in fields else fields.get("Sex"))
        if sex:
            bids_info["sex"] = sex
        age = _to_iso_age(fields.get("Age"))
        if age:
            bids_info["age"] = age

    subject_metadata = dict(subject_id=subject_id, bids=bids_info)

    return subject_metadata


def _read_eeglab_recording(file_path: FilePath):
    """
    Read an EEGLAB ``.set`` file (with optional external ``.fdt``) into a SpikeInterface recording.

    Handles both EEGLAB layouts (self-contained ``.set`` with inline data, and a ``.set`` + ``.fdt``
    pair). Continuous data becomes a single-segment recording. Epoched data (``EEG.trials > 1``)
    becomes a multi-segment recording with one segment per epoch, on one timeline with the events: at the
    epochs' times in the source recording where ``EEG.urevent`` gives them, and otherwise laid out end to end
    from 0 (see ``_epoch_timeline``).

    Returns
    -------
    tuple
        ``(recording, events, subject_metadata, epochs, time_basis)`` where ``epochs`` is a list of per-epoch
        dicts (empty for continuous data) and ``time_basis`` says what the epochs' times are (``None`` for
        continuous data).
    """
    from spikeinterface.core import NumpyRecording

    file_path = Path(file_path)
    eeg_struct = _load_eeg_struct(file_path=file_path)

    sampling_frequency = float(eeg_struct["srate"])
    number_of_channels = int(eeg_struct["nbchan"])
    number_of_points = int(eeg_struct["pnts"])
    number_of_trials = int(np.atleast_1d(eeg_struct.get("trials", 1)).ravel()[0])
    epoch_start_time = float(np.atleast_1d(eeg_struct.get("xmin", 0.0)).ravel()[0])
    is_epoched = number_of_trials > 1

    data = eeg_struct.get("data")
    if isinstance(data, str):
        traces = _read_fdt_data(
            set_path=file_path,
            data_filename=data,
            number_of_channels=number_of_channels,
            number_of_points=number_of_points,
            number_of_trials=number_of_trials,
        )
    else:
        traces = _get_inline_data(
            set_path=file_path,
            data=data,
            number_of_channels=number_of_channels,
            number_of_points=number_of_points,
            number_of_trials=number_of_trials,
        )

    # First-sample time of each epoch on the timeline it shares with the events.
    timeline = (
        _epoch_timeline(
            eeg_struct=eeg_struct,
            sampling_frequency=sampling_frequency,
            number_of_points=number_of_points,
            number_of_trials=number_of_trials,
            epoch_start_time=epoch_start_time,
        )
        if is_epoched
        else None
    )
    epoch_onsets = timeline["onsets"] if is_epoched else [0.0]

    # One SpikeInterface segment per epoch; each segment is (n_points, n_channels) in microvolts.
    traces_per_segment = [traces[:, :, trial_index].T.astype("float32") for trial_index in range(number_of_trials)]
    t_starts = epoch_onsets if is_epoched else None

    channel_labels, locations = _extract_channel_info(eeg_struct=eeg_struct, number_of_channels=number_of_channels)
    channel_names = unique_channel_ids(channel_labels)
    warn_about_renamed_channels(
        labels=channel_labels,
        ids=channel_names,
        source=f"The EEGLAB dataset '{file_path.name}'",
        accepts_channels_to_skip=False,
    )
    events = _extract_events(
        eeg_struct=eeg_struct,
        sampling_frequency=sampling_frequency,
        number_of_points=number_of_points,
        number_of_trials=number_of_trials,
        epoch_onsets=epoch_onsets,
        events_from_urevent=is_epoched and timeline["events_from_urevent"],
    )

    epochs = []
    if is_epoched:
        epoch_duration = number_of_points / sampling_frequency
        for index, onset in enumerate(epoch_onsets):
            epochs.append(
                dict(
                    epoch_index=index,
                    start_time=onset,
                    stop_time=onset + epoch_duration,
                    label=timeline["labels"][index],
                    time_basis=timeline["time_basis"],
                )
            )

    recording = NumpyRecording(
        traces_list=traces_per_segment,
        sampling_frequency=sampling_frequency,
        channel_ids=channel_names,
        t_starts=t_starts,
    )
    # Gain of 1.0 with the data already in microvolts lets the ecephys writer scale microvolts to volts.
    recording.set_channel_gains(gains=np.ones(number_of_channels))
    recording.set_channel_offsets(offsets=np.zeros(number_of_channels))
    recording.set_property(key="channel_name", values=np.asarray(channel_names))
    set_original_channel_names(recording=recording, labels=channel_labels, ids=channel_names)
    if locations is not None:
        recording.set_property(key="location", values=np.asarray(locations, dtype="float64"))

    subject_metadata = _extract_subject_metadata(eeg_struct=eeg_struct)

    return recording, events, subject_metadata, epochs, (timeline["time_basis"] if is_epoched else None)


class EEGLABRecordingInterface(BaseRecordingExtractorInterface):
    """
    Data interface for converting EEGLAB (.set / .fdt) data to NWB.

    Reads EEGLAB datasets directly (without MNE), supporting both layouts: a self-contained ``.set``
    file with inline data, and a ``.set`` file paired with an external ``.fdt`` binary. The ``.set``
    structure is read with pymatreader and the ``.fdt`` binary with NumPy.

    Continuous datasets are written as a single ``ElectricalSeries``. Epoched datasets
    (``EEG.trials > 1``) are written as one ``ElectricalSeries`` per epoch into the same NWB file
    (named ``ElectricalSeriesEpoch{index}``), each placed at the epoch's time in the source recording where
    ``EEG.urevent`` gives it. A file that does not say where its epochs were has them laid out end to end from
    0 in epoch order, 1 s apart, which the epochs table's ``time_basis`` column and the series description
    say. Either way the epochs, their series and the events share one timeline. The per-epoch
    boundaries and time-locking event types are written to the NWB ``epochs`` table. In both cases
    ``EEG.event`` markers are written to a ``TimeIntervals`` table named ``"events"`` (disable with
    ``write_events=False``; disable the epochs table with ``write_epochs=False``). Several EEGLAB datasets
    written into one NWB file share both tables, with a ``source_file`` column saying which ``.set`` file each
    row came from; interfaces over one ``.set`` file write its rows once.

    ``subject_id`` is taken from ``EEG.subject``. Subject demographics from the in-struct
    ``EEG.BIDS.pInfo`` (a copy of ``participants.tsv``) are read only when
    ``import_bids_subject_metadata=True``; the canonical source is the dataset-root ``participants.tsv``.
    """

    display_name = "EEGLAB Recording"
    keywords = BaseRecordingExtractorInterface.keywords + ("EEG", "EEGLAB")
    associated_suffixes = (".set", ".fdt")
    info = "Interface for EEGLAB (.set / .fdt) recording data."

    @classmethod
    def get_source_schema(cls) -> dict:
        source_schema = super().get_source_schema()
        source_schema["properties"]["file_path"]["description"] = "Path to the EEGLAB .set file."
        return source_schema

    @classmethod
    def get_extractor_class(cls):
        from spikeinterface.core import NumpyRecording

        return NumpyRecording

    def _initialize_extractor(self, interface_kwargs: dict):
        """Read the EEGLAB file into a NumpyRecording, caching events, subject info, and epochs."""
        recording, events, subject_info, epochs, time_basis = _read_eeglab_recording(
            file_path=interface_kwargs["file_path"]
        )
        self._eeglab_events = events
        self._eeglab_subject_info = subject_info
        self._eeglab_epochs = epochs
        self._eeglab_time_basis = time_basis
        return recording

    def __init__(
        self,
        file_path: FilePath,
        *,
        verbose: bool = False,
        es_key: str | None = None,
        metadata_key: str | None = None,
        import_bids_subject_metadata: bool = False,
    ):
        """
        Load and prepare data for EEGLAB.

        Parameters
        ----------
        file_path : str or Path
            Path to the EEGLAB ``.set`` file. If the dataset stores its data in a separate ``.fdt``
            file, that file must be located next to the ``.set`` (the standard EEGLAB layout).
        verbose : bool, default: False
            Allows verbose.
        es_key : str, default: "ElectricalSeries"
            Deprecated. Use ``metadata_key`` instead.
        metadata_key : str, optional
            Key that indexes this interface's entries in the dict-based metadata. Defaults to
            ``"eeglab_recording"``.
        import_bids_subject_metadata : bool, default: False
            If True, subject demographics (sex, age) are read from the ``EEG.BIDS.pInfo`` struct — the
            per-subject copy of ``participants.tsv`` that ``pop_importbids`` stamps into the ``.set``.
            Off by default: many BIDS datasets store no demographics there, and the canonical source is
            the dataset-root ``participants.tsv``, better read by a BIDS-aware layer. ``subject_id`` is
            always taken from ``EEG.subject`` regardless of this flag.
        """
        super().__init__(file_path=file_path, verbose=verbose, es_key=es_key, metadata_key=metadata_key)
        if metadata_key is None:
            self.metadata_key = "eeglab_recording"
        self._import_bids_subject_metadata = import_bids_subject_metadata

    @property
    def is_epoched(self) -> bool:
        """Whether the EEGLAB dataset is epoched (``EEG.trials > 1``)."""
        return self.recording_extractor.get_num_segments() > 1

    def get_metadata(self, *, use_new_metadata_format: bool = True) -> DeepDict:
        metadata = super().get_metadata(use_new_metadata_format=use_new_metadata_format)
        description = "EEG data imported from an EEGLAB dataset."
        if getattr(self, "_eeglab_time_basis", None) == LAID_OUT_TIME_BASIS:
            description += (
                " The dataset is epoched and does not say where its epochs were in the recording, so the epochs are"
                f" laid out end to end from 0 s in epoch order, {_LAID_OUT_EPOCH_GAP_SECONDS:g} s apart: their times,"
                " and those of their events, are not recording times."
            )
        if use_new_metadata_format:
            metadata["Ecephys"]["ElectricalSeries"][self.metadata_key]["description"] = description
        elif self.es_key is not None:
            metadata["Ecephys"][self.es_key]["description"] = description

        # subject_id comes from EEG.subject; BIDS.pInfo demographics only when opted in (see __init__).
        info = getattr(self, "_eeglab_subject_info", dict())
        subject_metadata = dict()
        if info.get("subject_id"):
            subject_metadata["subject_id"] = info["subject_id"]
        if getattr(self, "_import_bids_subject_metadata", False):
            for key, value in info.get("bids", dict()).items():
                # a pInfo participant_id only fills subject_id when EEG.subject was empty
                if key == "subject_id" and subject_metadata.get("subject_id"):
                    continue
                subject_metadata[key] = value

        # Fill the schema-required fields (subject_id, sex, species) with defaults so metadata stays
        # valid whenever any real subject info is present (cf. Inscopix).
        if subject_metadata:
            subject_metadata.setdefault("subject_id", "Unknown")
            subject_metadata.setdefault("species", "Unknown species")
            subject_metadata.setdefault("sex", "U")
            if "Subject" in metadata:
                metadata["Subject"].update(subject_metadata)
            else:
                metadata["Subject"] = subject_metadata

        return metadata

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict | None = None,
        *,
        write_events: bool = True,
        write_epochs: bool = True,
        **conversion_options,
    ):
        """
        Add the EEGLAB data to an NWBFile.

        Continuous datasets are written as one ``ElectricalSeries``. Epoched datasets are written as one
        ``ElectricalSeries`` per epoch (named ``ElectricalSeriesEpoch{index}``) sharing a single
        electrodes table, each starting at its epoch's start time in the ``epochs`` table.

        Parameters
        ----------
        nwbfile : NWBFile
            The NWBFile to add the data to.
        metadata : dict, optional
            Metadata dictionary for constructing the NWBFile.
        write_events : bool, default: True
            If True, the EEGLAB ``EEG.event`` markers are written to a ``TimeIntervals`` table named
            ``"events"``, with a ``source_file`` column. If another EEGLAB interface has already written that
            table to the file, the rows are added to it.
        write_epochs : bool, default: True
            If True and the dataset is epoched, the per-epoch boundaries (and time-locking event types)
            are written to the NWB ``epochs`` table, or added to it as for the events. An ``epochs`` table
            with other columns, written by something else, is left alone with a warning.
        **conversion_options
            Additional keyword arguments forwarded to the recording ``add_to_nwbfile`` method.
        """
        metadata = metadata if metadata is not None else self.get_metadata()

        # For epoched data the recording is multi-segment, so the ecephys writer emits one
        # ElectricalSeries per epoch and appends the segment index to the series name. Marking the name
        # with "Epoch" lets downstream consumers recognize the epoch split (vs. e.g. an offset split).
        if self.is_epoched:
            from ....tools.spikeinterface.spikeinterface import _is_dict_based_metadata

            metadata = copy.deepcopy(metadata)
            if _is_dict_based_metadata(metadata):
                registry = metadata["Ecephys"].setdefault("ElectricalSeries", dict())
                series_metadata = registry.setdefault(self.metadata_key, dict())
                series_metadata["name"] = f"{series_metadata.get('name', 'ElectricalSeries')}Epoch"
            elif self.es_key is not None:
                series_metadata = metadata["Ecephys"].setdefault(self.es_key, dict())
                series_metadata["name"] = f"{series_metadata.get('name', self.es_key)}Epoch"

        super().add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, **conversion_options)

        if write_events and getattr(self, "_eeglab_events", None):
            self._add_events_to_nwbfile(nwbfile=nwbfile)
        if write_epochs and getattr(self, "_eeglab_epochs", None):
            self._add_epochs_to_nwbfile(nwbfile=nwbfile)

    def _add_events_to_nwbfile(self, nwbfile: NWBFile):
        add_rows_to_intervals_table(
            nwbfile=nwbfile,
            file_path=self.source_data["file_path"],
            name="events",
            description=(
                "Events imported from the EEGLAB EEG.event structure (from EEG.urevent, the unique events, for "
                "epoched datasets whose epochs are at their recording times), on the timeline of the dataset's "
                "series and epochs."
            ),
            columns={"label": "The EEGLAB event type."},
            rows=[
                dict(start_time=event["start_time"], stop_time=event["stop_time"], label=event["label"])
                for event in self._eeglab_events
            ],
            kind="EEGLAB",
            source_file_description=_SOURCE_FILE_DESCRIPTION,
        )

    def _add_epochs_to_nwbfile(self, nwbfile: NWBFile):
        """
        Write per-epoch boundaries, locking-event types and what the times are to the epochs table.

        ``add_epoch_column`` is not used: it cannot extend an epochs table that already has rows, which another
        interface in the same ``ConverterPipe``, or the caller of a pre-built ``NWBFile``, may have written.
        """
        add_rows_to_intervals_table(
            nwbfile=nwbfile,
            file_path=self.source_data["file_path"],
            name="epochs",
            description=(
                "Epochs of EEGLAB datasets. Each epoch is written as its own ElectricalSeries, starting at the "
                "epoch's start_time. The time_basis column says what the times are."
            ),
            columns={
                "epoch_index": "0-based index of the epoch (EEGLAB trial).",
                "label": "Type of the time-locking event for the epoch.",
                "time_basis": (
                    f"'{RECORDING_TIME_BASIS}': the epoch's time in the recording it was cut from, as EEG.urevent gives "
                    f"it. '{LAID_OUT_TIME_BASIS}': the dataset does not say where its epochs were in that recording, "
                    f"so they are laid out end to end from 0 s in epoch order, {_LAID_OUT_EPOCH_GAP_SECONDS:g} s apart, "
                    "and the time is not a recording time."
                ),
            },
            rows=[
                dict(
                    start_time=epoch["start_time"],
                    stop_time=epoch["stop_time"],
                    epoch_index=epoch["epoch_index"],
                    label=epoch["label"],
                    time_basis=epoch["time_basis"],
                )
                for epoch in self._eeglab_epochs
            ],
            kind="EEGLAB",
            source_file_description=_SOURCE_FILE_DESCRIPTION,
        )
