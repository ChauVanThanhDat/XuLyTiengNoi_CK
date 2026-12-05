from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GMMHMM
from python_speech_features import delta, mfcc
from scipy.io import wavfile
from matplotlib.patches import Rectangle


VOWELS = ("a", "e", "i", "o", "u")
MFCC_DIMS = (13, 26, 39)
N_STATES_VALUES = (3, 4, 5)
N_MIXES_VALUES = (1, 2, 3)
SAMPLE_RATE = 16_000
FRAME_LENGTH_SECONDS = 0.025
FRAME_STEP_SECONDS = 0.010
SILENCE_THRESHOLD_RATIO = 0.08


@dataclass
class AudioRecord:
    path: Path
    speaker: str
    label: str
    waveform: np.ndarray
    speech: np.ndarray
    speech_start: int
    speech_end: int
    frame_rms: np.ndarray
    frame_times: np.ndarray
    features: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Speaker-independent vowel recognition with MFCC GMM-HMMs."
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=workspace / "NguyenAmHuanLuyen",
        help="Training folder containing speaker subfolders and vowel WAV files.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=workspace / "NguyenAmKiemThu",
        help="Test folder containing speaker subfolders and vowel WAV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "results_bt3",
        help="Folder for CSV, JSON, model, and visualization outputs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.20,
        help="Fraction of training speakers held out for model selection.",
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=0.01)
    return parser.parse_args()


def read_audio(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, samples = wavfile.read(path)
    if samples.ndim == 2:
        samples = samples.astype(np.float64).mean(axis=1)
    elif samples.ndim != 1:
        raise ValueError(f"Unsupported WAV shape in {path}: {samples.shape}")

    if np.issubdtype(samples.dtype, np.integer):
        scale = float(max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max))
        waveform = samples.astype(np.float64) / scale
    else:
        waveform = samples.astype(np.float64)

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"{path} has sample rate {sample_rate} Hz; expected {SAMPLE_RATE} Hz."
        )
    if waveform.size == 0:
        raise ValueError(f"WAV file is empty: {path}")

    waveform -= np.mean(waveform)
    return sample_rate, waveform


def trim_silence(
    waveform: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray]:
    frame_length = int(round(FRAME_LENGTH_SECONDS * sample_rate))
    frame_step = int(round(FRAME_STEP_SECONDS * sample_rate))
    if waveform.size < frame_length:
        raise ValueError("Audio is shorter than one analysis frame.")

    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)[
        ::frame_step
    ]
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    threshold = max(float(np.max(frame_rms)) * SILENCE_THRESHOLD_RATIO, 1e-8)
    active_frames = np.flatnonzero(frame_rms >= threshold)
    if active_frames.size == 0:
        raise ValueError("No speech frames found; check the silence threshold.")

    start = int(active_frames[0] * frame_step)
    end = min(int(active_frames[-1] * frame_step + frame_length), waveform.size)
    frame_times = (
        np.arange(frame_rms.size) * frame_step + frame_length / 2
    ) / sample_rate
    return waveform[start:end], start, end, frame_rms, frame_times


def load_dataset(folder: Path) -> list[AudioRecord]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {folder}")

    records: list[AudioRecord] = []
    speaker_dirs = sorted(path for path in folder.iterdir() if path.is_dir())
    if not speaker_dirs:
        raise ValueError(f"No speaker subfolders found in {folder}")

    for speaker_dir in speaker_dirs:
        for vowel in VOWELS:
            path = speaker_dir / f"{vowel}.wav"
            if not path.is_file():
                raise FileNotFoundError(f"Missing vowel recording: {path}")

            sample_rate, waveform = read_audio(path)
            speech, start, end, frame_rms, frame_times = trim_silence(
                waveform, sample_rate
            )
            records.append(
                AudioRecord(
                    path=path,
                    speaker=speaker_dir.name,
                    label=vowel,
                    waveform=waveform,
                    speech=speech,
                    speech_start=start,
                    speech_end=end,
                    frame_rms=frame_rms,
                    frame_times=frame_times,
                )
            )
    return records


def extract_features(record: AudioRecord) -> np.ndarray:
    static = mfcc(
        record.speech,
        samplerate=SAMPLE_RATE,
        winlen=FRAME_LENGTH_SECONDS,
        winstep=FRAME_STEP_SECONDS,
        numcep=13,
        nfilt=26,
        nfft=512,
        preemph=0.97,
        appendEnergy=True,
        winfunc=np.hamming,
    )
    first_delta = delta(static, N=2)
    second_delta = delta(first_delta, N=2)
    features = np.concatenate((static, first_delta, second_delta), axis=1)
    if not np.all(np.isfinite(features)):
        raise ValueError(f"MFCC extraction produced non-finite values: {record.path}")
    record.features = features.astype(np.float64)
    return record.features


def feature_matrix(record: AudioRecord, dimensions: int) -> np.ndarray:
    if record.features is None:
        raise ValueError(f"MFCC features were not extracted: {record.path}")
    return record.features[:, :dimensions]


def records_by_label(
    records: Iterable[AudioRecord], dimensions: int
) -> dict[str, list[np.ndarray]]:
    grouped = {vowel: [] for vowel in VOWELS}
    for record in records:
        grouped[record.label].append(feature_matrix(record, dimensions))
    for vowel, sequences in grouped.items():
        if not sequences:
            raise ValueError(f"No {vowel} examples found in the selected split.")
    return grouped


def initial_left_to_right(n_states: int) -> tuple[np.ndarray, np.ndarray]:
    start_probability = np.zeros(n_states, dtype=np.float64)
    start_probability[0] = 1.0
    transitions = np.zeros((n_states, n_states), dtype=np.float64)
    for state in range(n_states - 1):
        transitions[state, state] = 0.6
        transitions[state, state + 1] = 0.4
    transitions[-1, -1] = 1.0
    return start_probability, transitions


def train_model(
    sequences: list[np.ndarray],
    n_states: int,
    n_mixes: int,
    seed: int,
    max_iter: int,
    tolerance: float,
) -> tuple[GMMHMM, list[float]]:
    if any(len(sequence) < n_states for sequence in sequences):
        raise ValueError("An MFCC sequence is shorter than the requested HMM.")

    observations = np.concatenate(sequences, axis=0)
    lengths = [len(sequence) for sequence in sequences]
    start_probability, transitions = initial_left_to_right(n_states)
    model = GMMHMM(
        n_components=n_states,
        n_mix=n_mixes,
        covariance_type="diag",
        n_iter=max_iter,
        tol=tolerance,
        random_state=seed,
        init_params="mcw",
        params="tmcw",
        covars_prior=0.01,
        covars_weight=1.0,
        verbose=False,
    )
    model.startprob_ = start_probability
    model.transmat_ = transitions
    model.fit(observations, lengths)
    return model, [float(value) for value in model.monitor_.history]


def predict_sequence(
    sequence: np.ndarray, models: dict[str, GMMHMM]
) -> tuple[str, dict[str, float]]:
    scores = {vowel: float(models[vowel].score(sequence)) for vowel in VOWELS}
    if not all(np.isfinite(score) for score in scores.values()):
        raise ValueError("A model returned a non-finite log-likelihood.")
    prediction = max(VOWELS, key=lambda vowel: scores[vowel])
    return prediction, scores


def accuracy_percent(records: list[AudioRecord], models: dict[str, GMMHMM], dims: int) -> float:
    correct = 0
    for record in records:
        prediction, _ = predict_sequence(feature_matrix(record, dims), models)
        correct += prediction == record.label
    return 100.0 * correct / len(records)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_preprocessing(records: list[AudioRecord], output_path: Path) -> None:
    examples = [next(record for record in records if record.label == vowel) for vowel in VOWELS]
    figure, axes = plt.subplots(len(VOWELS), 2, figsize=(14, 15), constrained_layout=True)

    for row, record in enumerate(examples):
        duration = len(record.waveform) / SAMPLE_RATE
        time_axis = np.arange(len(record.waveform)) / SAMPLE_RATE
        start_time = record.speech_start / SAMPLE_RATE
        end_time = record.speech_end / SAMPLE_RATE

        waveform_axis = axes[row, 0]
        waveform_axis.plot(time_axis, record.waveform, linewidth=0.55)
        waveform_axis.axvspan(start_time, end_time, color="tab:green", alpha=0.2)
        waveform_axis.set_xlim(0, duration)
        waveform_axis.set_ylabel(f"/{record.label}/")
        waveform_axis.set_title("Waveform: detected speech region" if row == 0 else "")
        waveform_axis.grid(alpha=0.2)

        rms_axis = waveform_axis.twinx()
        rms_axis.plot(
            record.frame_times,
            record.frame_rms,
            color="tab:orange",
            linewidth=0.8,
            alpha=0.8,
        )
        rms_axis.axhline(
            np.max(record.frame_rms) * SILENCE_THRESHOLD_RATIO,
            color="tab:red",
            linestyle="--",
            linewidth=0.8,
        )
        rms_axis.set_yticks([])

        features = feature_matrix(record, 13)
        feature_axis = axes[row, 1]
        image = feature_axis.imshow(
            features.T,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=(0, len(features) * FRAME_STEP_SECONDS, 0, 13),
            cmap="magma",
        )
        feature_axis.set_ylabel(f"/{record.label}/")
        feature_axis.set_title("13 static MFCCs over time" if row == 0 else "")
        feature_axis.set_yticks((0, 4, 8, 12))
        figure.colorbar(image, ax=feature_axis, fraction=0.025, pad=0.02)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    figure.suptitle("BT3 preprocessing examples (one training recording per vowel)")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_validation_heatmaps(rows: list[dict[str, object]], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, dimensions in zip(axes, MFCC_DIMS):
        matrix = np.full((len(N_STATES_VALUES), len(N_MIXES_VALUES)), np.nan)
        for row in rows:
            if int(row["n_mfcc"]) == dimensions:
                state_index = N_STATES_VALUES.index(int(row["n_states"]))
                mix_index = N_MIXES_VALUES.index(int(row["n_mixes"]))
                matrix[state_index, mix_index] = float(row["validation_accuracy_percent"])
        image = axis.imshow(matrix, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(N_MIXES_VALUES)), labels=N_MIXES_VALUES)
        axis.set_yticks(range(len(N_STATES_VALUES)), labels=N_STATES_VALUES)
        axis.set_xlabel("nMixes")
        axis.set_ylabel("nStates")
        axis.set_title(f"N_MFCC = {dimensions}")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                axis.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center", color="white")
    figure.colorbar(image, ax=axes, label="Validation accuracy (%)", shrink=0.85)
    figure.suptitle("Validation accuracy for the 27 hyperparameter combinations")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def create_confusion_matrix(
    records: list[AudioRecord], models: dict[str, GMMHMM], dimensions: int
) -> tuple[np.ndarray, list[dict[str, object]]]:
    matrix = np.zeros((len(VOWELS), len(VOWELS)), dtype=np.int64)
    rows = []
    for record in records:
        prediction, scores = predict_sequence(feature_matrix(record, dimensions), models)
        matrix[VOWELS.index(record.label), VOWELS.index(prediction)] += 1
        rows.append(
            {
                "file": str(record.path),
                "speaker": record.speaker,
                "true_label": record.label,
                "predicted_label": prediction,
                "correct": prediction == record.label,
                "log_likelihood_a": scores["a"],
                "log_likelihood_e": scores["e"],
                "log_likelihood_i": scores["i"],
                "log_likelihood_o": scores["o"],
                "log_likelihood_u": scores["u"],
            }
        )
    return matrix, rows


def plot_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(VOWELS)), labels=[f"/{vowel}/" for vowel in VOWELS])
    axis.set_yticks(range(len(VOWELS)), labels=[f"/{vowel}/" for vowel in VOWELS])
    axis.set_xlabel("Predicted vowel")
    axis.set_ylabel("True vowel")
    axis.set_title("Confusion matrix on the held-out test set")
    figure.colorbar(image, ax=axis, label="Number of recordings")

    for row in range(len(VOWELS)):
        for column in range(len(VOWELS)):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )

    correct_cells = np.diag(matrix)
    best_correct = int(np.argmax(correct_cells))
    axis.add_patch(
        Rectangle(
            (best_correct - 0.48, best_correct - 0.48),
            0.96,
            0.96,
            fill=False,
            edgecolor="lime",
            linewidth=2.5,
            label=f"Most correct: /{VOWELS[best_correct]}/",
        )
    )

    incorrect = matrix.copy()
    np.fill_diagonal(incorrect, 0)
    if np.any(incorrect):
        worst_row, worst_column = np.unravel_index(np.argmax(incorrect), incorrect.shape)
        axis.add_patch(
            Rectangle(
                (worst_column - 0.48, worst_row - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor="red",
                linewidth=2.5,
                label=(
                    f"Most confused: /{VOWELS[worst_row]}/ → "
                    f"/{VOWELS[worst_column]}/"
                ),
            )
        )
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_training_curves(
    histories: dict[str, list[float]], output_path: Path, config: dict[str, int]
) -> None:
    figure, axes = plt.subplots(1, len(VOWELS), figsize=(17, 4.5), constrained_layout=True)
    for axis, vowel in zip(axes, VOWELS):
        history = histories[vowel]
        axis.plot(np.arange(1, len(history) + 1), history, marker=".", linewidth=1)
        axis.set_title(f"/{vowel}/")
        axis.set_xlabel("EM iteration")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Training log-likelihood")
    figure.suptitle(
        "Baum–Welch/EM convergence "
        f"(N_MFCC={config['n_mfcc']}, nStates={config['n_states']}, "
        f"nMixes={config['n_mixes']})"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_viterbi_paths(
    records: list[AudioRecord],
    models: dict[str, GMMHMM],
    dimensions: int,
    n_states: int,
    seed: int,
    output_path: Path,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    selected = rng.sample(records, min(5, len(records)))
    figure, axes = plt.subplots(
        len(selected), 1, figsize=(12, max(3.0, 2.2 * len(selected))), squeeze=False
    )
    path_rows = []
    for axis, record in zip(axes[:, 0], selected):
        sequence = feature_matrix(record, dimensions)
        prediction, scores = predict_sequence(sequence, models)
        _, states = models[prediction].decode(sequence, algorithm="viterbi")
        times = np.arange(len(states)) * FRAME_STEP_SECONDS
        axis.step(times, states + 1, where="post", linewidth=1.5)
        axis.set_yticks(range(1, n_states + 1))
        axis.set_ylim(0.5, n_states + 0.5)
        axis.set_xlim(0, max(len(states) * FRAME_STEP_SECONDS, FRAME_STEP_SECONDS))
        axis.set_ylabel("State")
        axis.set_title(
            f"{record.path.name} ({record.speaker}) — true: /{record.label}/, "
            f"predicted: /{prediction}/"
        )
        axis.grid(alpha=0.25)
        path_rows.append(
            {
                "file": str(record.path),
                "true_label": record.label,
                "predicted_label": prediction,
                "viterbi_log_probability": float(scores[prediction]),
                "state_sequence_1_based": " ".join(str(int(state) + 1) for state in states),
            }
        )
    axes[-1, 0].set_xlabel("Time (s)")
    figure.suptitle("Viterbi state paths for five reproducibly selected test recordings")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path_rows


def main() -> None:
    args = parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_records = load_dataset(args.train_dir)
    test_records = load_dataset(args.test_dir)
    train_speakers = sorted({record.speaker for record in training_records})
    test_speakers = sorted({record.speaker for record in test_records})
    overlap = sorted(set(train_speakers) & set(test_speakers))
    if overlap:
        raise ValueError(
            "Training and test folders contain overlapping speakers: "
            + ", ".join(overlap)
        )

    for record in training_records + test_records:
        extract_features(record)

    rng = random.Random(args.seed)
    validation_count = max(1, round(len(train_speakers) * args.validation_fraction))
    validation_speakers = sorted(rng.sample(train_speakers, validation_count))
    validation_set = set(validation_speakers)
    validation_records = [
        record for record in training_records if record.speaker in validation_set
    ]
    fit_records = [
        record for record in training_records if record.speaker not in validation_set
    ]
    if not fit_records or not validation_records:
        raise ValueError("The speaker-level training/validation split is empty.")

    plot_preprocessing(training_records, args.output_dir / "preprocessing_steps.png")

    validation_rows: list[dict[str, object]] = []
    candidate_index = 0
    total_candidates = len(MFCC_DIMS) * len(N_STATES_VALUES) * len(N_MIXES_VALUES)
    for dimensions in MFCC_DIMS:
        grouped = records_by_label(fit_records, dimensions)
        for n_states in N_STATES_VALUES:
            for n_mixes in N_MIXES_VALUES:
                candidate_index += 1
                models: dict[str, GMMHMM] = {}
                for vowel_index, vowel in enumerate(VOWELS):
                    model, _ = train_model(
                        grouped[vowel],
                        n_states,
                        n_mixes,
                        args.seed + candidate_index * 10 + vowel_index,
                        args.max_iter,
                        args.tolerance,
                    )
                    models[vowel] = model
                validation_accuracy = accuracy_percent(
                    validation_records, models, dimensions
                )
                validation_rows.append(
                    {
                        "n_mfcc": dimensions,
                        "n_states": n_states,
                        "n_mixes": n_mixes,
                        "validation_accuracy_percent": validation_accuracy,
                    }
                )
                print(
                    f"[{candidate_index:02d}/{total_candidates}] "
                    f"N_MFCC={dimensions}, nStates={n_states}, nMixes={n_mixes}: "
                    f"validation accuracy={validation_accuracy:.2f}%"
                )

    best_row = sorted(
        validation_rows,
        key=lambda row: (
            -float(row["validation_accuracy_percent"]),
            int(row["n_mfcc"]),
            int(row["n_states"]),
            int(row["n_mixes"]),
        ),
    )[0]
    best_config = {
        "n_mfcc": int(best_row["n_mfcc"]),
        "n_states": int(best_row["n_states"]),
        "n_mixes": int(best_row["n_mixes"]),
    }

    # Refit the selected configuration using every labeled training speaker.
    full_training = records_by_label(training_records, best_config["n_mfcc"])
    final_models: dict[str, GMMHMM] = {}
    histories: dict[str, list[float]] = {}
    for vowel_index, vowel in enumerate(VOWELS):
        model, history = train_model(
            full_training[vowel],
            best_config["n_states"],
            best_config["n_mixes"],
            args.seed + 10_000 + vowel_index,
            args.max_iter,
            args.tolerance,
        )
        final_models[vowel] = model
        histories[vowel] = history

    test_matrix, prediction_rows = create_confusion_matrix(
        test_records, final_models, best_config["n_mfcc"]
    )
    test_accuracy = 100.0 * np.trace(test_matrix) / np.sum(test_matrix)

    write_csv(
        args.output_dir / "validation_results.csv",
        ["n_mfcc", "n_states", "n_mixes", "validation_accuracy_percent"],
        validation_rows,
    )
    write_csv(
        args.output_dir / "test_predictions.csv",
        [
            "file",
            "speaker",
            "true_label",
            "predicted_label",
            "correct",
            "log_likelihood_a",
            "log_likelihood_e",
            "log_likelihood_i",
            "log_likelihood_o",
            "log_likelihood_u",
        ],
        prediction_rows,
    )
    write_csv(
        args.output_dir / "test_confusion_matrix.csv",
        ["true_label"] + list(VOWELS),
        [
            {"true_label": vowel, **dict(zip(VOWELS, test_matrix[index].tolist()))}
            for index, vowel in enumerate(VOWELS)
        ],
    )
    write_csv(
        args.output_dir / "preprocessing_segments.csv",
        ["file", "speaker", "label", "speech_start_seconds", "speech_end_seconds"],
        [
            {
                "file": str(record.path),
                "speaker": record.speaker,
                "label": record.label,
                "speech_start_seconds": record.speech_start / SAMPLE_RATE,
                "speech_end_seconds": record.speech_end / SAMPLE_RATE,
            }
            for record in training_records + test_records
        ],
    )
    write_csv(
        args.output_dir / "training_log_likelihood.csv",
        ["vowel", "iteration", "log_likelihood"],
        [
            {"vowel": vowel, "iteration": index, "log_likelihood": value}
            for vowel, history in histories.items()
            for index, value in enumerate(history, start=1)
        ],
    )

    with (args.output_dir / "best_model_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                **best_config,
                "validation_accuracy_percent": float(
                    best_row["validation_accuracy_percent"]
                ),
                "test_accuracy_percent": test_accuracy,
                "validation_speakers": validation_speakers,
                "training_speakers": len(train_speakers),
                "test_speakers": len(test_speakers),
                "training_recordings": len(training_records),
                "test_recordings": len(test_records),
                "sample_rate_hz": SAMPLE_RATE,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    import joblib

    joblib.dump(final_models, args.output_dir / "best_gmm_hmm_models.joblib")

    plot_validation_heatmaps(
        validation_rows, args.output_dir / "validation_accuracy_heatmaps.png"
    )
    plot_confusion_matrix(test_matrix, args.output_dir / "test_confusion_matrix.png")
    plot_training_curves(
        histories, args.output_dir / "em_convergence.png", best_config
    )
    viterbi_rows = plot_viterbi_paths(
        test_records,
        final_models,
        best_config["n_mfcc"],
        best_config["n_states"],
        args.seed,
        args.output_dir / "viterbi_test_examples.png",
    )
    write_csv(
        args.output_dir / "viterbi_test_examples.csv",
        [
            "file",
            "true_label",
            "predicted_label",
            "viterbi_log_probability",
            "state_sequence_1_based",
        ],
        viterbi_rows,
    )

    print("\nSelected model:", best_config)
    print(f"Validation accuracy: {float(best_row['validation_accuracy_percent']):.2f}%")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Training speakers: {len(train_speakers)}; test speakers: {len(test_speakers)}")
    print(f"Outputs saved to: {ascii(str(args.output_dir))}")


if __name__ == "__main__":
    main()
