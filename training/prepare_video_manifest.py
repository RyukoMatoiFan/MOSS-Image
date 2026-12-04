"""Build filtered video training manifests from metadata JSON.

The input metadata file is a JSON list with records containing ``local_file``,
``prompt`` (or ``rich_prompt``), ``width``, ``height``, ``duration_ms``,
``star_num``, and ``work_id``. The output manifests are JSONL rows of
``{"video": ..., "caption": ...}`` suitable for :mod:`training.video_precache`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

_MULTISHOT_RE = re.compile(r"\bshot\s*[12]\b|分镜|镜头\s*[12]", re.IGNORECASE)
_ASPECT_ORDER = ("portrait", "square", "landscape")


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _aspect_name(width: Any, height: Any) -> str:
    try:
        ratio = float(width) / float(height)
    except (TypeError, ValueError, ZeroDivisionError):
        return "square"
    if ratio < 0.85:
        return "portrait"
    if ratio <= 1.18:
        return "square"
    return "landscape"


def _normalized_relative_name(local_file: Any) -> str:
    text = str(local_file or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _local_basename(local_file: Any) -> str:
    return PurePosixPath(_normalized_relative_name(local_file)).name


def scan_existing_files(videos_dir: Path) -> dict[str, Path]:
    """Index files below ``videos_dir`` by relative POSIX-style path using ``os.scandir``."""

    root = Path(videos_dir)
    index: dict[str, Path] = {}

    def scan(directory: Path, prefix: str) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            relative = f"{prefix}{entry.name}"
            try:
                if entry.is_file():
                    index[relative] = Path(entry.path)
                elif entry.is_dir():
                    scan(Path(entry.path), relative + "/")
            except OSError:
                continue

    scan(root, "")
    return index


def _match_existing_file(local_file: str, existing_files: Iterable[str]) -> str | None:
    if local_file in existing_files:
        return local_file
    basename = PurePosixPath(local_file).name
    matches = sorted(path for path in existing_files if PurePosixPath(path).name == basename)
    return matches[0] if matches else None


def _balanced_indices(rows: Sequence[Mapping[str, Any]], count: int) -> list[int]:
    """Select up to ``count`` row indices with aspect counts as even as possible."""

    count = min(count, len(rows))
    if count <= 0:
        return []
    base, remainder = divmod(count, len(_ASPECT_ORDER))
    quotas = {
        aspect: base + (1 if position < remainder else 0)
        for position, aspect in enumerate(_ASPECT_ORDER)
    }
    chosen: set[int] = set()
    for aspect in _ASPECT_ORDER:
        needed = quotas[aspect]
        if needed <= 0:
            continue
        for index, row in enumerate(rows):
            if index in chosen or row.get("aspect") != aspect:
                continue
            chosen.add(index)
            needed -= 1
            if needed == 0:
                break
    if len(chosen) < count:
        for index in range(len(rows)):
            if index in chosen:
                continue
            chosen.add(index)
            if len(chosen) == count:
                break
    return sorted(chosen)


def filter_and_select_records(
    records: Sequence[Mapping[str, Any]],
    existing_files: Iterable[str] | None = None,
    *,
    exclude_multishot: bool = False,
    min_stars: int = 0,
    min_duration_ms: int = 0,
    max_duration_ms: int = 0,
    max_clips: int = 0,
    balance_aspects: bool = False,
    seed: int | None = None,
    val_count: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter, rank, cap, and split metadata records into train/validation rows.

    Rows are ranked by descending integer ``star_num`` and then ``local_file``.
    ``max_clips`` caps the combined train+validation selection; ``0`` means no
    cap. Validation rows are taken from that selection, so the two outputs are
    always disjoint. Returned rows are copies with normalized ``local_file``,
    ``caption``, and ``aspect`` fields.
    """

    if min_stars < 0 or min_duration_ms < 0 or max_duration_ms < 0:
        raise ValueError("Star and duration thresholds must be nonnegative.")
    if max_duration_ms and min_duration_ms > max_duration_ms:
        raise ValueError("min_duration_ms cannot exceed max_duration_ms.")
    if max_clips < 0 or val_count < 0:
        raise ValueError("max_clips and val_count must be nonnegative.")

    existing_list = (
        {_normalized_relative_name(path) for path in existing_files}
        if existing_files is not None else None
    )
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    for record in records:
        original_local = str(record.get("local_file") or "").strip()
        if not original_local:
            continue
        local_file = _normalized_relative_name(original_local)
        if existing_list is not None:
            matched = _match_existing_file(local_file, existing_list)
            if matched is None:
                continue
            local_file = matched
        prompt = record.get("prompt")
        if prompt is None or not str(prompt).strip():
            prompt = record.get("rich_prompt")
        caption = str(prompt or "").strip()
        if not caption:
            continue
        if exclude_multishot and _MULTISHOT_RE.search(caption):
            continue
        stars = _as_int(record.get("star_num"))
        if stars < min_stars:
            continue
        duration_ms = _as_int(record.get("duration_ms"))
        if duration_ms < min_duration_ms:
            continue
        if max_duration_ms and duration_ms > max_duration_ms:
            continue
        row = dict(record)
        row["local_file"] = local_file
        row["caption"] = caption
        row["aspect"] = _aspect_name(record.get("width"), record.get("height"))
        candidates.append((stars, local_file, row))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    if seed is not None:
        rng = random.Random(seed)
        shuffled: list[tuple[int, str, dict[str, Any]]] = []
        position = 0
        while position < len(candidates):
            end = position + 1
            stars = candidates[position][0]
            while end < len(candidates) and candidates[end][0] == stars:
                end += 1
            tier = candidates[position:end]
            rng.shuffle(tier)
            shuffled.extend(tier)
            position = end
        candidates = shuffled
    ranked = [row for _, _, row in candidates]

    selection_count = len(ranked) if max_clips == 0 else min(max_clips, len(ranked))
    if balance_aspects:
        selected_indices = _balanced_indices(ranked, selection_count)
    else:
        selected_indices = list(range(selection_count))
    selected = [ranked[index] for index in selected_indices]

    if val_count == 0:
        return selected, []
    if val_count >= len(selected):
        raise ValueError(
            f"val_count ({val_count}) must leave at least one training clip "
            f"from {len(selected)} selected clips."
        )
    if balance_aspects:
        validation_indices = set(_balanced_indices(selected, val_count))
    else:
        validation_indices = set(range(val_count))
    train_rows = [row for index, row in enumerate(selected) if index not in validation_indices]
    val_rows = [row for index, row in enumerate(selected) if index in validation_indices]
    return train_rows, val_rows


def write_manifest(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    """Write rows containing ``video`` and ``caption`` as JSONL."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        video = str(row.get("video") or "").strip()
        caption = str(row.get("caption") or "").strip()
        if not video or not caption:
            raise ValueError("Manifest rows require non-empty 'video' and 'caption'.")
        lines.append(json.dumps({"video": video, "caption": caption}, ensure_ascii=False))
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _manifest_video_path(row: Mapping[str, Any], videos_dir: Path, downscale_dir: Path | None,
                         video_prefix: str | None) -> str:
    filename = _local_basename(row["local_file"])
    if video_prefix is not None:
        return video_prefix.rstrip("/\\") + "/" + filename
    if downscale_dir is not None:
        return str((downscale_dir / filename).resolve())
    return str((videos_dir / _normalized_relative_name(row["local_file"])).resolve())


def manifest_rows(rows: Iterable[Mapping[str, Any]], videos_dir: Path,
                  downscale_dir: Path | None = None, video_prefix: str | None = None) -> list[dict[str, Any]]:
    """Attach final manifest video paths to selected rows."""

    return [
        {
            **dict(row),
            "video": _manifest_video_path(row, videos_dir, downscale_dir, video_prefix),
        }
        for row in rows
    ]


def downscale_videos(rows: Iterable[Mapping[str, Any]], videos_dir: Path, downscale_dir: Path,
                     max_side: int, workers: int) -> list[Path]:
    """Downscale selected clips with parallel ffmpeg invocations.

    Existing non-empty outputs are skipped. Returns the output paths that are
    present after the run.
    """

    if max_side <= 0:
        raise ValueError(f"max_side must be positive, got {max_side}.")
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}.")
    source_root = Path(videos_dir)
    output_root = Path(downscale_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[Path, Path]] = []
    outputs: list[Path] = []
    seen_outputs: set[Path] = set()
    for row in rows:
        source = source_root / str(row["local_file"])
        output = output_root / _local_basename(row["local_file"])
        if output in seen_outputs:
            continue
        seen_outputs.add(output)
        outputs.append(output)
        if output.is_file() and output.stat().st_size > 0:
            continue
        if not source.is_file():
            raise FileNotFoundError(f"Selected video is missing: {source}")
        jobs.append((source, output))

    def encode_one(source: Path, output: Path) -> None:
        scale_expression = (
            f"if(gt(iw,ih),trunc(min({max_side},iw)/2)*2,-2):"
            f"if(gt(iw,ih),-2,trunc(min({max_side},ih)/2)*2)"
        )
        scale = "scale=" + scale_expression.replace(",", r"\,")
        tmp_out = output.with_suffix(".tmp.mp4")
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-vf", scale,
            "-c:v", "libx264", "-crf", "20", "-preset", "fast",
            "-an", "-movflags", "+faststart",
            str(tmp_out),
        ]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed for {source}: {result.stderr.strip()}")
        tmp_out.replace(output)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(encode_one, source, output) for source, output in jobs]
        for future in as_completed(futures):
            future.result()
    return outputs


def read_metadata(path: Path) -> list[dict[str, Any]]:
    """Read the metadata JSON list."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Metadata must be a JSON list: {path}")
    records = []
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Metadata row {index} is not an object.")
        records.append(row)
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare filtered video train/validation manifests.")
    parser.add_argument("--metadata", required=True, type=Path, help="JSON list of source video metadata.")
    parser.add_argument("--videos-dir", required=True, type=Path, help="Directory containing source videos.")
    parser.add_argument("--out-manifest", required=True, type=Path, help="Training JSONL output.")
    parser.add_argument("--exclude-multishot", action="store_true",
                        help="Drop prompts that mention shot 1/shot 2 or multi-shot markers.")
    parser.add_argument("--min-stars", type=int, default=0)
    parser.add_argument("--min-duration-ms", type=int, default=0)
    parser.add_argument("--max-duration-ms", type=int, default=0, help="0 means no duration cap.")
    parser.add_argument("--max-clips", type=int, default=0,
                        help="Cap on combined train+validation clips; 0 means no cap.")
    parser.add_argument("--balance-aspects", action="store_true",
                        help="Balance portrait/square/landscape quotas within the clip cap.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Deterministically shuffle within star tiers when set.")
    parser.add_argument("--val-count", type=int, default=0)
    parser.add_argument("--val-manifest", type=Path, default=None, help="Validation JSONL output.")
    parser.add_argument("--video-prefix", type=str, default=None,
                        help="Prefix written before each video filename instead of a local absolute path.")
    parser.add_argument("--downscale-dir", type=Path, default=None,
                        help="Optional directory for downscaled copies used in the manifests.")
    parser.add_argument("--max-side", type=int, default=0, help="Maximum video side for --downscale-dir.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg workers.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.val_count > 0 and args.val_manifest is None:
        parser.error("--val-manifest is required when --val-count is positive.")
    if args.val_manifest is not None and args.val_count <= 0:
        parser.error("--val-count must be positive when --val-manifest is set.")
    if args.downscale_dir is not None and args.max_side <= 0:
        parser.error("--max-side must be positive when --downscale-dir is set.")
    if args.workers < 1:
        parser.error("--workers must be positive.")

    records = read_metadata(args.metadata)
    existing = scan_existing_files(args.videos_dir)
    train_rows, val_rows = filter_and_select_records(
        records,
        existing.keys(),
        exclude_multishot=args.exclude_multishot,
        min_stars=args.min_stars,
        min_duration_ms=args.min_duration_ms,
        max_duration_ms=args.max_duration_ms,
        max_clips=args.max_clips,
        balance_aspects=args.balance_aspects,
        seed=args.seed,
        val_count=args.val_count,
    )
    if args.downscale_dir is not None:
        outputs = downscale_videos(
            [*train_rows, *val_rows], args.videos_dir, args.downscale_dir,
            args.max_side, args.workers,
        )
        logger.info("downscaled/verified %d videos in %s", len(outputs), args.downscale_dir)

    write_manifest(
        manifest_rows(train_rows, args.videos_dir, args.downscale_dir, args.video_prefix),
        args.out_manifest,
    )
    if args.val_manifest is not None:
        write_manifest(
            manifest_rows(val_rows, args.videos_dir, args.downscale_dir, args.video_prefix),
            args.val_manifest,
        )
    logger.info("wrote %d train and %d validation clips", len(train_rows), len(val_rows))


if __name__ == "__main__":
    main()
