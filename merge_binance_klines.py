"""Merge Binance hourly kline ZIP archives into a clean dataset."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd


COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
OUTPUT_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
HOUR = pd.Timedelta(hours=1)


def _detect_timestamp_units(values: pd.Series) -> pd.Series:
    raw_values = values.astype("string").str.strip()
    digits_only = raw_values.str.fullmatch(r"\d+").fillna(False)
    lengths = raw_values.str.len()
    valid = digits_only & lengths.isin([13, 16])
    if not valid.all():
        invalid_values = raw_values[~valid].head(3).tolist()
        raise ValueError(
            "Timestamp non valido: sono attesi valori numerici di 13 o 16 "
            f"cifre; esempi non validi: {invalid_values}"
        )
    return lengths.map({13: "ms", 16: "us"})


def normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Binance open/close times to UTC datetimes and set timestamp."""
    missing_columns = {"open_time", "close_time"} - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Colonne timestamp mancanti: " + ", ".join(sorted(missing_columns))
        )

    normalized = df.copy()
    for column in ("open_time", "close_time"):
        raw_values = normalized[column].astype("string").str.strip()
        units = _detect_timestamp_units(raw_values)
        converted = pd.Series(
            pd.NaT, index=normalized.index, dtype="datetime64[ns, UTC]"
        )
        for unit in ("ms", "us"):
            mask = units.eq(unit)
            if mask.any():
                converted.loc[mask] = pd.to_datetime(
                    raw_values.loc[mask].astype("int64"),
                    unit=unit,
                    utc=True,
                )
        normalized[column] = converted

    normalized["timestamp"] = normalized["open_time"]
    return normalized


def _read_zip_file(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        csv_names = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        if len(csv_names) != 1:
            raise ValueError(
                f"{path.name}: atteso un solo CSV nell'archivio, trovati "
                f"{len(csv_names)}"
            )

        csv_name = csv_names[0]
        with archive.open(csv_name) as csv_file:
            first_line = csv_file.readline().decode("utf-8-sig")
        first_row = next(csv.reader([first_line]), [])
        has_header = not first_row or not first_row[0].strip().isdigit()

        with archive.open(csv_name) as csv_file:
            return pd.read_csv(
                csv_file,
                header=None,
                names=COLUMNS,
                skiprows=1 if has_header else 0,
                dtype="string",
                encoding="utf-8-sig",
            )


def _count_units(frames: Iterable[pd.DataFrame]) -> dict[str, Counter[str]]:
    counts = {"open_time": Counter(), "close_time": Counter()}
    for frame in frames:
        for column in counts:
            units = _detect_timestamp_units(frame[column])
            counts[column].update(units.tolist())
    return counts


def _find_hourly_gaps(timestamps: pd.Series) -> tuple[int, dict[str, int]]:
    missing_by_date: Counter[str] = Counter()
    values = timestamps.tolist()
    for previous, current in zip(values, values[1:]):
        if current - previous > HOUR:
            missing_hours = pd.date_range(
                start=previous + HOUR,
                end=current - pd.Timedelta(nanoseconds=1),
                freq="h",
            )
            missing_by_date.update(timestamp.date().isoformat() for timestamp in missing_hours)
    return sum(missing_by_date.values()), dict(sorted(missing_by_date.items()))


def merge_archives(input_dir: Path, symbol: str, output_dir: Path) -> None:
    archives = sorted(input_dir.glob(f"{symbol}-*.zip"))
    if not archives:
        raise FileNotFoundError(
            f"Nessun archivio ZIP per {symbol} trovato in {input_dir}"
        )

    frames = [_read_zip_file(path) for path in archives]
    timestamp_counts = _count_units(frames)
    row_count = sum(len(frame) for frame in frames)

    normalized_frames = [normalize_timestamps(frame) for frame in frames]
    data = pd.concat(normalized_frames, ignore_index=True)
    for column in PRICE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")

    data = data.sort_values("timestamp", kind="mergesort")
    duplicate_count = int(data.duplicated(subset="timestamp").sum())
    data = data.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)

    output = data[OUTPUT_COLUMNS]
    gap_count, gaps_by_date = _find_hourly_gaps(output["timestamp"])
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{symbol}_1h.csv"
    output.to_csv(csv_path, index=False)
    parquet_path = output_dir / f"{symbol}_1h.parquet"
    if importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"):
        output.to_parquet(parquet_path, index=False)
    else:
        print("Parquet non creato: installare pyarrow o fastparquet per abilitarlo.")

    print(f"Simbolo: {symbol}")
    print(f"File letti: {len(archives)}")
    print(f"Righe totali lette: {row_count}")
    print(f"Righe finali: {len(output)}")
    if not output.empty:
        print(
            "Intervallo UTC: "
            f"{output['timestamp'].iloc[0].isoformat()} - "
            f"{output['timestamp'].iloc[-1].isoformat()}"
        )
    print(f"Duplicati rimossi: {duplicate_count}")
    print(f"Buchi orari: {gap_count}")
    if gaps_by_date:
        print("Ore mancanti per data UTC:")
        for date, count in gaps_by_date.items():
            print(f"  {date}: {count}")
    else:
        print("Date con buchi: nessuna")
    for column, counts in timestamp_counts.items():
        print(
            f"Righe {column}: "
            f"ms={counts.get('ms', 0)}, µs={counts.get('us', 0)}"
        )
    print(f"CSV: {csv_path}")
    if parquet_path.exists():
        print(f"Parquet: {parquet_path}")


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Unisce gli archivi mensili ZIP delle candele Binance."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=root_dir / "datasets",
        help="Cartella degli ZIP (default: datasets accanto allo script).",
    )
    parser.add_argument(
        "--symbol",
        default="BTCUSDT",
        help="Simbolo Binance da elaborare (default: BTCUSDT).",
    )
    args = parser.parse_args()
    merge_archives(args.input_dir, args.symbol, root_dir)


if __name__ == "__main__":
    main()
