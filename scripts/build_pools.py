import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from gamefive.config import get_paths
from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import build_player_pools, comfort_set


def write_shrinkage_figure(pools: pd.DataFrame, path: Path) -> None:
    width, height = 800, 600
    left, top, size = 90, 50, 440
    bottom = top + size
    right = left + size
    image = Image.new("RGB", (width, height), "white")
    drawing = ImageDraw.Draw(image)
    drawing.line((left, top, left, bottom, right, bottom), fill="#333333", width=2)
    drawing.line((left, bottom, right, top), fill="#999999", width=1)
    font = ImageFont.load_default()
    for tick in (0.0, 0.5, 1.0):
        x = left + round(size * tick)
        y = bottom - round(size * tick)
        drawing.line((x, bottom, x, bottom + 6), fill="#333333")
        drawing.line((left - 6, y, left, y), fill="#333333")
        drawing.text((x - 8, bottom + 10), f"{tick:.1f}", fill="#333333", font=font)
        drawing.text((left - 35, y - 5), f"{tick:.1f}", fill="#333333", font=font)

    for row in pools.itertuples(index=False):
        x = left + round(size * float(row.p_raw))
        y = bottom - round(size * float(row.p_shrunk))
        drawing.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#1769aa")

    drawing.text((left + size // 2 - 45, bottom + 38), "Raw win rate", fill="#222222", font=font)
    drawing.text((left, top - 20), "Shrunk win rate", fill="#222222", font=font)
    drawing.text((left + 6, top + 8), "Diagonal = no shrinkage", fill="#777777", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _read_picks(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build time-safe player champion pools.")
    parser.add_argument(
        "--as-of-date",
        required=True,
        help="Exclusive cutoff date; picks on this date and later are not used.",
    )
    parser.add_argument("--min-games", type=int, default=1)
    args = parser.parse_args()

    paths = get_paths()
    picks = _read_picks(Path(paths.processed) / "oe" / "oe_picks.parquet")
    pools = build_player_pools(picks, as_of_date=args.as_of_date, min_games=args.min_games)
    comfort = comfort_set(
        pools,
        min_n=COMFORT_MIN_GAMES,
        top_share=COMFORT_TOP_SHARE,
    )
    date_label = pd.Timestamp(args.as_of_date).strftime("%Y%m%d")
    output_directory = Path(paths.processed) / "pools"
    output_directory.mkdir(parents=True, exist_ok=True)
    pools.to_parquet(output_directory / f"player_pools_{date_label}.parquet", index=False)
    comfort.to_parquet(output_directory / f"comfort_set_{date_label}.parquet", index=False)
    figure_path = Path(paths.reports) / "figures" / "shrinkage_effect.png"
    write_shrinkage_figure(pools, figure_path)

    print(f"As-of date (exclusive): {pd.Timestamp(args.as_of_date).date()}")
    print(f"Prior win rate: {pools.attrs.get('p_prior', 'not available')}")
    print(f"Estimated k: {pools.attrs.get('k', 'not available')}")
    print(f"Player-champion cells: {len(pools)}")
    print(f"Comfort-set cells: {len(comfort)}")
    print(f"Filters: {pools.attrs.get('filters', {})}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()