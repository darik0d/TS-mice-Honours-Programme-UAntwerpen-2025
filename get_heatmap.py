import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === CONFIGURATION ===
CSV_PATH = "csv-muizen/trial2.csv"
EXPERIMENT_NAME = CSV_PATH.split("/")[-1]
GRID_X = 10
GRID_Y = 10
BODY_PART = "nose"
NORMALIZE = True  # Scale counts to [0, 1]

# ======================

def load_dlc_csv(csv_path):
    df = pd.read_csv(csv_path, header=[0, 1, 2])

    # Drop scorer
    if 'scorer' in df.columns.get_level_values(0):
        df = df.drop(columns='scorer', level=0)

    bodyparts = sorted(set(df.columns.get_level_values(1)))
    frames = []
    for _, row in df.iterrows():
        points = {}
        for bp in bodyparts:
            try:
                scorer_name = df.columns.levels[0][0]
                x = row[(scorer_name, bp, 'x')]
                y = row[(scorer_name, bp, 'y')]
                likelihood = row[(scorer_name, bp, 'likelihood')]
                if likelihood >= 0:
                    points[bp] = (x, y)
            except KeyError:
                continue
        frames.append(points)
    return frames, bodyparts


def generate_heatmap(frames, body_part, grid_x=4, grid_y=4, normalize=False):
    # Collect all positions for the selected body part
    xs, ys = [], []
    for points in frames:
        if body_part in points:
            x, y = points[body_part]
            xs.append(x)
            ys.append(y)

    xs = np.array(xs)
    ys = np.array(ys)

    # Get limits
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    # Create histogram
    heatmap, xedges, yedges = np.histogram2d(
        xs, ys, bins=[grid_x, grid_y], range=[[xmin, xmax], [ymin, ymax]]
    )

    if normalize:
        heatmap = heatmap / heatmap.max()

    # Plot heatmap
    fig, ax = plt.subplots()
    cax = ax.imshow(
        heatmap.T, origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        cmap="hot", interpolation="nearest", aspect="auto"
    )
    ax.set_title(f"Heatmap for '{body_part}' of {EXPERIMENT_NAME} ({grid_x}x{grid_y} grid)")
    fig.colorbar(cax, ax=ax, label="Visit count" if not normalize else "Relative occupancy")
    plt.show()


if __name__ == "__main__":
    core_path = "csv-muizen/trial"
    frames, bodyparts = load_dlc_csv(CSV_PATH)
    generate_heatmap(frames, BODY_PART, GRID_X, GRID_Y, NORMALIZE)
