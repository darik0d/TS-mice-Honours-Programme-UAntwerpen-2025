import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# === CONFIGURATION ===
CSV_PATH = "csv-muizen/trial1.csv"  # <- change this
FRAME_RATE = 30  # frames per second
STRIDE = 5  # use every STRIDE-th frame


# ======================

def load_dlc_csv(csv_path):
    df = pd.read_csv(csv_path, header=[0, 1, 2])

    # Drop scorer
    if 'scorer' in df.columns.get_level_values(0):
        df = df.drop(columns='scorer', level=0)

    # Body parts are actually in level 1
    bodyparts = sorted(set(df.columns.get_level_values(1)))

    frames = []
    for _, row in df.iterrows():
        points = {}
        for bp in bodyparts:
            try:
                x = row[(df.columns.levels[0][0], bp, 'x')]
                y = row[(df.columns.levels[0][0], bp, 'y')]
                likelihood = row[(df.columns.levels[0][0], bp, 'likelihood')]
                if likelihood >= 0.5:
                    points[bp] = (x, y)
            except Exception as e:
                #print("Oeps", e, e.__cause__)
                continue
        frames.append(points)

    return frames, bodyparts

def print_progress(*args):
    if args[0] % 100 == 0:
        print(args)

def animate_frames(frames, bodyparts, frame_rate=30, stride=1):
    fig, ax = plt.subplots()
    scatters = {bp: ax.plot([], [], 'o', label=bp)[0] for bp in bodyparts}

    ax.set_xlim(0, 1280)  # Adjust as needed
    ax.set_ylim(0, 1024)
    ax.invert_yaxis()  # Origin at top-left
    ax.legend(loc="upper right")
    ax.set_title("TS mouse tracking")

    def init():
        for scatter in scatters.values():
            scatter.set_data([], [])
        return scatters.values()

    def update(frame_idx):
        points = frames[frame_idx]
        for bp in bodyparts:
            if bp in points:
                x, y = points[bp]
                scatters[bp].set_data([x], [y])
            else:
                scatters[bp].set_data([], [])
        return scatters.values()

    num_frames = len(frames)
    frame_indices = list(range(0, num_frames, stride))
    interval = 1000 / frame_rate  # in ms

    anim = FuncAnimation(fig, update, frames=frame_indices,
                         init_func=init, blit=True, interval=interval, repeat=False)
    anim.save("visialization.mp4", writer = 'ffmpeg', fps = FRAME_RATE, progress_callback=print_progress)
    plt.show()


if __name__ == "__main__":
    frames, bodyparts = load_dlc_csv(CSV_PATH)
    animate_frames(frames, bodyparts, FRAME_RATE, STRIDE)
