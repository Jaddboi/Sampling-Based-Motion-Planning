import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path

def create_empty_world():
    """
    Creates an empty 600 x 600 environment
    """
    return np.full((600, 600, 3), 255, dtype=np.uint8)

def create_central_obstacle():
    """
    Creates an environment with an obstacle in the middle
    """
    world = create_empty_world()
    world[180:420, 240:360] = 0
    return world

def create_narrow_passage():
    """
    Creates two regions separated by a wall with a narrow passage connecting them
    """
    world = create_empty_world()
    # upper part of the wall
    world[:288, 285:315] = 0
    # lower part of the wall
    world[312:, 285:315] = 0
    return world

def create_cluttered_environment():
    """
    Creates an environment containing multiple obstacles of different sizes at different locations
    """
    world = create_empty_world()
    world[78:151, 115:168] = 0
    world[178:252, 92:143] = 0
    world[327:427, 125:191] = 0
    world[464:520, 190:244] = 0
    world[105:209, 245:294] = 0
    world[249:369, 224:282] = 0
    world[310:388, 276:324] = 0
    world[64:128, 386:457] = 0
    world[177:276, 349:405] = 0
    world[377:475, 365:429] = 0
    world[265:330, 458:505] = 0
    world[425:517, 483:516] = 0
    world[142:163, 468:485] = 0
    world[534:552, 308:335] = 0
    world[210:231, 185:203] = 0
    return world

def create_alternating_walls():
    """
    Creates an environment with alternating walls
    """
    world = create_empty_world()
    # wall extending from the top
    world[:430, 218:250] = 0
    # wall extending from the bottom
    world[170:, 352:386] = 0
    return world

def create_environments():
    """
    Returns all the environments used in the experiments.
    """
    environments = {
        "open_space": create_empty_world(),
        "central_obstacle": create_central_obstacle(),
        "narrow_passage": create_narrow_passage(),
        "cluttered": create_cluttered_environment(),
        "alternating_walls": create_alternating_walls()}
    return environments

def create_scenarios():
    """
    Returns the three start and destination pairs used for each experimental environment
    """
    scenarios = {
        "top": ((50, 120), (550, 120)),
        "middle": ((50, 300), (550, 300)),
        "bottom": ((50, 480), (550, 480))}
    return scenarios

def save_environments(environments):
    """
    Saves all experimental environments as pickle files
    """
    directory = Path(__file__).resolve().parent / "worlds" / "experiments"
    directory.mkdir(parents=True, exist_ok=True)

    for name, world in environments.items():
        file_path = directory / f"{name}.pkl"
        with open(file_path, "wb") as file:
            pickle.dump(world, file)

        print("Saved:", file_path)

def display_environments(environments):
    """
    Displays all five experimental environments in one figure.
    """
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for i, (name, world) in enumerate(environments.items()):
        ax = axes[i]
        ax.imshow(world)
        ax.set_title(name.replace("_", " ").title())
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig("experimental_environments.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    environments = create_environments()
    save_environments(environments)
    display_environments(environments)