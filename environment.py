import random
from state import State
from math import ceil


class Environment:
    """
    Represents a 2D occupancy grid environment.
    """

    def __init__(self, world, clearance=5, seed=None):
        # (rows, cols, channels) array with values in {0,..., 255}
        self.world = world

        # (rows, cols) binary array. Cell is 1 iff it is occupied
        self.rows = world.shape[0]
        self.cols = world.shape[1]
        self.occ_grid = (world[:, :, 0] == 0).astype("uint8")
        self.clearance = clearance
        self.rng = random.Random(seed)
        self.collision_checks = 0

    def is_within_bounds(self, state):
        """
        Returns true if the state is within the environment.
        """
        return 0 <= state.x < self.cols and 0 <= state.y < self.rows

    def state_is_free(self, state):
        """
        Does collision detection. Returns true iff the state and its nearby
        surroundings are free and within bounds.
        """
        if not self.is_within_bounds(state):
            return False

        x_min = state.x - self.clearance
        x_max = state.x + self.clearance + 1 # + 1 cause python slicing excludes the ending index
        y_min = state.y - self.clearance
        y_max = state.y + self.clearance + 1

        if x_min < 0 or y_min < 0 or x_max > self.cols or y_max > self.rows:
            return False
        return (self.occ_grid[y_min:y_max, x_min:x_max] == 0).all()

    def sample_state(self):
        """
        Samples a state uniformly from the environment.
        """
        x = self.rng.randint(0, self.cols - 1)
        y = self.rng.randint(0, self.rows - 1)
        return State(x, y, None)

    def path_is_obstacle_free(self, s_from, s_to):
        """
        Returns true if the line between two states (s_from, s_to) is obstacle-free. 
        """
        self.collision_checks += 1
        
        if not self.state_is_free(s_from) or not self.state_is_free(s_to):
            return False

        max_checks = max(1, ceil(s_from.euclidean_distance(s_to) * 2)) # check every 0.5 pixels along the line
        for i in range(max_checks):
            t = float(i) / max_checks
            x = round(s_from.x + t * (s_to.x - s_from.x))
            y = round(s_from.y + t * (s_to.y - s_from.y))
            mid = State(x, y, None)
            if not self.state_is_free(mid):
                return False

        # Otherwise the line is free, so return true
        return True