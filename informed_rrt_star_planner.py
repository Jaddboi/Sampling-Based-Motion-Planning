#!/usr/bin/python
import sys
import time
import pickle
import numpy as np
import cv2

from itertools import product
from math import cos, sin, pi, sqrt, log, atan2

from plotting_utils import draw_plan
from priority_queue import priority_dict
import matplotlib.pyplot as plt
from state import State
from environment import Environment

class InformedRRTStarPlanner:
    """
    Applies the Informed RRT* algorithm on a given grid world
    This is based on the Informed RRT* paper by Gammell given in the final project guidelines
    """

    def __init__(self, world, seed=None):
        self.environment = Environment(world, seed=seed)
        self.world = self.environment.world

    def sample_informed(self, start_state, dest_state, best):
        """
        Samples a state from the informed ellipse if a path
        has been found. Otherwise, samples the entire environment.
        """
        # this means no path has been found yet, so we use the original random sampling function from environment.py
        if best == float("inf"):
            return self.environment.sample_state()
        c_min = start_state.euclidean_distance(dest_state)

        # a shorter path than best doesn't exist
        if best <= c_min:
            return None

        # centre of ellipse
        centre_x = (start_state.x + dest_state.x) / 2
        centre_y = (start_state.y + dest_state.y) / 2

        # semi-major and semi-minor axes
        semi_major = best / 2
        semi_minor = sqrt(best**2 - c_min**2) / 2 # this comes for the boy pythagoras

        # orientation of ellipse
        dx = dest_state.x - start_state.x
        dy = dest_state.y - start_state.y
        theta = atan2(dy, dx)

        for _ in range(100):
            # uniform sample from the unit circle
            r = sqrt(self.environment.rng.random())
            angle = self.environment.rng.uniform(0, 2 * pi)

            # scale the sample to the ellipse
            x = r * cos(angle)
            y = r * sin(angle)
            scaled_x = semi_major * x
            scaled_y = semi_minor * y

            # rotate ellipse
            rotated_x = scaled_x * cos(theta) - scaled_y * sin(theta)
            rotated_y = scaled_x * sin(theta) + scaled_y * cos(theta)

            # translate ellipse
            sample_x = centre_x + rotated_x
            sample_y = centre_y + rotated_y
            
            state = State(round(sample_x), round(sample_y), None)
            if self.environment.is_within_bounds(state):
                cost = start_state.euclidean_distance(state) + state.euclidean_distance(dest_state)
                if cost < best:
                    return state
        return None

    def _follow_parent_pointers(self, state):
        """
        Returns the path [start_state, ..., destination_state] by following the
        parent pointers.
        """

        curr_ptr = state
        path = []

        while curr_ptr is not None:
            path.append(curr_ptr)
            curr_ptr = curr_ptr.parent

        # return a reverse copy of the path (so that first state is starting state)
        return path[::-1]

    def find_closest_state(self, tree_nodes, state):
        min_dist = float("Inf")
        closest_state = None
        for node in tree_nodes:
            dist = node.euclidean_distance(state)
            if dist < min_dist:
                closest_state = node
                min_dist = dist

        return closest_state

    def find_nearby_states(self, tree_nodes, state, max_radius):
        """
        Returns all states within the RRT* neighborhood radius of the given state
        """
        n = len(tree_nodes)
        gamma = 8 * self.environment.rows * self.environment.cols
        radius = min(sqrt((gamma * log(n)) / (pi * n)), max_radius) # formula from the A2 RRT* paper
        nearby_states = []
        for node in tree_nodes:
            if node.euclidean_distance(state) <= radius:
                nearby_states.append(node)
        return nearby_states

    def choose_parent(self, s_new, s_nearest, nearby_states):
        """
        Finds the parent that minimizes the cost of reaching the new state
        """
        best_parent = s_nearest
        best_cost = s_nearest.cost + s_nearest.euclidean_distance(s_new)

        for node in nearby_states:
            new_cost = node.cost + node.euclidean_distance(s_new)
            if new_cost < best_cost and self.environment.path_is_obstacle_free(node, s_new):
                best_parent = node
                best_cost = new_cost
        return best_parent

    def rewire(self, s_new, nearby_states):
        """
        Rewires nearby states through the new state if doing so reduces their cost
        """
        for node in nearby_states:
            # first check makes sure the new state is not the parent of itself
            # the second check makes sure there is no cycle (s_new cannot be the parent of it's parent)
            # the third check makes sure we dont give the root a parent
            if node is not s_new and node is not s_new.parent and node.parent is not None:
                new_cost = s_new.cost + s_new.euclidean_distance(node)
                if new_cost < node.cost and self.environment.path_is_obstacle_free(s_new, node):
                    node.reparent(s_new)

    def steer_towards(self, s_nearest, s_rand, max_radius):
        """
        Returns a new state s_new whose coordinates x and y
        are decided as follows:

        If s_rand is within a circle of max_radius from s_nearest
        then s_new.x = s_rand.x and s_new.y = s_rand.y

        Otherwise, s_rand is farther than max_radius from s_nearest.
        In this case we place s_new on the line from s_nearest to
        s_rand, at a distance of max_radius away from s_nearest.

        """
        distance = s_nearest.euclidean_distance(s_rand)
        if distance <= max_radius:
            x = s_rand.x
            y = s_rand.y
        else:
            x = round(s_nearest.x + (max_radius / distance) * (s_rand.x - s_nearest.x))
            y = round(s_nearest.y + (max_radius / distance) * (s_rand.y - s_nearest.y))
        s_new = State(x, y, s_nearest)
        return s_new


    def plan(self, start_state, dest_state, max_num_steps, max_steering_radius, dest_reached_radius, visualize=True, max_time=None):
        """
        Returns a path as a sequence of states [start_state, ..., dest_state]
        if dest_state is reachable from start_state. Otherwise returns [start_state].
        Assume both source and destination are in free space.
        """
        start_time = time.perf_counter()
        self.environment.collision_checks = 0
        assert self.environment.state_is_free(start_state)
        assert self.environment.state_is_free(dest_state)

        # The set containing the nodes of the tree
        tree_nodes = set()
        start_state.parent = None
        start_state.children = []
        start_state.cost = 0.0
        tree_nodes.add(start_state)
        dest_state.parent = None
        dest_state.children = []
        dest_state.cost = float("inf")

        # image to be used to display the tree
        if visualize:
            img = np.copy(self.world)

        plan = [start_state]
        best = float("inf")
        node_counts = []
        best_lens = []
        goal_candidates = []
        elapsed_times = []
        best_goal_parent = None

        if start_state.euclidean_distance(dest_state) < dest_reached_radius and self.environment.path_is_obstacle_free(start_state, dest_state):
            goal_candidates.append(start_state)
            best_goal_parent = start_state
            best = start_state.euclidean_distance(dest_state)

        if best != float("inf"):
            node_counts.append(len(tree_nodes))
            best_lens.append(best)
            elapsed_times.append(time.perf_counter() - start_time)

        iterations = 0
        for step in range(max_num_steps):
            # stop planning if the time limit has been reached
            if max_time is not None and time.perf_counter() - start_time >= max_time:
                break
            iterations += 1

            rand = self.sample_informed(start_state, dest_state, best)
            if rand is not None:
                s_nearest = self.find_closest_state(tree_nodes, rand)
                s_new = self.steer_towards(s_nearest, rand, max_steering_radius)

                if s_new not in tree_nodes and self.environment.path_is_obstacle_free(s_nearest, s_new):

                    # find nearby states and choose the best parent
                    nearby_states = self.find_nearby_states(tree_nodes, s_new, max_steering_radius)
                    best_parent = self.choose_parent(s_new, s_nearest, nearby_states)
                    s_new.reparent(best_parent)
                    tree_nodes.add(s_new)
                    self.rewire(s_new, nearby_states)

                    # check if the new state can reach the destination
                    if s_new.euclidean_distance(dest_state) < dest_reached_radius and self.environment.path_is_obstacle_free(s_new, dest_state):
                        goal_candidates.append(s_new)

                    # check for a better path to the destination
                    for node in goal_candidates:
                        new_len = node.cost + node.euclidean_distance(dest_state)
                        if new_len < best:
                            best = new_len
                            best_goal_parent = node
                    if best != float("inf"):
                        node_counts.append(len(tree_nodes))
                        best_lens.append(best)
                        elapsed_times.append(time.perf_counter() - start_time)

        # reconstruct the best path
        if best_goal_parent is not None:
            plan = self._follow_parent_pointers(best_goal_parent)
            dest_state.cost = best
            if best_goal_parent != dest_state:
                dest_state.parent = best_goal_parent
                plan.append(dest_state)

        # record performance metrics
        self.elapsed_times = elapsed_times
        self.metrics = {
            "success": best != float("inf"),
            "execution_time": time.perf_counter() - start_time,
            "time_to_first_solution": elapsed_times[0] if elapsed_times else None,
            "initial_path_length": best_lens[0] if best_lens else None,
            "final_path_length": best if best != float("inf") else None,
            "total_nodes": len(tree_nodes),
            "collision_checks": self.environment.collision_checks,
            "iterations": iterations
        }

        # draw the tree
        if visualize:
            for node in tree_nodes:
                cv2.circle(img, (node.x, node.y), 2, (0,0,0))
                if node.parent is not None:
                    cv2.line(img, (node.parent.x, node.parent.y), (node.x, node.y), (255,0,0))
            draw_plan(img, plan, bgr=(0,0,255), thickness=2)

        self.node_counts = node_counts
        self.best_lens = best_lens
        return plan
    

    def plot_path_lengths(self):
        plt.plot(self.node_counts, self.best_lens)
        plt.xlabel("Num of nodes")
        plt.ylabel("Len of best path")
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: rrt_planner.py occupancy_grid.pkl")
        sys.exit(1)

    pkl_file = open(sys.argv[1], 'rb') # rb = read binary
    # world is a numpy array representing the environment with dimensions (rows, cols, 3 color channels)
    world = pickle.load(pkl_file)
    pkl_file.close()

    rrt = InformedRRTStarPlanner(world)

    start_state = State(10, 10, None)
    dest_state1 = State(500, 500, None)
    dest_state2 = State(575, 125, None)
    dest_state3 = State(55, 555, None)

    max_num_steps = 5000
    max_steering_radius = 30
    dest_reached_radius = 50 
    """plan1 = rrt.plan(start_state,
                    dest_state1,
                    max_num_steps,
                    max_steering_radius,
                    dest_reached_radius)
    rrt.plot_path_lengths()"""
    
    plan2 = rrt.plan(start_state,
                    dest_state2,
                    max_num_steps,
                    max_steering_radius,
                    dest_reached_radius)
    rrt.plot_path_lengths()
    
    """plan3 = rrt.plan(start_state,
                    dest_state3,
                    max_num_steps,
                    max_steering_radius,
                    dest_reached_radius)
    rrt.plot_path_lengths()"""
