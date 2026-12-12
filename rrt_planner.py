#!/usr/bin/python
import sys
import time
import pickle
import numpy as np
import cv2

from itertools import product
from math import cos, sin, pi, sqrt

from plotting_utils import draw_plan
from priority_queue import priority_dict
import matplotlib.pyplot as plt
from state import State
from environment import Environment

class RRTPlanner:
    """
    Applies the RRT algorithm on a given grid world
    """

    def __init__(self, world, seed=None):
        self.environment = Environment(world, seed=seed)
        self.world = self.environment.world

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
        elapsed_times = []
        best_goal_parent = None

        if start_state.euclidean_distance(dest_state) < dest_reached_radius and self.environment.path_is_obstacle_free(start_state, dest_state):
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

            rand = self.environment.sample_state()
            s_nearest = self.find_closest_state(tree_nodes, rand)
            s_new = self.steer_towards(s_nearest, rand, max_steering_radius)

            if s_new not in tree_nodes and self.environment.path_is_obstacle_free(s_nearest, s_new):
                s_new.reparent(s_nearest)
                tree_nodes.add(s_new)

                # If we approach the destination within a few pixels
                # we're done. Return the path.
                
                if s_new.euclidean_distance(dest_state) < dest_reached_radius and self.environment.path_is_obstacle_free(s_new, dest_state):
                    new_len = s_new.cost + s_new.euclidean_distance(dest_state)

                    if new_len < best:
                        best = new_len
                        best_goal_parent = s_new


                # plot the new node and edge
                if visualize:
                    cv2.circle(img, (s_new.x, s_new.y), 2, (0,0,0)) # Draws a black circle of radius 2 at the new node
                    cv2.line(img, (s_nearest.x, s_nearest.y), (s_new.x, s_new.y), (255,0,0)) # Draws a blue line from the nearest node to the new node
                if best != float("inf"):
                    node_counts.append(len(tree_nodes))
                    best_lens.append(best)
                    elapsed_times.append(time.perf_counter() - start_time)

            # Keep showing the image for a bit even
            # if we don't add a new node and edge
            if visualize:
                cv2.imshow('image', img)
                cv2.waitKey(10)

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

        self.node_counts = node_counts
        self.best_lens = best_lens
        if visualize:
            draw_plan(img, plan, bgr=(0,0,255), thickness=2) # Draws the final path in red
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

    rrt = RRTPlanner(world)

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
