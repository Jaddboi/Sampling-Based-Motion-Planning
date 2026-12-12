import unittest
import numpy as np
from math import isclose, sqrt

from state import State
from environment import Environment
from rrt_planner import RRTPlanner
from rrt_star_planner import RRTStarPlanner
from informed_rrt_star_planner import InformedRRTStarPlanner

from unittest.mock import patch

class TestState(unittest.TestCase):
    """
    Tests the State class, cost calculations, reparenting, and maintaining valid tree structures
    """

    def test_euclidean_distance(self):
        """
        Tests the calculation of the Euclidean distance between two states
        """
        a = State(0, 0, None)
        b = State(3, 4, None)
        self.assertEqual(a.euclidean_distance(b), 5)

    def test_reparent(self):
        """
        Tests that state cost and the costs of all its descendants are updated correctly when changing the parent of a state
        """
        # create the initial tree
        start = State(0, 0, None, 0)
        a = State(0, 3, None)
        a.reparent(start)
        b = State(2, 0, None)
        b.reparent(start)
        c = State(4, 0, None)
        c.reparent(a)
        d = State(4, 3, None)
        d.reparent(c)

        # cost before reparenting
        self.assertEqual(c.cost, 8)
        self.assertEqual(d.cost, 11)

        c.reparent(b)

        # cost after reparenting
        self.assertEqual(c.cost, 4)
        self.assertEqual(d.cost, 7)
        # check that the parent-child relationships are updated correctly
        self.assertIs(c.parent, b)
        self.assertNotIn(c, a.children)
        self.assertIn(c, b.children)

    def test_cycle_prevention(self):
        """
        Tests that a state cannot be reparented to one of its descendants (no cycle in the tree)
        """
        start = State(0, 0, None, 0)
        a = State(3, 0, None)
        a.reparent(start)
        b = State(6, 0, None)
        b.reparent(a)
        with self.assertRaises(ValueError):
            a.reparent(b)

    def test_root_protection(self):
        """
        Tests that the root state cannot be assigned a parent
        """
        start = State(0, 0, None, 0)
        a = State(3, 0, None)
        a.reparent(start)
        with self.assertRaises(ValueError):
            start.reparent(a)

class TestEnvironment(unittest.TestCase):
    """
    Tests the shared environment, collision detection, boundary checking, obstacle clearance, and random sampling
    """

    def setUp(self):
        """
        Creates a 100 by 100 environment with a single obstacle
        """
        self.world = np.full((100, 100, 3), 255, dtype=np.uint8)
        # Add a single-pixel obstacle
        self.world[50, 51] = 0
        self.env = Environment(self.world, clearance=0)

    def test_state_collision(self):
        """
        Tests that free states are accepted and states that are inside obstacles are rejected.
        """
        self.assertTrue(self.env.state_is_free(State(20, 20, None)))
        self.assertFalse(self.env.state_is_free(State(51, 50, None)))

    def test_boundaries(self):
        """
        Tests that states outside the boundaries are rejected
        """
        self.assertFalse(self.env.state_is_free(State(-1, 20, None)))
        self.assertFalse(self.env.state_is_free(State(100, 20, None)))

    def test_free_path(self):
        """
        Tests that a path between two states is accepted when there are no obstacles between them
        """
        a = State(10, 20, None)
        b = State(90, 20, None)
        self.assertTrue(self.env.path_is_obstacle_free(a, b))

    def test_blocked_path(self):
        """
        Tests that a path between two states is rejected when there are obstacles between them
        """
        a = State(10, 50, None)
        b = State(90, 50, None)
        self.assertFalse(self.env.path_is_obstacle_free(a, b))

    def test_clearance(self):
        """
        Tests that states have a minimum clearance of 5 pixels from obstacles
        """
        env = Environment(self.world, clearance=5)
        # within 5 pixels of the obstacle
        self.assertFalse(env.state_is_free(State(51, 46, None)))
        #far enough away from the obstacle
        self.assertTrue(env.state_is_free(State(51, 44, None)))

    def test_collision_counter(self):
        """
        Tests that the collision counter is incremented every time we check for collisions
        """
        a = State(10, 20, None)
        b = State(90, 20, None)
        self.env.path_is_obstacle_free(a, b)
        self.env.path_is_obstacle_free(b, a)
        self.assertEqual(self.env.collision_checks, 2)

    def test_seeded_sampling(self):
        """
        Tests that two environments that have the same seed result in the same sequence of states
        """
        env1 = Environment(self.world, seed=42)
        env2 = Environment(self.world, seed=42)
        for _ in range(100):
            self.assertEqual(env1.sample_state(), env2.sample_state())

    def test_zero_length_edge(self):
        """
        Tests collision detection for edges of length zero (the two endpoints are the same).
        """
        free = State(20, 20, None)
        blocked = State(51, 50, None)
        self.assertTrue(self.env.path_is_obstacle_free(free, free))
        self.assertFalse(self.env.path_is_obstacle_free(blocked, blocked))

    def test_reverse_collision_check(self):
        """
        Tests collision detection in both directions of an edge.
        """
        a = State(10, 50, None)
        b = State(90, 50, None)

        # blocked path in both directions
        self.assertFalse(self.env.path_is_obstacle_free(a, b))
        self.assertFalse(self.env.path_is_obstacle_free(b, a))

        c = State(10, 20, None)
        d = State(90, 20, None)

        # free path in both directions
        self.assertTrue(self.env.path_is_obstacle_free(c, d))
        self.assertTrue(self.env.path_is_obstacle_free(d, c))

class TestInformedSampling(unittest.TestCase):
    """
    Tests the informed sampling method (used in Informed RRT*)
    """

    def setUp(self):
        """
        Creates an environment with no obstacles and just a starting state and destination state
        """
        world = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.planner = InformedRRTStarPlanner(world, seed=42)
        self.start = State(20, 30, None)
        self.goal = State(80, 70, None)

    def test_uniform_sampling(self):
        """
        Tests that when there is no solution, the planner returns a valid random sample
        """
        sample = self.planner.sample_informed(self.start, self.goal, float("inf"))
        self.assertIsNotNone(sample)
        self.assertTrue(self.planner.environment.is_within_bounds(sample))

    def test_informed_sampling(self):
        """
        Tests that all generated samples are within the bounds of the environment and inside the ellipse
        """
        # assume that a path with a cost of 90 has already been found
        best = 90

        # get 500 samples from the ellipse
        for _ in range(500):
            sample = self.planner.sample_informed(self.start, self.goal, best)
            self.assertIsNotNone(sample)

            # minimum possible cost of a path through this state
            cost = self.start.euclidean_distance(sample) + sample.euclidean_distance(self.goal)

            # for the state to be in the ellipse, the cost must be less than the best cost found so far
            self.assertLess(cost, best)
            self.assertTrue(self.planner.environment.is_within_bounds(sample))

    def test_minimum_cost(self):
        """
        Tests that informed sampling returns None when the theoretical minimum path cost has been reached
        """
        c_min = self.start.euclidean_distance(self.goal)
        sample = self.planner.sample_informed(self.start, self.goal, c_min)
        self.assertIsNone(sample)

class TestRRTStar(unittest.TestCase):
    """
    Tests parent selection and rewiring in RRT* and Informed RRT*.
    """

    def setUp(self):
        self.world = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.planners = [RRTStarPlanner, InformedRRTStarPlanner]

    def test_choose_parent(self):
        """
        Tests that the lowest-cost parent is selected instead of the nearest state
        """
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                nearest = State(60, 50, None, 50)
                cheaper = State(30, 40, None, 10)
                s_new = State(60, 40, None)
                nearby_states = [nearest, cheaper]
                parent = planner.choose_parent(s_new, nearest, nearby_states)
                self.assertIs(parent, cheaper)

    def test_blocked_parent_selection(self):
        """
        Tests that a cheaper parent is rejected if its connection to the new state is blocked
        """
        #  Puts an object between the cheaper parent and the new state
        self.world[40, 45] = 0
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                nearest = State(60, 50, None, 50)
                cheaper = State(30, 40, None, 10)
                s_new = State(60, 40, None)
                nearby_states = [nearest, cheaper]
                parent = planner.choose_parent(s_new, nearest, nearby_states)
                self.assertIs(parent, nearest)

    def test_blocked_rewiring(self):
        """
        Tests that an existing state is not rewired through an obstacle
        """
        # block the proposed new edge
        self.world[35, 70] = 0
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                start = State(10, 10, None, 0)
                a = State(10, 80, None)
                a.reparent(start)
                b = State(70, 60, None)
                b.reparent(a)
                s_new = State(70, 10, None)
                s_new.reparent(start)
                old_cost = b.cost

                # make sure the proposed connection is cheaper
                new_cost = s_new.cost + s_new.euclidean_distance(b)
                self.assertLess(new_cost, old_cost)
                planner.rewire(s_new, [b])

                # the original connection should be preserved
                self.assertIs(b.parent, a)
                self.assertEqual(b.cost, old_cost)
                self.assertIn(b, a.children)
                self.assertNotIn(b, s_new.children)

class TestPlanners(unittest.TestCase):
    """
    Tests the implementations of RRT, RRT*, and Informed RRT*
    """

    def setUp(self):
        """
        Creates a 100 by 100 environment with no obstacles
        """
        self.world = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.planners = [RRTPlanner, RRTStarPlanner, InformedRRTStarPlanner]

    def test_successful_planning(self):
        """
        Tests that all three planners can find a valid path from the starting state to the destination state.
        It also makes sure that the recorded path cost matches the actual length of the path.
        """
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                # run each planner using the same seed and parameters
                planner = Planner(self.world, seed=42)
                start = State(10, 10, None)
                goal = State(80, 80, None)
                path = planner.plan(start, goal, 500, 15, 20, visualize=False)

                # check that the planner actually reached the destination
                self.assertTrue(planner.metrics["success"])
                self.assertEqual(path[0], start)
                self.assertEqual(path[-1], goal)

                # calculate the actual length of the path
                path_length = 0
                for i in range(len(path) - 1):
                    path_length += path[i].euclidean_distance(path[i + 1])
                    # check that each edge in the path is obstacle-free
                    self.assertTrue(planner.environment.path_is_obstacle_free(path[i], path[i + 1]))
                # check that the recorded path length matches the actual length of the path
                self.assertTrue(isclose(path_length, planner.metrics["final_path_length"]))

    def test_failed_planning(self):
        """
        Test that the three planners correctly handle what happens when a path to the destination has not been found
        """
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                start = State(10, 10, None)
                goal = State(80, 80, None)
                # 0 steps to simulate a situation where the planner fails
                path = planner.plan(start, goal, 0, 15, 20, visualize=False)

                # the planner should only return the starting state
                self.assertEqual(path, [start])
                # metrics should be none cause no path was found
                self.assertFalse(planner.metrics["success"])
                self.assertIsNone(planner.metrics["final_path_length"])
                self.assertIsNone(planner.metrics["time_to_first_solution"])

    def test_direct_connection(self):
        """
        Tests that all three planners find direct paths without sampling 
        (the destination can be reached directly from the starting state)
        """
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                # distance between the starting state and destination is 5
                start = State(10, 10, None)
                goal = State(13, 14, None)
                # 0 steps since the destination can be reached directly from the starting state
                path = planner.plan(start, goal, 0, 15, 20, visualize=False)

                self.assertTrue(planner.metrics["success"])
                self.assertEqual(path, [start, goal])
                self.assertEqual(planner.metrics["final_path_length"], 5)

    def test_reproducibility(self):
        """
        Tests that the same seeds and parameters produce the same paths and costs
        """
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                # two different instances of the same planner with the same seed
                planner1 = Planner(self.world, seed=42)
                planner2 = Planner(self.world, seed=42)
                path1 = planner1.plan(State(10, 10, None), State(80, 80, None), 500, 15, 20, visualize=False)
                path2 = planner2.plan(State(10, 10, None), State(80, 80, None), 500, 15, 20, visualize=False)

                # both planners should have the same result
                self.assertTrue(planner1.metrics["success"])
                self.assertTrue(planner2.metrics["success"])
                self.assertEqual(path1, path2)
                self.assertEqual(planner1.metrics["final_path_length"], planner2.metrics["final_path_length"])

    def test_performance_metrics(self):
        """Tests that the three planners correctly record performance metrics on success"""
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                planner.plan(State(10, 10, None), State(80, 80, None), 500, 15, 20, visualize=False)
                metrics = planner.metrics

                self.assertTrue(metrics["success"])
                self.assertGreater(metrics["execution_time"], 0)

                # the time to find the first solution cannot exceed the total execution time
                self.assertLessEqual(metrics["time_to_first_solution"], metrics["execution_time"])

                # final path should be shorter than or equal to the initial path
                self.assertGreaterEqual(metrics["initial_path_length"], metrics["final_path_length"])

                # each recorded path length should have its corresponding node count and elapsed time
                self.assertGreater(metrics["collision_checks"], 0)
                self.assertGreater(metrics["total_nodes"], 1)
                self.assertEqual(len(planner.node_counts), len(planner.best_lens))
                self.assertEqual(len(planner.best_lens), len(planner.elapsed_times))

    def test_convergence(self):
        """Tests that the best path length never increases as the tree grows"""
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                planner.plan(State(10, 10, None), State(80, 80, None), 500, 15, 20, visualize=False)
                self.assertTrue(planner.metrics["success"])

                # the best path length should either decrease or remain the same throughout the planning process
                for i in range(len(planner.best_lens) - 1):
                    self.assertGreaterEqual(planner.best_lens[i], planner.best_lens[i + 1])

    def test_rrt_star_goal_improvement(self):
        """Tests that RRT* improves existing paths through rewiring without adding new goal candidates"""
        planner = RRTStarPlanner(self.world, seed=42)
        start = State(10, 10, None)
        goal = State(65, 40, None)
        samples = [State(10, 40, None), State(40, 40, None), State(60, 40, None), State(35, 15, None)]

        # replace random sampling with the predetermined sequence of states
        with patch.object(planner.environment, "sample_state", side_effect=samples):
            path = planner.plan(start, goal, 4, 30, 10, visualize=False)

        self.assertEqual(path[-1], goal)
        self.assertTrue(isclose(planner.best_lens[0], 85))
        self.assertTrue(isclose(planner.best_lens[-1], 2 * sqrt(650) + 25))

    def test_obstacle_avoidance(self):
        """
        Tests that the three planners can find a valid path around an obstacle
        """
        self.world[25:75, 45:55] = 0

        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                start = State(15, 50, None)
                goal = State(85, 50, None)
                samples = [State(15, 15, None), State(35, 15, None), State(65, 15, None), State(85, 15, None), State(85, 50, None)]

                # use the predetermined samples to navigate around the obstacle
                with patch.object(planner.environment, "sample_state", side_effect=samples):
                    path = planner.plan(start, goal, 5, 40, 10, visualize=False)

                self.assertTrue(planner.metrics["success"])
                self.assertEqual(path[0], start)
                self.assertEqual(path[-1], goal)

                # check that every edge is collision-free
                for i in range(len(path) - 1):
                    self.assertTrue(planner.environment.path_is_obstacle_free(path[i], path[i + 1]))

                # the path must be longer than the straight-line distance
                self.assertGreater(planner.metrics["final_path_length"], start.euclidean_distance(goal))

    def test_unreachable_destination(self):
        """
        Tests that the three planners lead to a failure when no path to the destination exists
        """
        # creates a wall that divides the environment
        self.world[:, 45:55] = 0

        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                start = State(15, 50, None)
                goal = State(85, 50, None)
                path = planner.plan(start, goal, 500, 15, 20, visualize=False)

                self.assertFalse(planner.metrics["success"])
                self.assertEqual(path, [start])
                self.assertEqual(goal.cost, float("inf"))
                self.assertIsNone(planner.metrics["final_path_length"])
                self.assertIsNone(planner.metrics["time_to_first_solution"])
                self.assertIsNone(planner.metrics["initial_path_length"])

    def test_invalid_start_or_destination(self):
        """
        Tests that the three planners reject starting or destination states that are not in free space
        """
        self.world[50, 50] = 0
        for Planner in self.planners:
            with self.subTest(planner=Planner.__name__):
                planner = Planner(self.world, seed=42)
                valid = State(10, 10, None)
                blocked = State(50, 50, None)
                outside = State(-1, 20, None)

                # starting state is inside an obstacle
                with self.assertRaises(AssertionError):
                    planner.plan(blocked, valid, 100, 15, 20, visualize=False)

                # destination state is inside an obstacle
                with self.assertRaises(AssertionError):
                    planner.plan(valid, blocked, 100, 15, 20, visualize=False)

                # starting state is outside the environment
                with self.assertRaises(AssertionError):
                    planner.plan(outside, valid, 100, 15, 20, visualize=False)

                # destination state is outside the environment
                with self.assertRaises(AssertionError):
                    planner.plan(valid, outside, 100, 15, 20,visualize=False)

if __name__ == "__main__":
    unittest.main()