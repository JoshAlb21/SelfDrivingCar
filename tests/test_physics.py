"""Physics regression tests (no GUI or RL model required).

Run: python -m unittest discover -s tests -p test_physics.py -v
"""
import unittest
from collections import defaultdict
from math import tan, radians, degrees
import numpy as np
import pygame
from rl_sd_car.envs.car_game.game import create_game, PHYSICS_DT
from rl_sd_car.envs.car_game.drive_events import keyboard_controls


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = create_game()

    @classmethod
    def tearDownClass(cls):
        cls.game.close()

    def setUp(self):
        self.game.reset_car((4.0, 14.0), 90.0)

    def test_headless_creation(self):
        self.assertIsNone(self.game.screen)
        self.assertEqual(self.game.road_mask.shape, (920, 1600))
        self.assertTrue(self.game.is_on_track())

    def test_stationary_and_no_forced_motion(self):
        initial = self.game.car.position.copy()
        for _ in range(120):
            self.game.advance(0., 1.)
        self.assertEqual(self.game.car.velocity.x, 0)
        self.assertEqual(self.game.car.position, initial)
        self.assertEqual(self.game.car.angle, 90)

    def test_acceleration_brake_and_sign(self):
        c = self.game.car
        self.game.advance(1., 0.)
        self.assertGreater(c.velocity.x, 0.0)
        self.assertLess(c.acceleration, c.max_acceleration)
        for _ in range(180):
            c.advance(1., 0., PHYSICS_DT)
        self.assertGreater(c.velocity.x, 0)
        self.assertLessEqual(c.velocity.x, c.max_velocity)
        for _ in range(180):
            c.advance(-1., 0., PHYSICS_DT)
        self.assertEqual(c.velocity.x, 0)
        for _ in range(120):
            c.advance(-1., 0., PHYSICS_DT, allow_reverse=True)
        self.assertLess(c.velocity.x, 0)
        self.assertGreaterEqual(c.velocity.x, -c.reverse_velocity)
        for _ in range(120):
            c.advance(0., 0., PHYSICS_DT, allow_reverse=True, brake=True)
        self.assertEqual(c.velocity.x, 0)

    def test_coasting_reaches_zero(self):
        self.game.reset_car((4., 14.), 90., speed=1.)
        for _ in range(90):
            self.game.advance(0., 0.)
        self.assertEqual(self.game.car.velocity.x, 0.)
        self.assertEqual(self.game.car.acceleration, 0.)
        self.assertLess(self.game.car.position.y, 14.)
        self.assertGreater(self.game.car.position.y, 13.)

    def test_left_turn_and_return_to_center(self):
        self.game.reset_car((4., 14.), 90., speed=3.)
        c = self.game.car
        self.game.advance(.3, 1.)
        first = c.steering
        self.assertGreater(first, 0)
        self.assertLess(first, c.max_steering)
        self.assertGreater(c.angle, 90.)
        for _ in range(10):
            c.advance(.3, 1., PHYSICS_DT)
        self.assertGreater(c.steering, first)
        before = c.steering
        c.advance(.3, 0., PHYSICS_DT)
        self.assertGreater(c.steering, 0)
        self.assertLess(c.steering, before)
        for _ in range(30):
            c.advance(.3, 0., PHYSICS_DT)
        self.assertAlmostEqual(c.steering, 0.)

    def test_kinematic_bicycle_yaw_matches_tangent_model(self):
        self.game.reset_car((4., 14.), 0., speed=4.)
        c = self.game.car
        c.steering = c.max_steering
        c.acceleration = c.max_acceleration
        v0 = c.velocity.x
        c.advance(1., 1., PHYSICS_DT)
        avg = (v0+c.velocity.x)/2
        expected = degrees(avg*tan(radians(c.max_steering))/c.wheelbase*PHYSICS_DT)
        self.assertAlmostEqual(c.angle, expected, places=10)
        self.assertGreater(c.position.x, 4.)
        self.assertLess(c.position.y, 14.)

    def test_fixed_step_repeatability(self):
        def rollout():
            self.game.reset_car((4., 14.), 90., speed=2.)
            for i in range(40):
                self.game.advance(.8, .2 if i < 20 else -.5)
            c = self.game.car
            return np.array([c.position.x, c.position.y, c.angle,
                             c.velocity.x, c.steering, c.acceleration])
        np.testing.assert_array_equal(rollout(), rollout())

    def test_reset_clears_dynamics_and_sensors(self):
        for _ in range(30):
            self.game.advance(1., 1.)
        self.game.reset_car((4., 14.), 90., speed=2.)
        c = self.game.car
        self.assertEqual(c.velocity.x, 2.)
        self.assertEqual(c.steering, 0.)
        self.assertEqual(c.acceleration, 0.)
        distances = self.game.sensor_distances()
        self.assertEqual(distances.shape, (7,))
        self.assertTrue(np.all((distances >= 0) & (distances <= 1)))
        self.assertTrue(np.all(np.isfinite(distances)))
        self.assertEqual(distances.dtype, np.float32)

    def test_sensor_no_hit_and_outside(self):
        mask = self.game.road_mask
        original = mask.copy()
        try:
            mask[:] = True
            self.game.reset_car((20., 11.), 0.)
            np.testing.assert_array_equal(self.game.sensor_distances(), np.ones(7))
            self.game.reset_car((-1., 11.), 180.)
            np.testing.assert_array_equal(self.game.sensor_distances(), np.zeros(7))
        finally:
            mask[:] = original

    def test_footprint_not_center_only(self):
        mask = self.game.road_mask
        original = mask.copy()
        try:
            mask[:] = False
            # Pixel-centered white island, narrower than the 80x42 sprite.
            mask[415:465, 775:825] = True
            self.game.reset_car((20., 11.), 0.)
            self.assertTrue(mask[440,800])
            self.assertFalse(self.game.is_on_track())
            mask[390:490, 750:850] = True
            self.assertTrue(self.game.is_on_track())
            self.game.reset_car((20., 11.), 90.)
            self.assertTrue(self.game.is_on_track())
        finally:
            mask[:] = original

    def test_render_does_not_step(self):
        def snapshot():
            c = self.game.car
            return (c.position.x, c.position.y, c.velocity.x, c.angle,
                    c.steering, c.acceleration, *self.game.sensor_distances())
        before = snapshot()
        self.assertIsNone(self.game.render())
        frame = self.game.render("rgb_array")
        self.assertEqual(frame.shape, (920,1600,3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(snapshot(), before)
        self.assertIsNone(self.game.screen)

    def test_keyboard_combined_and_manual_reset(self):
        pressed = defaultdict(bool, {pygame.K_UP: True, pygame.K_LEFT: True})
        self.assertEqual(keyboard_controls(pressed), (1., 1., False, False))
        for _ in range(20):
            self.game.key_arrow_handler(pressed)
        self.assertGreater(self.game.car.velocity.x, 0)
        self.assertGreater(self.game.car.steering, 0)
        self.game.key_arrow_handler(defaultdict(bool, {pygame.K_BACKSPACE: True}))
        self.assertEqual(self.game.car.velocity.x, 0)
        self.assertEqual(self.game.car.steering, 0)
        self.assertEqual(self.game.car.position.x, 4)

    def test_manual_wall_contact_stops_at_last_valid_pose(self):
        # Head east towards the right boundary of the left straight.
        self.game.reset_car((3.,14.), 0., speed=5.)
        self.assertTrue(self.game.is_on_track())
        pressed = defaultdict(bool, {pygame.K_UP: True})
        for _ in range(90):
            self.game.key_arrow_handler(pressed)
        self.assertTrue(self.game.is_on_track())
        self.assertEqual(self.game.car.velocity.x, 0.)
        x = self.game.car.position.x
        reverse = defaultdict(bool, {pygame.K_DOWN: True})
        for _ in range(30):
            self.game.key_arrow_handler(reverse)
        self.assertLess(self.game.car.position.x, x)
        self.assertTrue(self.game.is_on_track())

    def test_invalid_controls_rejected(self):
        with self.assertRaises(ValueError):
            self.game.advance(float("nan"), 0.)
        with self.assertRaises(ValueError):
            self.game.advance(1., 0., 0.)


if __name__ == "__main__":
    unittest.main()
