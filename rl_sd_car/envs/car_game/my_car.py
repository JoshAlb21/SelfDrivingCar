"""Deterministic, longitudinal kinematic bicycle vehicle for the 2-D game.

Positions, wheelbase and body dimensions are metres, speed is m/s,
acceleration m/s², and angle/steering degrees counter-clockwise. Screen Y
points down; positive heading/steering turns a forward-moving car left.
"""
from math import cos, sin, tan, radians, degrees, copysign
from pygame.math import Vector2
import numpy as np


def move_towards(value: float, target: float, limit: float) -> float:
    return value + max(-limit, min(limit, target - value))


class Car:
    def __init__(
        self, car_image, x, y, angle=90.0, length=1.6,
        max_steering=32.0, max_acceleration=4.5, ppu=40,
        max_velocity=11.0, steering_rate=120.0, brake_deceleration=8.0,
        coast_deceleration=1.2, acceleration_rate=18.0, reverse_velocity=3.0,
    ):
        self.car_image = car_image
        self.ppu = float(ppu)
        self.length = float(length)  # wheelbase, not sprite length
        self.wheelbase = self.length
        self.body_length = car_image.get_width() / self.ppu
        self.body_width = car_image.get_height() / self.ppu
        self.max_steering = float(max_steering)
        self.max_acceleration = float(max_acceleration)
        self.max_velocity = float(max_velocity)
        self.reverse_velocity = float(reverse_velocity)
        self.steering_rate = float(steering_rate)
        self.brake_deceleration = float(brake_deceleration)
        self.coast_deceleration = float(coast_deceleration)
        self.acceleration_rate = float(acceleration_rate)
        self.reset_point = (float(x), float(y))
        self.start_angle = float(angle)
        self.reset(self.reset_point, self.start_angle)

    def reset(self, position, angle, speed=0.0):
        self.position = Vector2(position)
        self.angle = float(angle) % 360.0
        self.velocity = Vector2(
            max(-self.reverse_velocity, min(self.max_velocity, float(speed))), 0.0
        )  # signed speed in body frame
        self.acceleration = 0.0
        self.steering = 0.0
        self.on_track = True

    def advance(self, throttle: float, steer: float, dt: float,
                allow_reverse: bool = False, brake: bool = False):
        """Advance exactly dt seconds, with signed throttle and steering.

        Negative throttle means brake while moving forwards. Manual mode
        may reverse after stopping; RL mode cannot reverse. Space always
        brakes opposite to motion. Zero throttle coasts to a true stop.
        """
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite([throttle, steer]).all():
            raise ValueError("controls must be finite")
        throttle = float(np.clip(throttle, -1.0, 1.0))
        steer = float(np.clip(steer, -1.0, 1.0))
        v0 = float(self.velocity.x)
        old_steering = self.steering
        self.steering = move_towards(
            self.steering, steer * self.max_steering, self.steering_rate * dt
        )

        stopping = brake or throttle == 0.0 or throttle * v0 < 0.0
        if brake:
            desired_a = -copysign(self.brake_deceleration, v0) if v0 else 0.0
        elif throttle == 0.0:
            desired_a = -copysign(self.coast_deceleration, v0) if v0 else 0.0
        elif throttle * v0 < 0.0:
            desired_a = copysign(abs(throttle) * self.brake_deceleration, throttle)
        elif throttle < 0.0 and not allow_reverse:
            desired_a = 0.0
            stopping = True
        else:
            desired_a = throttle * self.max_acceleration
        # Apply brakes promptly; ramp positive/negative drive acceleration
        # to avoid instantaneous acceleration changes when a key is pressed.
        if stopping:
            self.acceleration = desired_a
        else:
            self.acceleration = move_towards(self.acceleration, desired_a,
                                             self.acceleration_rate * dt)
        lower = -self.reverse_velocity if allow_reverse else 0.0
        v1 = max(lower, min(self.max_velocity, v0 + self.acceleration * dt))
        if stopping and (v0 == 0.0 or v1 * v0 <= 0.0):
            v1 = 0.0
            self.acceleration = 0.0
        if v1 == lower and self.acceleration < 0.0 or v1 == self.max_velocity and self.acceleration > 0.0:
            self.acceleration = 0.0

        # Integrate at the midpoint speed and yaw; bicycle curvature = tan(delta)/L.
        vm = 0.5 * (v0 + v1)
        delta = radians(0.5 * (old_steering + self.steering))
        yaw = radians(self.angle)
        yaw_change = vm * tan(delta) / self.wheelbase * dt
        yaw_mid = yaw + yaw_change / 2.0
        self.position.x += vm * cos(yaw_mid) * dt
        self.position.y -= vm * sin(yaw_mid) * dt
        self.angle = (self.angle + degrees(yaw_change)) % 360.0
        self.velocity.update(v1, 0.0)
