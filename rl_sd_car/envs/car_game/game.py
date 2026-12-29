"""Headless-capable deterministic simulation and independent Pygame renderer."""
import json
from pathlib import Path
from math import cos, sin, radians
import numpy as np
import pygame

from .my_car import Car
from .background import Background
from .drive_events import keyboard_controls

# Seven left-to-right rays in the car frame, ray lengths in map pixels.
SENSOR_ANGLES = np.deg2rad(np.array([90., 60., 30., 0., -30., -60., -90.]))
SENSOR_LENGTH_PIXELS = 300.0
SENSOR_STEP_PIXELS = 2.0
RAY_RANGE = np.linspace(0.0, SENSOR_LENGTH_PIXELS,
                        int(SENSOR_LENGTH_PIXELS / SENSOR_STEP_PIXELS) + 1)
PHYSICS_DT = 1.0 / 60.0


class Game:
    def __init__(self, height=920, width=1600, fps=60, ppu=40,
                 input_human=False, render_mode=None, car_config=None):
        self.width = int(width)
        self.height = int(height)
        self.ppu = float(ppu)
        self.ticks = int(fps)
        self.fps = int(fps)
        self.physics_dt = PHYSICS_DT
        self.input_human = input_human
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.exit = False
        path = Path(__file__).parent / "img"
        self.BackGround = Background(str(path / "background.png"), [0, 0])
        self.road_mask = self.BackGround.road_mask
        if self.road_mask.shape != (self.height, self.width):
            raise ValueError("configured dimensions do not match track bitmap")
        sprite = pygame.image.load(str(path / "car_small.png"))
        config = dict(car_config or {})
        self.car = Car(sprite, x=4.0, y=14.0, angle=90., ppu=self.ppu, **config)
        # Sample the original car rectangle at <= 4px intervals, including
        # corners, leading/trailing edges and entire interior.
        length_px = self.car.body_length * self.ppu
        width_px = self.car.body_width * self.ppu
        x = np.linspace(-length_px/2, length_px/2, int(np.ceil(length_px/4))+1)
        y = np.linspace(-width_px/2, width_px/2, int(np.ceil(width_px/4))+1)
        gx, gy = np.meshgrid(x, y)
        self._foot_x, self._foot_y = gx.ravel(), gy.ravel()
        self.car.on_track = self.is_on_track()

    def init_game(self):
        """Retained for callers of the old API; initialization is idempotent."""
        return self

    def reset_car(self, position, angle, speed=0.0):
        self.car.reset(position, angle, speed)
        self.car.on_track = self.is_on_track()
        self.exit = False

    def is_on_track(self) -> bool:
        theta = radians(self.car.angle)
        c, s = cos(theta), sin(theta)
        px, py = self.car.position * self.ppu
        # Local longitudinal/right coordinates rotated into screen space.
        x = px + self._foot_x*c + self._foot_y*s
        y = py - self._foot_x*s + self._foot_y*c
        return bool(self.BackGround.are_road(x, y).all())

    def sensor_distances(self):
        """Fractions of sensor range, 0 at wall, 1 for no hit.

        Evaluated against the *current* pose. Out of bounds counts as road
        boundary. Whole-RGB comparisons are cached in the road mask.
        """
        theta = radians(self.car.angle) + SENSOR_ANGLES
        px, py = self.car.position*self.ppu
        x = px + np.cos(theta)[:, None] * RAY_RANGE[None, :]
        y = py - np.sin(theta)[:, None] * RAY_RANGE[None, :]
        hits = ~self.BackGround.are_road(x, y)
        first = np.argmax(hits, axis=1)
        fraction = np.where(hits.any(axis=1), RAY_RANGE[first] / SENSOR_LENGTH_PIXELS, 1.0)
        return fraction.astype(np.float32)

    def advance(self, throttle: float, steer: float, dt=PHYSICS_DT,
                allow_reverse=False, brake=False) -> bool:
        """One fixed simulation increment. Rendering never calls this."""
        self.car.advance(throttle, steer, dt, allow_reverse=allow_reverse, brake=brake)
        self.car.on_track = self.is_on_track()
        return self.car.on_track

    def render(self, mode=None):
        """Render current state only (no clock-dependent physics updates)."""
        mode = mode or self.render_mode
        if mode is None:
            return None
        if mode not in ("human", "rgb_array"):
            raise ValueError(f"Unknown render mode {mode!r}")
        canvas = pygame.Surface((self.width, self.height))
        canvas.blit(self.BackGround.image, (0, 0))
        p = self.car.position * self.ppu
        angles = radians(self.car.angle) + SENSOR_ANGLES
        dist = self.sensor_distances() * SENSOR_LENGTH_PIXELS
        for a, distance in zip(angles, dist):
            end = (float(p.x + cos(a)*distance), float(p.y - sin(a)*distance))
            pygame.draw.line(canvas, (32, 180, 95), p, end, 2)
        sprite = pygame.transform.rotate(self.car.car_image, self.car.angle)
        canvas.blit(sprite, sprite.get_rect(center=(round(p.x), round(p.y))))
        if mode == "rgb_array":
            return pygame.surfarray.array3d(canvas).transpose(1, 0, 2).copy()
        if self.screen is None:
            pygame.display.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("SelfDrivingCar — arrows, space to brake, backspace to reset")
            self.clock = pygame.time.Clock()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.exit = True
        self.screen.blit(canvas, (0, 0))
        pygame.display.flip()
        self.clock.tick(self.fps)
        return None

    def key_arrow_handler(self, pressed, dt=PHYSICS_DT):
        throttle, steer, brake, reset = keyboard_controls(pressed)
        if reset:
            self.reset_car(self.car.reset_point, self.car.start_angle)
        else:
            # Manual play stops at the wall instead of clamping the car
            # centre to screen bounds or teleporting through the grass.
            # Retain steering angle and let the driver steer/reverse away.
            previous_pos = self.car.position.copy()
            previous_angle = self.car.angle
            was_on_track = self.is_on_track()
            on_track = self.advance(throttle, steer, dt, allow_reverse=True, brake=brake)
            if was_on_track and not on_track:
                self.car.position = previous_pos
                self.car.angle = previous_angle
                self.car.velocity.update(0.0, 0.0)
                self.car.acceleration = 0.0
                self.car.on_track = True

    def run_game_loop(self):
        """Human keyboard play at a fixed 60 Hz simulation rate.

        Use a real-time accumulator; delayed drawing does not change the
        integration timestep. Clamp long stalls to avoid runaway catchup.
        """
        import time
        self.input_human = True
        self.render("human")
        last = time.perf_counter()
        accumulator = 0.0
        try:
            while not self.exit:
                now = time.perf_counter()
                accumulator += min(0.25, now - last)
                last = now
                pressed = pygame.key.get_pressed()
                while accumulator >= self.physics_dt:
                    self.key_arrow_handler(pressed, self.physics_dt)
                    accumulator -= self.physics_dt
                self.render("human")
        finally:
            self.close()

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            self.screen = None
        self.clock = None


def create_game(render_mode=None) -> Game:
    with (Path(__file__).parent / "config.json").open() as f:
        config = json.load(f)
    settings = config["game"]
    return Game(height=settings["screen_height"],
                width=settings.get("screen_width", settings.get("screen_widht")),
                fps=settings["fps"], ppu=settings["ppu"],
                input_human=config.get("rl_config", {}).get("human_input", False),
                render_mode=render_mode, car_config=config.get("car"))


if __name__ == "__main__":
    create_game(render_mode="human").run_game_loop()
