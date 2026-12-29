"""Gymnasium environment for the deterministic 2-D driving game."""
import math
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from rl_sd_car.envs.car_game import game
from rl_sd_car.envs.car_game.track_geometry import TrackGeometry, wrap_angle
from rl_sd_car.envs.car_game.reward_system import transition_reward

# Steering sign matches the car: +1 left, -1 right. Full action product, not
# mutually exclusive acceleration OR steering; every action can turn and drive.
DISCRETE_ACTIONS = np.array(
    [(throttle, steer) for throttle in (-1., 0., 1.) for steer in (-1., 0., 1.)],
    dtype=np.float32,
)


class SdCarEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 10}
    PHYSICS_DT = 1.0 / 60.0
    SUBSTEPS = 6

    def __init__(self, render_mode=None, action_mode='discrete',
                 max_steps=1200, random_start=True):
        super().__init__()
        if render_mode not in (None, 'human', 'rgb_array'):
            raise ValueError(f'Unsupported render_mode: {render_mode}')
        if action_mode not in ('discrete','continuous'):
            raise ValueError(f'Unsupported action_mode: {action_mode}')
        self.render_mode = render_mode
        self.action_mode = action_mode
        self.max_steps = int(max_steps)
        self.random_start = bool(random_start)
        self.environment = game.create_game(render_mode=render_mode)
        self.environment.init_game()
        if render_mode == 'human':
            self.environment.fps = self.metadata['render_fps']
        self.track = TrackGeometry(self.environment.ppu)
        if not self.track.validate_mask(self.environment.road_mask, self.environment.ppu):
            raise ValueError('Known route does not match the drivable bitmap')
        self.action_space = (
            spaces.Discrete(len(DISCRETE_ACTIONS)) if action_mode == 'discrete'
            else spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
        )
        # Seven lidar rays, signed speed, steer and acceleration, lateral
        # error, heading sin/cos and 3 lookahead directions sin/cos.
        self.observation_space = spaces.Box(-1.,1.,shape=(19,),dtype=np.float32)
        self.step_count = 0
        self.progress_m = 0.0
        self.stall_steps = 0
        self._projection = None
        self._ended = False

    @property
    def car(self):
        return self.environment.car

    def _decode_action(self, action):
        if self.action_mode == 'discrete':
            if not self.action_space.contains(action):
                raise ValueError(f'Invalid discrete action: {action}')
            return DISCRETE_ACTIONS[int(action)]
        a = np.asarray(action,dtype=np.float32)
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError(f'Invalid continuous action: {action}')
        return np.clip(a,-1.,1.)

    def _observe(self):
        p = np.asarray(tuple(self.car.position), dtype=np.float64)
        heading = math.radians(self.car.angle)
        proj = self._projection
        error = wrap_angle(proj.heading - heading)
        rays = np.asarray(self.environment.sensor_distances(),dtype=np.float32)
        assert rays.shape == (7,), f'Unexpected lidar sensor shape {rays.shape}'
        values = [*rays, self.car.velocity.x/max(self.car.max_velocity,1e-6),
                  self.car.steering/max(self.car.max_steering,1e-6),
                  self.car.acceleration/max(self.car.max_acceleration,1e-6),
                  proj.lateral/2.,
                  math.sin(error),math.cos(error)]
        for lookahead in (2.,4.,6.):
            target, _ = self.track.point_at(proj.s + lookahead)
            delta = target - p
            a = wrap_angle(math.atan2(-delta[1],delta[0])-heading)
            values.extend((math.sin(a),math.cos(a)))
        result = np.clip(np.asarray(values,dtype=np.float32),-1.,1.)
        assert np.isfinite(result).all()
        return result

    def _info(self, reason='', collision=False, success=False, reward=None):
        info = {
            'progress_m': float(self.progress_m),
            'lap_fraction': float(np.clip(self.progress_m/self.track.length,0,1)),
            'success': bool(success),
            'collision': bool(collision),
            'termination_reason': reason,
            'episode_steps': self.step_count,
            'speed_mps': float(self.car.velocity.x),
            'lateral_m': float(self._projection.lateral),
            'route_s': float(self._projection.s),
            'is_success': bool(success),
        }
        if reward is not None:
            info['reward_components'] = reward.as_dict()
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        # Deterministic original start if specified; otherwise seeded track
        # positions with a small lateral/yaw perturbation and valid footprint.
        fixed_start = (options.get('fixed_start', False) or
                       (not self.random_start and 'start_s' not in options))
        if fixed_start:
            s = 0.0
        elif 'start_s' in options:
            s = float(options['start_s']) % self.track.length
        else:
            s = float(self.np_random.uniform(0., self.track.length))
        randomise = (self.random_start and not fixed_start
                     and options.get('jitter', True))
        centre, heading = self.track.point_at(s)
        if fixed_start:
            centre, heading = np.array([4.0,14.0]),math.pi/2
        offset = float(self.np_random.uniform(-.20,.20)) if randomise else 0.
        yaw = float(self.np_random.uniform(-.08,.08)) if randomise else 0.
        left = np.array([-math.sin(heading),-math.cos(heading)])
        speed = float(options.get('speed', self.np_random.uniform(2.,3.)
                                  if randomise else 0.))
        if not 0 <= speed <= self.car.max_velocity:
            raise ValueError('Reset speed outside forward speed limits')
        self.environment.reset_car(tuple(centre+offset*left), math.degrees(heading+yaw)%360.,speed)
        if not self.environment.is_on_track():
            self.environment.reset_car(tuple(centre), math.degrees(heading)%360.,speed)
            if not self.environment.is_on_track():
                raise RuntimeError(f'No valid spawn footprint at arc length {s:.2f}m')
        self._projection = self.track.project(tuple(self.car.position), s)
        self.step_count = 0
        self.progress_m = 0.
        self.stall_steps = 0
        self._ended = False
        return self._observe(), self._info()

    def step(self, action):
        if self._projection is None or self._ended:
            raise RuntimeError('Call reset() before step() or after a finished episode')
        throttle, steer = self._decode_action(action)
        self.step_count += 1
        collision = False
        # Every integration step is checked: no wall tunneling when multiple
        # physics updates share an agent action.
        for _ in range(self.SUBSTEPS):
            if not self.environment.advance(float(throttle),float(steer),
                                            self.PHYSICS_DT,allow_reverse=False):
                collision = True
                break
        new = self.track.project(tuple(self.car.position), self._projection.s)
        ds = self.track.signed_delta(new.s,self._projection.s)
        # A local arclength delta should be physically small per 100 ms.
        # Further guard against a discontinuity masquerading as progress.
        cap = max(.25, self.car.max_velocity*self.SUBSTEPS*self.PHYSICS_DT*1.6)
        ds = float(np.clip(ds,-cap,cap))
        self._projection = new
        self.progress_m += ds
        if abs(ds) < .015 and abs(self.car.velocity.x) < .25:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        stalled = self.step_count >= 30 and self.stall_steps >= 30
        success = not collision and self.progress_m >= self.track.length
        terminated = bool(collision or stalled or success)
        truncated = bool(not terminated and self.step_count >= self.max_steps)
        reason = ('collision' if collision else 'success' if success else
                  'stalled' if stalled else 'time_limit' if truncated else '')
        reward = transition_reward(ds,new.lateral,collision=collision,
                                   stalled=stalled,success=success)
        obs = self._observe()
        if self.render_mode == 'human':
            self.render()
            if self.environment.exit and not terminated:
                truncated, reason = True, 'window_closed'
        self._ended = bool(terminated or truncated)
        return (obs, float(reward.total), terminated,truncated,
                self._info(reason,collision,success,reward))

    def render(self):
        if self.render_mode is None:
            return None
        return self.environment.render(mode=self.render_mode)

    def close(self):
        self.environment.close()

    def on_manual_reset(self):
        """Compatibility entry point, a real Gymnasium reset."""
        return self.reset(options={'fixed_start':True})


def reference_action(env):
    """Pure-pursuit diagnostic controller, deliberately not an RL policy.

    Uses same known map as the observation. No expert transitions are added
    to the replay buffer by default; proves the route is physically solvable.
    """
    car, track, proj = env.car, env.track, env._projection
    pos = np.asarray(tuple(car.position),dtype=float)
    speed = max(0.,float(car.velocity.x))
    lookahead = 1.3 + .32*speed
    target, _ = track.point_at(proj.s+lookahead)
    rel = target-pos
    alpha = wrap_angle(math.atan2(-rel[1],rel[0])-math.radians(car.angle))
    wheelbase = float(getattr(car,'wheelbase',getattr(car,'length',1.6)))
    steer_angle = math.atan2(2*wheelbase*math.sin(alpha),max(.15,np.linalg.norm(rel)))
    steer = float(np.clip(math.degrees(steer_angle)/car.max_steering,-1.,1.))
    _, next_heading = track.point_at(proj.s+3.)
    bend = abs(wrap_angle(next_heading-proj.heading))
    target_speed = max(2.2, 4.2 - 2.5*bend - 1.1*abs(alpha))
    throttle = float(np.clip(.9*(target_speed-speed)+.15,-1.,1.))
    if env.action_mode == 'continuous':
        return np.asarray([throttle,steer],dtype=np.float32)
    return int(np.argmin(np.sum((DISCRETE_ACTIONS-[throttle,steer])**2,axis=1)))
