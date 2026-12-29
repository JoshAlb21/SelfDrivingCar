"""Regression tests for transition, Gymnasium and route contracts."""
import math
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from rl_sd_car.envs.sd_car_env import SdCarEnv, DISCRETE_ACTIONS, reference_action
from rl_sd_car.envs.car_game.reward_system import transition_reward


@pytest.mark.parametrize('action_mode', ['discrete','continuous'])
def test_gym_api_and_bounds(action_mode):
    e=SdCarEnv(action_mode=action_mode)
    try:
        check_env(e,skip_render_check=True)
        obs,info=e.reset(seed=1234)
        assert e.observation_space.contains(obs)
        assert obs.dtype == np.float32
        assert obs.shape == (19,)
        assert np.all((obs[:7]>=0)&(obs[:7]<=1))
        assert info['episode_steps']==0
    finally:
        e.close()


def test_combined_action_zero_based():
    e=SdCarEnv()
    try:
        assert len(DISCRETE_ACTIONS)==9
        assert np.all(e._decode_action(0)==[-1.,-1.])
        assert np.all(e._decode_action(8)==[1.,1.])
        assert len(np.unique(DISCRETE_ACTIONS,axis=0))==9
        assert np.all(e._decode_action(7)==[1.,0.])
        with pytest.raises(ValueError):
            e._decode_action(-1)
    finally:
        e.close()


@pytest.mark.parametrize('mode',['discrete','continuous'])
def test_seeded_headless_and_rendered_transitions_match(mode):
    a=SdCarEnv(action_mode=mode)
    b=SdCarEnv(action_mode=mode,render_mode='rgb_array')
    try:
        o1,i1=a.reset(seed=42)
        o2,i2=b.reset(seed=42)
        assert np.array_equal(o1,o2)
        assert i1==i2
        action=7 if mode=='discrete' else np.array([1.,0.],dtype=np.float32)
        pos0=tuple(a.car.position)
        for i in range(5):
            r1=a.step(action);r2=b.step(action)
            assert np.array_equal(r1[0],r2[0])
            assert r1[1:] == r2[1:]
            before = (tuple(b.car.position), b.car.angle,b.car.velocity.x,b.progress_m,b.step_count)
            rgb=b.render()
            after=(tuple(b.car.position), b.car.angle,b.car.velocity.x,b.progress_m,b.step_count)
            assert before==after
            assert rgb.shape==(920,1600,3) and rgb.dtype==np.uint8
            if r1[2] or r1[3]:break
        assert tuple(a.car.position)!=pos0
    finally:
        a.close(); b.close()


def test_time_limit_is_truncation_not_failure():
    e=SdCarEnv(max_steps=1,random_start=False)
    try:
        e.reset(seed=1)
        _,reward,terminated,truncated,info=e.step(7)
        assert not terminated and truncated
        assert info['termination_reason']=='time_limit'
        assert info['reward_components']['failure']==0
        with pytest.raises(RuntimeError):
            e.step(7)
    finally:
        e.close()


def test_collision_is_termination_not_truncation():
    e=SdCarEnv(random_start=False)
    try:
        e.reset(seed=1)
        # Put the entire footprint outside the road. No delayed failure.
        e.environment.reset_car((0,0),0,0.)
        _,reward,terminated,truncated,info=e.step(7)
        assert terminated and not truncated and info['collision']
        assert info['termination_reason']=='collision'
        assert reward < 0
    finally:
        e.close()


def test_wrong_way_costs_reward():
    e=SdCarEnv(action_mode='continuous',random_start=False)
    try:
        e.reset(seed=1)
        e.environment.reset_car((4.,14.),270.,2.)
        o,r,t,tr,info=e.step([1.,0.])
        assert info['progress_m']<0
        assert r<0
        assert not info['success']
    finally:
        e.close()


def test_standing_still_terminates_without_reward_hack():
    e=SdCarEnv(random_start=False)
    try:
        e.reset()
        total=0.
        for _ in range(35):
            _,reward,t,tr,info=e.step(4)
            total+=reward
            if t or tr:break
        assert t and not tr
        assert info['termination_reason']=='stalled'
        assert info['progress_m']==0.
        assert total<0.
    finally:
        e.close()


def test_reward_wrap_and_seeded_reset():
    e=SdCarEnv()
    try:
        e.reset(seed=7)
        a=tuple(e.car.position)
        e.reset(seed=7)
        assert tuple(e.car.position)==a
        e.reset(seed=8)
        assert tuple(e.car.position)!=a
        assert math.isclose(e.track.signed_delta(.1,e.track.length-.1),.2)
        assert math.isclose(e.track.signed_delta(e.track.length-.1,.1),-.2)
        assert transition_reward(-.5,0).total<0.
        assert transition_reward(0,0).total<0.
        assert transition_reward(.5,0).total>0.
    finally:
        e.close()


@pytest.mark.parametrize('mode',['continuous','discrete'])
@pytest.mark.parametrize('seed',[0,1,2])
def test_known_map_diagnostic_controller_solves_track(mode,seed):
    e=SdCarEnv(action_mode=mode)
    try:
        e.reset(seed=seed)
        for _ in range(e.max_steps):
            _,r,t,tr,info=e.step(reference_action(e))
            if t or tr:break
        assert t and not tr and info['success'] and not info['collision']
        assert info['progress_m']>=e.track.length
    finally:
        e.close()
