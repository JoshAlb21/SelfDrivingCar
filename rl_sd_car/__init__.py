"""SelfDrivingCar Gymnasium registration."""
from gymnasium.envs.registration import register, registry

if "sd-v1" not in registry:
    register(id="sd-v1", entry_point="rl_sd_car.envs:SdCarEnv")
