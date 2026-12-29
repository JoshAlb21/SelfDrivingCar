from setuptools import find_packages, setup

setup(
    name="rl_sd_car",
    version="1.0.0",
    description="Deterministic 2D self-driving car simulator and RL benchmarks",
    packages=find_packages(),
    package_data={"rl_sd_car.envs.car_game": ["config.json", "img/*.png"]},
    python_requires=">=3.10",
    install_requires=["gymnasium>=1.2,<1.3", "numpy>=1.24", "pygame>=2.6,<2.7", "scipy>=1.10"],
    extras_require={"rl": ["stable-baselines3==2.7.1", "sb3-contrib==2.7.1", "torch>=2.3"],
                    "test": ["pytest>=8"]},
)
