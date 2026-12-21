from setuptools import setup

setup(
    name="robocup_grasp",
    version="0.1.0",
    description="Fixed-base JACO2 RGB-D tabletop manipulation",
    packages=["robocup_grasp"],
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=["numpy", "PyYAML"],
    entry_points={"console_scripts": ["robocup-grasp=robocup_grasp.cli:main"]},
)

