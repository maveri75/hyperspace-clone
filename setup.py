from setuptools import setup, find_packages

setup(
    name="hyperspace-clone",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "libp2p>=0.2.7",
        "click>=8.1.0",
        "pydantic>=2.0.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "pytest-asyncio>=0.21.0"],
    },
    entry_points={
        "console_scripts": [
            "hyperspace=hyperspace.cli:main",
        ],
    },
)
