from setuptools import setup, find_packages

setup(
    name="norwell",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "openai",
        "pandas",
        "pypdf",
        "jupyter",
    ],
)