from setuptools import setup, find_packages

setup(
    name='torch_bfn',  # Replace with your package name
    version='0.0.1',  # Replace with your package version
    description='Torch implementation of Bayesian Flow Networks',  # Replace with a description
    author='Niclas Flehmig',  # Replace with your name
    packages=find_packages(include=['torch_bfn', 'torch_bfn.*']),  # Automatically find all packages
)