from setuptools import setup, find_packages

setup(
    name="sign_language_detection",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "ultralytics>=8.1.0",
        "roboflow>=1.1.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.28.0",
        "python-multipart>=0.0.9",
        "opencv-python>=4.9.0",
        "pillow>=10.2.0",
        "pyyaml>=6.0.1",
        "pydantic>=2.6.0",
    ],
    entry_points={
        "console_scripts": [
            "sign-language=run:main",
        ],
    },
)
