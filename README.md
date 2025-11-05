# mlp

# Project Setup Guide

Follow the steps below to correctly set up a virtual environment and install all Python dependencies required to run this project.

## 1. Clone the Repository
```bash
git clone https://github.com/guiklose/mlp.git
cd mlp
```

## 2. Create a Virtual Environment
Create a virtual environment inside the project folder:

### On macOS/Linux:
```bash
python3 -m venv venv
```

### On Windows:
```bash
python -m venv venv
```

## 3. Activate the Virtual Environment
Activate the environment before installing dependencies.

### On macOS/Linux:
```bash
source venv/bin/activate
```

### On Windows (Command Prompt):
```bash
venv\Scripts\activate
```

### On Windows (PowerShell):
```bash
venv\Scripts\Activate.ps1
```

## 4. Install Dependencies
With the virtual environment active, install all required dependencies:
```bash
pip install -r requirements.txt
```

## 5. Run the Project
Once everything is installed, you can run the project as described in its documentation (for example):
```bash
python mlp.py
```

## 6. Deactivate the Virtual Environment
When you’re done, deactivate the environment with:
```bash
deactivate
```