# Walkthrough: Debug Configuration for GenSIE with uv

I have implemented a new debug configuration in VS Code that allows you to debug the GenSIE application using the `uv` environment.

## Changes Made

### VS Code Configuration
- **File**: [.vscode/launch.json](file:///e:/PROJECTS/Challenges_GenSIE/source/GenSIE2026-YiDiArCaDe/.vscode/launch.json)
- **New Configuration**: `Python: gensie serve (uv)`
- **Functionality**:
    - Points to the Python interpreter in `.venv/Scripts/python.exe`.
    - Runs the `gensie.cli` module.
    - Sets `PYTHONPATH` to include the `src` directory.
    - Loads environment variables from the `.env` file.
    - Uses the integrated terminal for output and interaction.

## How to use
1. Open the **Run and Debug** view in VS Code (Ctrl+Shift+D).
2. Select **Python: gensie serve (uv)** from the configurations menu.
3. Press **F5** to start debugging.

The server will start on port 8000, and you can set breakpoints in your code to inspect the execution flow.
