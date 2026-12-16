import subprocess


def open_notepad() -> None:
    """Open Windows Notepad."""
    subprocess.Popen(["notepad.exe"])
