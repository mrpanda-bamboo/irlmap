"""Entry point for the PyInstaller build (irlmap.exe = `py -m irlmap`)."""
import multiprocessing

from irlmap.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()     # worker processes of irlmap.parallel start the exe itself
    main()
