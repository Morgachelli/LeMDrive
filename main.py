import os
import sys

from ui.main_window import MainWindow


def main():
    use_mock = "--real" not in sys.argv
    if not use_mock and not os.path.exists("bin/llama-server.exe"):
        print("ERROR: bin/llama-server.exe not found. Place PrismML fork binary there.")
        sys.exit(1)
    app = MainWindow(use_mock=use_mock)
    app.mainloop()


if __name__ == "__main__":
    main()