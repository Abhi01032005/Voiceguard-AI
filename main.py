import sys

from PySide6.QtWidgets import QApplication


def main():

    app = QApplication(sys.argv)

    print("================================")
    print("       VOICEGUARD AI")
    print("================================")

    print("VoiceGuard AI backend started successfully.")

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
    