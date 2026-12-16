import subprocess
import sys


def main():
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ("airdesk", "--airdesk", "1"):
            subprocess.run([sys.executable, "airdesk.py"])
            return
        elif arg in ("holodesk", "--holodesk", "2"):
            subprocess.run([sys.executable, "holodesk.py"])
            return

    print("\n==========================================")
    print("   SPATIAL GESTURE ENGINE  //  LAUNCHER   ")
    print("==========================================")
    print("  [1] AirDesk   - Touchless OS Desktop Controller")
    print("  [2] HoloDesk  - 3D Spatial CAD & Shape Studio")
    print("  [Q] Quit")
    print("==========================================")

    choice = input("Select an application (1/2): ").strip().lower()
    if choice == "1":
        subprocess.run([sys.executable, "airdesk.py"])
    elif choice == "2":
        subprocess.run([sys.executable, "holodesk.py"])
    else:
        print("Exiting launcher.")


if __name__ == "__main__":
    main()