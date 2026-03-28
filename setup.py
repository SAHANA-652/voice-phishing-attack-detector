import subprocess
import sys
import os

def install_requirements():
    print("=" * 60)
    print("Installing Required Dependencies")
    print("=" * 60)
    
    requirements_file = 'requirements.txt'
    if not os.path.exists(requirements_file):
        print(f"Error: {requirements_file} not found!")
        return False
    
    try:
        print(f"\nInstalling packages from {requirements_file}...")
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-r', requirements_file],
            check=True,
            capture_output=True,
            text=True
        )
        print("\n" + "=" * 60)
        print("SUCCESS! All dependencies installed.")
        print("=" * 60)
        print("\nYou can now run the application:")
        print("  cd backend")
        print("  python app.py")
        return True
    except subprocess.CalledProcessError as e:
        print("\n" + "=" * 60)
        print("INSTALLATION ERROR")
        print("=" * 60)
        print(f"\nError output:\n{e.stderr}")
        print("\nTrying to install packages individually...")
        
        with open(requirements_file, 'r') as f:
            packages = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        
        failed = []
        for package in packages:
            try:
                print(f"Installing {package}...")
                subprocess.run([sys.executable, '-m', 'pip', 'install', package], check=True)
            except subprocess.CalledProcessError:
                failed.append(package)
                print(f"  Warning: Failed to install {package}")
        
        if failed:
            print("\n" + "=" * 60)
            print("Some packages failed to install:")
            print("=" * 60)
            for pkg in failed:
                print(f"  - {pkg}")
            print("\nYou may need to install these manually.")
            return False
        else:
            print("\n" + "=" * 60)
            print("SUCCESS! All dependencies installed.")
            print("=" * 60)
            return True

if __name__ == '__main__':
    install_requirements()


