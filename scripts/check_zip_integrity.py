import zipfile
import sys
import os

def check_zip_file(zip_path):
    print(f"Checking: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            seen = set()
            for info in zf.infolist():
                if info.filename in seen:
                    print(f"ERROR: Overlapped entry (possible zip bomb): {info.filename}")
                else:
                    seen.add(info.filename)
            print(f"OK: {zip_path} - No overlapped entries detected.")
    except zipfile.BadZipFile as e:
        print(f"ERROR: BadZipFile - {e}")
    except Exception as e:
        print(f"ERROR: Other - {e}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python check_zip_integrity.py <path_to_zip_or_npz> [more files...]")
        return
    for path in sys.argv[1:]:
        if not os.path.isfile(path):
            print(f"Not a file: {path}")
            continue
        check_zip_file(path)

if __name__ == "__main__":
    main()
