import os
from app.server import app

if __name__ == "__main__":
    # Force Python to look inside your virtual environment for FFmpeg tools
    venv_bin_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".venv", "Scripts"))
    os.environ["PATH"] += os.pathsep + venv_bin_path
    
    print("=" * 55)
    print("  AI Meeting Summarisation System")
    print("  Open this in your browser:")
    print("  http://127.0.0.1:8085")
    print("=" * 55)
    
    app.run(debug=False, host="127.0.0.1", port=8085)