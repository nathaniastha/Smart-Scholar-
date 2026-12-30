"""
Smart Scholar AI - Full Stack Launcher Script
Launches both the Python FastAPI RAG Server and the Vite React Frontend.
"""

import subprocess
import sys
import time
import os

def main():
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    print("=" * 65)
    print(" [SMART SCHOLAR AI] - PYTHON RAG ACADEMIC PLATFORM LAUNCHER ")
    print("=" * 65)
    print("\n[1/2] Starting Python FastAPI Backend on http://localhost:8000 ...")
    
    # Launch Python FastAPI server in background
    py_proc = subprocess.Popen([sys.executable, "main.py"], cwd=os.getcwd())
    
    time.sleep(2)
    print("\n[2/2] Starting Vite Frontend Server on http://localhost:5173 ...")
    print("Press Ctrl+C to stop both servers.\n")
    
    try:
        # Launch npm run dev
        npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
        vite_proc = subprocess.Popen([npm_cmd, "run", "dev"], cwd=os.getcwd())
        vite_proc.wait()
    except KeyboardInterrupt:
        print("\nStopping servers...")
        py_proc.terminate()
        try:
            vite_proc.terminate()
        except Exception:
            pass
        print("Shutdown complete!")

if __name__ == "__main__":
    main()
