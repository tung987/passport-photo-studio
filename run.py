"""
run.py — Launch the Passport Photo Studio server
"""

import argparse
import sys
import os

# Add project root to sys.path BEFORE anything else
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import uvicorn
from main import app

def main():
    parser = argparse.ArgumentParser(description="Passport Photo Studio Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════╗
║       Passport Photo Studio  —  Local AI         ║
╠══════════════════════════════════════════════════╣
║  Server  : http://{args.host}:{args.port}
║  Docs    : http://{args.host}:{args.port}/docs
║  Models  : BiRefNet-portrait + MediaPipe
║  Data    : processed entirely locally 🔒
╚══════════════════════════════════════════════════╝
""")

    uvicorn.run(
        app,                  # pass the app object directly, not a string
        host=args.host,
        port=args.port,
        reload=False,         # reload=True doesn't work with object reference
        log_level="info",
    )


if __name__ == "__main__":
    main()
