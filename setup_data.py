import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.database import main as setup_database
from src.core.rag import main as setup_rag

if __name__ == "__main__":
    print("-"*80)
    print("HEALTH COACH DATA SETUP")
    print("-"*80)

    print("\n Setting up database")
    print("-"*80)
    setup_database()

    print("\n Setting up vector store")
    print("-"*80)
    setup_rag()

    print("\n" + "-"*80)
    print("DATA SETUP COMPLETE")