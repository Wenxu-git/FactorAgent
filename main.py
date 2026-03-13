import sys
import argparse
import traceback
from src.orchestrator import Orchestrator

def main():
    parser = argparse.ArgumentParser(description="AI Alpha Factor Mining System")
    # parser.add_argument("--task", type=str, required=True, help="Description of the factor you want to mine")
    parser.add_argument("--task", type=str, default="挖掘一个低波动率因子", help="Description of the factor you want to mine")
    parser.add_argument("--config", type=str, default="config/settings.yaml", help="Path to config file")
    args = parser.parse_args()

    try:
        orchestrator = Orchestrator(config_path=args.config)
        result = orchestrator.run(args.task)
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    main()