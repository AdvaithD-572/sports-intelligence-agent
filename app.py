"""Small CLI companion for the SportScout PS-7 web demo."""

from __future__ import annotations

import argparse
import json

from sports_agent import SportsKnowledgeBase, run_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the local Sports Intelligence Agent")
    parser.add_argument("--query", required=True, help="Sports question to route and answer")
    parser.add_argument("--top-k", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--json", action="store_true", help="Print the complete public agent trace as JSON")
    args = parser.parse_args()

    result = run_agent(SportsKnowledgeBase(), args.query, args.top_k)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Route: {result['plan']['route']} ({result['plan']['router']})")
    print(f"Generation: {result['generation']}\n")
    print(result["answer"])
    if result["evidence"]:
        print("\nEvidence:")
        for record in result["evidence"]:
            print(f"- [{record['id']}] {record['citation']}")


if __name__ == "__main__":
    main()
