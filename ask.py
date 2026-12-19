"""Command-line interface: python ask.py "How many days of annual leave do I get?" """
import sys

from rag_core import answer_question, build_retriever


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question"')
        return 1
    result = answer_question(" ".join(sys.argv[1:]), build_retriever())
    print(f"\nAnswer ({result['mode']}):\n{result['answer']}\n")
    for s in result["sources"]:
        print(f"  source: {s['source']}  (score {s['score']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
