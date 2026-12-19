"""Small retrieval check: does the right policy file appear in the top results?"""
from rag_core import build_retriever

CASES = [
    ("How many days of annual leave do I get?", "leave_policy.md"),
    ("Can I carry over unused leave to next year?", "leave_policy.md"),
    ("How long is maternity leave?", "leave_policy.md"),
    ("Which days must I be in the office?", "remote_work_policy.md"),
    ("Do you pay for my home internet?", "remote_work_policy.md"),
    ("What is the daily meal limit on business trips?", "expense_policy.md"),
    ("How soon must I submit an expense claim?", "expense_policy.md"),
    ("How do I report harassment anonymously?", "code_of_conduct.md"),
    ("Who is my buddy in the first weeks?", "onboarding_guide.md"),
    ("How long is the probation period?", "onboarding_guide.md"),
]

if __name__ == "__main__":
    retriever = build_retriever()
    top1 = top3 = 0
    for question, expected in CASES:
        hits = [c.source for c, _ in retriever.search(question, k=3)]
        top1 += hits[0] == expected
        top3 += expected in hits
        print(f"{'OK ' if hits[0] == expected else 'MISS'} {question}  ->  {hits[0]}")
    n = len(CASES)
    print(f"\nTop-1 accuracy: {top1}/{n}   Top-3 accuracy: {top3}/{n}")
