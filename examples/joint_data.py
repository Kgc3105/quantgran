"""Create a deterministic evaluation bundle from three public, pinned parquet splits."""
import argparse
from hashlib import sha256
from pathlib import Path
import gzip
import json
import random

FILES = {
    "wiki": "3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925",
    "arc": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "boolq": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
}


def build(wiki, arc, boolq):
    import pyarrow.parquet as pq

    for name, path in (("wiki", wiki), ("arc", arc), ("boolq", boolq)):
        if sha256(path.read_bytes()).hexdigest() != FILES[name]:
            raise ValueError(f"Incorrect {name} split")
    data = dict(sources=FILES, wiki="\n\n".join(pq.read_table(wiki)["text"].to_pylist()))
    for name, path in (("arc", arc), ("boolq", boolq)):
        rows = list(enumerate(pq.read_table(path).to_pylist()))
        random.Random(1110).shuffle(rows)
        tasks = data[name] = []
        for index, item in rows:
            if name == "arc":
                labels, choices = item["choices"]["label"], item["choices"]["text"]
                if len(labels) != 4 or item["answerKey"] not in labels:
                    continue
                answer = labels.index(item["answerKey"])
                query = item["question"]
            else:
                choices, answer = ("Yes", "No"), int(not item["answer"])
                query = item["passage"] + "\nQuestion: " + item["question"] + "?"
            query += "".join(f"\n{letter}. {choice}" for letter, choice in zip("ABCD", choices))
            tasks.append(dict(index=index, query=query, answer=answer))
            if len(tasks) == 64:
                break
        if len(tasks) != 64:
            raise ValueError("Insufficient task samples")
    return gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*FILES, "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(build(args.wiki, args.arc, args.boolq))
