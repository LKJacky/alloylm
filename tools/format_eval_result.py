import argparse
import json
import os

import numpy as np
import pandas as pd


def merge_key(name: str, depth: int) -> str:
    """The group a dataset belongs to: the first `depth` underscore-separated fields.

    `ruler_niah_single_1_131072` -> `ruler`, `longbench_v2_Single-Document QA` -> `longbench`.
    A name with fewer fields than `depth` stays whole.
    """
    return "_".join(name.split("_")[:depth])


def merge_items(items: dict[str, dict], depth: int = 1) -> dict[str, dict]:
    """Fold datasets sharing a prefix into one row.

    Every per-item average is weighted by the samples it covered: a 100-sample `locomo` must not
    weigh the same as a 7-sample ruler task, and an unweighted mean would let the small tasks
    decide the group score.
    """
    merged: dict[str, dict] = {}
    for name, item in items.items():
        key = merge_key(name, depth)
        n = item.get("result_num", 0)
        acc = merged.setdefault(
            key,
            {
                "dataset_name": key,
                "metric": 0.0,
                "num_overlong": 0,
                "mean_input_tokens": 0.0,
                "mean_output_tokens": 0.0,
                "mean_num_turns": 0.0,
                "origin_num": 0,
                "result_num": 0,
                "members": [],
            },
        )
        acc["members"].append(name)
        acc["metric"] += item.get("metric", 0.0) * n
        acc["num_overlong"] += item.get("num_overlong", 0)
        acc["mean_input_tokens"] += item.get("mean_input_tokens", 0) * n
        acc["mean_output_tokens"] += item.get("mean_output_tokens", 0) * n
        acc["mean_num_turns"] += item.get("mean_num_turns", 0) * n
        acc["origin_num"] += item.get("origin_num", 0)
        acc["result_num"] += n

    for acc in merged.values():
        n = acc["result_num"]
        if n:
            for field in ("metric", "mean_input_tokens", "mean_output_tokens", "mean_num_turns"):
                acc[field] /= n
        acc["mean_input_tokens"] = int(acc["mean_input_tokens"])
        acc["mean_output_tokens"] = int(acc["mean_output_tokens"])
        acc["mean_num_turns"] = round(acc["mean_num_turns"], 2)
        acc["members"] = ", ".join(acc["members"])
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=str)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument(
        "--merge-depth",
        type=int,
        default=1,
        help="merge datasets sharing the first N underscore-separated fields (1 = ruler_* -> ruler); 0 disables merging",
    )
    args = parser.parse_args()
    if args.merge_depth < 0:
        parser.error("--merge-depth must be >= 0")

    paths = []
    for root, dirs, files in os.walk(args.result):
        if "result.json" in files:
            paths.append(os.path.join(root, "result.json"))
    paths = sorted(paths)

    for path in paths:
        print(path)
        df = pd.DataFrame()
        with open(path) as f:
            data = json.load(f)
        data = {k: v for k, v in data.items() if k.startswith(args.prefix)}
        if args.merge_depth:
            data = merge_items(data, args.merge_depth)
            # `members` is there to say what went into each group; it does not belong in the table.
            print("  " + " | ".join(f"{key} <- {len(item['members'].split(', '))}" for key, item in data.items()))
            for item in data.values():
                item.pop("members", None)
        for item in data.values():
            if item["result_num"] > 0:
                item["overlong_ratio"] = item["num_overlong"] / item["result_num"]
            else:
                item["overlong_ratio"] = -1

        df = pd.concat([df, pd.DataFrame(data).T])

        total_samples = sum(item["result_num"] for item in data.values())
        df = pd.concat(
            [
                df,
                pd.DataFrame(
                    {
                        "summary": {
                            "metric": np.mean([item["metric"] for item in data.values()]),
                            "origin_num": sum(item["origin_num"] for item in data.values()),
                            "result_num": total_samples,
                            "num_overlong": sum(item["num_overlong"] for item in data.values()),
                            "mean_input_tokens": int(
                                sum([item["mean_input_tokens"] * item["result_num"] for item in data.values()])
                                / total_samples
                            ),
                            "mean_output_tokens": int(
                                sum([item["mean_output_tokens"] * item["result_num"] for item in data.values()])
                                / total_samples
                            ),
                            "overlong_ratio": sum([item["num_overlong"] for item in data.values()]) / total_samples,
                        },
                    }
                ).T,
            ]
        )
        df["metric"] = df["metric"].apply(lambda x: f"{x * 100:.2f}" if pd.notnull(x) else x)
        df["overlong_ratio"] = df["overlong_ratio"].apply(lambda x: f"{int(x * 100)}%" if pd.notnull(x) else x)
        df = df.transpose()
        print(df.to_markdown())


if __name__ == "__main__":
    main()
