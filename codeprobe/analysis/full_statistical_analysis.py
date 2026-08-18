"""Statistical comparison of CodeProbe Zero-shot and RAG results."""

from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, kruskal


RESULTS = Path("results")


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["passed_numeric"] = (
        df["passed"]
        .astype(str)
        .str.lower()
        .map({"true": 1, "false": 0})
    )

    return df


def compare(name: str, zero_shot: pd.DataFrame, rag: pd.DataFrame) -> None:
    zero_shot = prepare(zero_shot)
    rag = prepare(rag)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Zero-shot: {len(zero_shot)} samples")
    print(f"RAG:       {len(rag)} samples")

    z_pass = int(zero_shot["passed_numeric"].sum())
    r_pass = int(rag["passed_numeric"].sum())

    print("\nCorrectness")
    print("-" * 60)
    print(
        f"Zero-shot: {z_pass}/{len(zero_shot)} "
        f"({z_pass / len(zero_shot):.2%})"
    )
    print(
        f"RAG:       {r_pass}/{len(rag)} "
        f"({r_pass / len(rag):.2%})"
    )

    # Kruskal-Wallis
    print("\nKruskal-Wallis")
    print("-" * 60)

    zero_values = zero_shot["passed_numeric"]
    rag_values = rag["passed_numeric"]

    if zero_values.nunique() == 1 and rag_values.nunique() == 1:
        if zero_values.iloc[0] == rag_values.iloc[0]:
            print("Both strategies produced identical correctness results.")
            print("Kruskal-Wallis test: not applicable because all observations are identical.")
        else:
            statistic, p_value = kruskal(zero_values, rag_values)
            print(f"Statistic: {statistic:.6f}")
            print(f"p-value:   {p_value:.6f}")
    else:
        statistic, p_value = kruskal(zero_values, rag_values)

        print(f"Statistic: {statistic:.6f}")
        print(f"p-value:   {p_value:.6f}")

        if p_value < 0.05:
            print("Result: statistically significant difference.")
        else:
            print("Result: no statistically significant difference.")

    # Chi-square
    print("\nChi-square")
    print("-" * 60)

    table = pd.crosstab(
        pd.Series(
            ["Zero-shot"] * len(zero_shot)
            + ["RAG"] * len(rag)
        ),
        pd.concat(
            [
                zero_shot["passed_numeric"],
                rag["passed_numeric"],
            ],
            ignore_index=True,
        ),
    )

    print(table)

    chi2, chi_p, dof, _ = chi2_contingency(table)

    print(f"Chi-square statistic: {chi2:.6f}")
    print(f"p-value:              {chi_p:.6f}")
    print(f"Degrees of freedom:   {dof}")

    if chi_p < 0.05:
        print("Result: statistically significant difference.")
    else:
        print("Result: no statistically significant difference.")

    # Security
    print("\nSecurity")
    print("-" * 60)

    z_security = zero_shot["security_warnings"].astype(float).sum()
    r_security = rag["security_warnings"].astype(float).sum()

    print(f"Zero-shot warnings: {z_security:.2f}")
    print(f"RAG warnings:       {r_security:.2f}")


def main() -> None:
    print("=" * 60)
    print("CODEPROBE FULL STATISTICAL ANALYSIS")
    print("=" * 60)

    mbpp_zero = load("mbpp_zero_shot_detailed.csv")
    mbpp_rag = load("mbpp_rag_detailed.csv")

    cpp_zero = load("cpp_zero_shot_detailed.csv")
    cpp_rag = load("cpp_rag_detailed.csv")

    compare("MBPP - Python", mbpp_zero, mbpp_rag)
    compare("HumanEval-C++", cpp_zero, cpp_rag)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()