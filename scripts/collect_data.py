import os
import re
import time
import arxiv
import pandas as pd

CATEGORIES = {
    "cs.CV": "Computer Vision",
    "cs.CL": "Computational Linguistics",
    "econ.EM": "Econometrics",
    "q-bio.NC": "Neurons and Cognition",
}

def clean_raw_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def fetch_arxiv_split(
    categories: dict,
    date_range: str,
    target_per_class: int,
    output_path: str,
) -> pd.DataFrame:
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    records = []
    seen_texts = set()

    for cat_code, label_name in categories.items():
        print(f"Fetching '{label_name}' ({cat_code}) for [{date_range}]...")
        query = f"cat:{cat_code} AND submittedDate:[{date_range}]"

        search = arxiv.Search(
            query=query,
            max_results=target_per_class * 2,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        collected = 0
        for result in client.results(search):
            if result.primary_category != cat_code:
                continue

            title = clean_raw_text(result.title)
            abstract = clean_raw_text(result.summary)
            combined_text = f"{title}. {abstract}"

            if combined_text in seen_texts or len(combined_text) < 50:
                continue

            seen_texts.add(combined_text)
            records.append(
                {
                    "text": combined_text,
                    "label": label_name,
                    "category_code": cat_code,
                    "published_year": result.published.year,
                }
            )
            collected += 1

            if collected >= target_per_class:
                break

        print(f"  -> Collected {collected} papers for {label_name}")
        time.sleep(2.0)

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} rows to {output_path}\n" + "-" * 50)
    return df

if __name__ == "__main__":
    main_df = fetch_arxiv_split(
        categories=CATEGORIES,
        date_range="202101010000 TO 202212312359",
        target_per_class=650,
        output_path="data/main_dataset.csv",
    )

    shifted_df = fetch_arxiv_split(
        categories=CATEGORIES,
        date_range="202501010000 TO 202612012359",
        target_per_class=80,
        output_path="data/shifted_dataset.csv",
    )

    print("Main dataset class counts:\n", main_df["label"].value_counts())
    print("\nShifted dataset class counts:\n", shifted_df["label"].value_counts())
