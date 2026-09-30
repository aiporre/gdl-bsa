# this script creates embedding csv based on other embedding csv structure also uses parket

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
import os
import argparse

# from scripts.script_plot.tutorial_tensorboard import output


def create_random_embeddings_like(input_file, output_file, save_as_csv=False, l2=False):
    # Read the input parquet file
    if save_as_csv:
        df = pd.read_csv(input_file)
    else:
        table = pq.read_table(input_file)
        df = table.to_pandas()

    # Generate random embeddings with the same shape
    embedding_cols = [col for col in df.columns if col.startswith('embedding')]
    # sort by number in the column name to maintain order
    embedding_cols = sorted(embedding_cols, key=lambda x: int(x.split('_')[1]))
    embedding_shape = df.iloc[0][embedding_cols].shape
    random_embeddings = np.random.rand(len(df), *embedding_shape).astype(np.float32)
    if l2:
        norms = np.linalg.norm(random_embeddings, axis=1, keepdims=True)
        random_embeddings = random_embeddings / norms

    # Create a new DataFrame with random embeddings
    random_df = pd.DataFrame({
        'label': df['label'].tolist(),
    })
    for i, col in enumerate(embedding_cols):
        random_df[col] = random_embeddings[:, i]

    # Convert to pyarrow Table and write to parquet
    if save_as_csv:
        random_df.to_csv(output_file, index=False,)
        print(f"Random embeddings saved to {output_file} iwth shape {random_df.shape}")
    else:
        random_table = pa.Table.from_pandas(random_df)
        pq.write_table(random_table, output_file)
        print(f"Random embeddings saved to {output_file}, with shape {random_df.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create random embeddings parquet file based on the structure of an existing one.")
    parser.add_argument("input_file", type=str, help="Path to the input parquet file with embeddings.")
    parser.add_argument("output_file", type=str,  help="Path to save the output parquet file with random embeddings.")
    parser.add_argument('--csv', action="store_true", help="If set, output will be saved as CSV instead of Parquet.")
    parser.add_argument("--l2", action="store_true", help="If set, normalize embeddings to unit L2 norm.")

    args = parser.parse_args()
    create_random_embeddings_like(args.input_file, args.output_file, args.csv, args.l2)
