import pandas as pd
import os
import argparse

def join_parquets(target_dir, tag):
    i_file = 0
    all_dfs = []
    while os.path.exists(os.path.join(target_dir, f"signal_{tag}_{i_file}.parquet")):
        if i_file % 100 == 0:
            print(f"Processing file {i_file} for tag {tag}")
        all_dfs.append(pd.read_parquet(os.path.join(target_dir, f"signal_{tag}_{i_file}.parquet")))
        if tag == 'labels':
            all_dfs[-1]['index_in_tracklist'] = all_dfs[-1]['index_in_tracklist'] + 500*i_file
        i_file += 1
    print(f"Finished processing {i_file} files for tag {tag}")
    if all_dfs:
        joined_df = pd.concat(all_dfs, ignore_index=True)
        joined_df.to_parquet(os.path.join(target_dir, f"signal_{tag}_joined.parquet"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_dir', type=str, required=True, help='Directory containing the parquet files')
    args = parser.parse_args()

    target_dir = args.target_dir
    tags = ['labels', 'recon2D']
    for tag in tags:
        join_parquets(target_dir, tag)

if __name__ == "__main__":
    main()