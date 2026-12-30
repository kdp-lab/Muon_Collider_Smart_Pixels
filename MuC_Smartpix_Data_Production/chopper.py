import argparse

def main():
    parser = argparse.ArgumentParser(description="Chopper script")
    parser.add_argument("input", help="Input path")
    args = parser.parse_args()

    filename = 'signal_tracks.txt'
    input_path = args.input
    full_input_path = f"{input_path}/{filename}"

    lines_per_output = 500
    output_file_index = 0
    output_lines = []

    with open(full_input_path, 'r') as f:
        for line in f:
            output_lines.append(line)
            if len(output_lines) == lines_per_output:
                output_filename = f"{input_path}/signal_tracks_{output_file_index}.txt"
                with open(output_filename, 'w') as out_f:
                    out_f.writelines(output_lines)
                output_file_index += 1
                output_lines = []

        if output_lines:
            output_filename = f"{input_path}/signal_tracks_{output_file_index}.txt"
            with open(output_filename, 'w') as out_f:
                out_f.writelines(output_lines)

if __name__ == "__main__":
    main()