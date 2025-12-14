# modified from https://github.com/linjieli222/HERO_Video_Feature_Extractor/blob/main/slowfast/extract_feature/gather_video_paths.py

import os
import argparse
import json
COMMON_VIDEO_ETX = set([
    ".webm", ".mpg", ".mpeg", ".mpv", ".ogg",
    ".mp4", ".m4p", ".mpv", ".avi", ".wmv", ".qt",
    ".mov", ".flv", ".swf"])


def main(opts):
    videopath = opts.video_path
    feature_path = opts.feature_path
    csv_folder = opts.csv_folder
    # ensure output folders exist (create parent directories as needed)
    os.makedirs(csv_folder, exist_ok=True)
    os.makedirs(feature_path, exist_ok=True)
    if os.path.exists(opts.corrupted_id_file):
        corrupted_ids = set(json.load(
            open(opts.corrupted_id_file, 'r')))
    else:
        corrupted_ids = None

    outputFile = f"{csv_folder}/info.csv"
    with open(outputFile, "w") as fw:
        fw.write("video_path,feature_path\n")
        fileList = []
        for dirpath, _, files in os.walk(videopath):
            for fname in files:
                input_file = os.path.join(dirpath, fname)
                if os.path.isfile(input_file):
                    _, ext = os.path.splitext(fname)
                    if ext.lower() in COMMON_VIDEO_ETX:
                        fileList.append(input_file)

        for input_filename in fileList:
            filename = os.path.basename(input_filename)
            fileId, _ = os.path.splitext(filename)

            output_filename = os.path.join(
                feature_path, fileId+".npy")
            if not os.path.exists(output_filename):
                fw.write(input_filename+","+output_filename+"\n")
            if corrupted_ids is not None and fileId in corrupted_ids:
                fw.write(input_filename+","+output_filename+"\n")
    
    print(f"video paths are saved to {outputFile}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", default="/video/", type=str,
                        help="The input video path.")
    parser.add_argument("--feature_path", default="/output/slowfast_features",
                        type=str, help="output feature path.")
    parser.add_argument(
        '--csv_folder', type=str, default="/output/csv",
        help='output csv folder')
    parser.add_argument(
        '--corrupted_id_file', type=str, default="",
        help='corrupted id file')
    args = parser.parse_args()
    main(args)
