# Extract features

The feature extraction process is based on [HERO_Video_Feature_Extraction](https://github.com/linjieli222/HERO_Video_Feature_Extractor).

Using [VideoPrism](https://github.com/google-deepmind/videoprism/tree/main) to extract video features.

1. Generate a csv file with input and output files

```bash
python feature_extraction/step1_gather_video_paths.py --video_path ./video_test --feature_path ./video_test_output/features --csv_folder ./video_test_output/csv
```

2. Extract features

Using VideoPrism to extract video features

```bash
uv pip install -U "jax[cuda12]"
cd VideoPrism
pip install .
uv pip install flax einshape
uv pip install tensorflow

sudo apt update
sudo apt install -y ffmpeg

uv pip install ffmpeg-python
```

```bash
python feature_extraction/step2_extract.py --csv_path ./video_test_output/csv/video_paths.csv --feature_path ./video_test_output/features --model_name qwen_vl_3b_video_prism --batch_size 4
```

# References

```text
@inproceedings{zhao2024videoprism,
  title={VideoPrism: a foundational visual encoder for video understanding},
  author={Zhao, Long and Gundavarapu, Nitesh B and Yuan, Liangzhe and Zhou, Hao and Yan, Shen and Sun, Jennifer J and Friedman, Luke and Qian, Rui and Weyand, Tobias and Zhao, Yue and others},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  pages={60785--60811},
  year={2024}
}
```
