import re
import os

# Use absolute paths to ensure file access across different working directories
DATASET_ROOT = "/data/datasets"

# Dataset path configurations

# Existing datasets
OCR_VQA = {
    "annotation_path": os.path.join(DATASET_ROOT, "ocr_vqa_cambrian.jsonl"),
    "data_path": DATASET_ROOT,
}

COCO = {
    "annotation_path": os.path.join(DATASET_ROOT, "coco_cambrian.jsonl"),
    "data_path": DATASET_ROOT,
}

CHARTQA = {
    "annotation_path": os.path.join(DATASET_ROOT, "chartqa_cambrian.jsonl"),
    "data_path": DATASET_ROOT,
}

# Additional dataset configurations

SHAREGPT4V = {
    "annotation_path": os.path.join(DATASET_ROOT, "ShareGPT4V_clean.json"),
    "data_path": DATASET_ROOT,
}

SCIENCEQA = {
    "annotation_path": os.path.join(DATASET_ROOT, "ScienceQA_clean.json"),
    "data_path": DATASET_ROOT,
}

# Dataset registry (keys should be lowercase)
data_dict = {
    "ocr_vqa": OCR_VQA,
    "coco": COCO,
    'chartqa': CHARTQA,
    'sharegpt4v': SHAREGPT4V,
    'scienceqa': SCIENCEQA,
}

def parse_sampling_rate(dataset_name):
    # Support fractional sampling (e.g., %0.5) or integer (%10)
    match = re.search(r"%([\d\.]+)$", dataset_name)
    if match:
        return float(match.group(1)) / 100.0
    return 1.0

def data_list(dataset_names):
    config_list = []
    # Convert string to list if necessary
    if isinstance(dataset_names, str):
        dataset_names = dataset_names.split(',')

    for name_str in dataset_names:
        if not name_str.strip(): continue

        # Parse sampling rate
        sampling_rate = parse_sampling_rate(name_str)

        # Clean name (remove %20, strip spaces, convert to lowercase)
        clean_name = re.sub(r"%([\d\.]+)$", "", name_str).strip().lower()

        if clean_name in data_dict:
            config = data_dict[clean_name].copy()
            config["sampling_rate"] = sampling_rate

            # Check if file exists to prevent training errors
            json_path = config["annotation_path"]
            if not os.path.exists(json_path):
                print(f"WARNING: Dataset file not found -> {json_path}")
                # Consider raising error to prevent failed training
                # raise FileNotFoundError(f"Missing dataset file: {json_path}")
            else:
                print(f"Loaded config: {clean_name} (sampling rate: {sampling_rate:.2f}) -> {os.path.basename(json_path)}")

            config_list.append(config)
        else:
            # Print available list for debugging
            raise ValueError(f"Unknown dataset name: '{name_str}' (registered: {list(data_dict.keys())})")

    return config_list

# Test code
if __name__ == "__main__":
    # Simulate bash arguments: "sharegpt4v%20, scienceqa"
    test_args = ["sharegpt4v%20", "scienceqa"]

    try:
        configs = data_list(test_args)
        print("\nGenerated configuration list:")
        for conf in configs:
            print(conf)
    except Exception as e:
        print(f"\nError: {e}")