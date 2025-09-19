import json
import os
import re 
from tqdm import tqdm

DEFAULT_IMAGE_TOKEN = "<image>"

# Load the context-to-label map from the external JSON file
with open("datasets/context_to_label_map.json", "r") as f:
    CONTEXT_TO_LABEL_MAP = json.load(f)


def preprocess_aicity_conversations_for_script(conversations_list):
    """
    Modifies conversations:
    1. Prepends '<image>\n' to the first human turn's value.
    2. Replaces '<mask>' with '<mask> <depth>' in all human turns' values.
    """
    processed_conversations = []
    is_first_human_turn_overall = True  # To ensure <image>\n is only added once at the very beginning
    for i, turn in enumerate(conversations_list):
        new_turn = turn.copy()
        if new_turn.get("from") == "human":
            current_value = new_turn["value"]
            # Add <image>\n to the start of the first human utterance in the conversation
            if is_first_human_turn_overall:
                if not current_value.strip().startswith(DEFAULT_IMAGE_TOKEN):  # DEFAULT_IMAGE_TOKEN is "<image>"
                    current_value = DEFAULT_IMAGE_TOKEN + "\n" + current_value
                is_first_human_turn_overall = False

            # Replace <mask> with <mask> <depth>
            current_value = re.sub(r"<mask>", "<mask> <depth>", current_value)
            new_turn["value"] = current_value
        processed_conversations.append(new_turn)
    return processed_conversations

def assign_region_labels(question: str, keyword_to_label_map: dict):
    """
    Assigns region labels to all <mask> in the question based on the context.
    """
    question_lower = question.lower()

    # Find all <mask> groups
    mask_pattern = re.compile(r'((?:<mask>\s*)+)')
    mask_spans = list(mask_pattern.finditer(question_lower))

    sorted_keywords = sorted(keyword_to_label_map.keys(), key=len, reverse=True)
    labels = []

    for match in mask_spans:
        start_idx = match.start()

        # Slice the text immediately before this <mask> group (e.g., last 50 chars before)
        context_before_mask = question_lower[max(0, start_idx - 30):start_idx].rstrip()

        label_found = None
        for keyword in sorted_keywords:
            if context_before_mask.endswith(keyword):
                label_found = keyword_to_label_map[keyword]
                break

        mask_count = match.group(0).count('<mask>')
        if label_found is None:
            raise ValueError(f"No matching keyword found for mask group: {match.group(0)}")

        labels.extend([label_found] * mask_count)

    return labels


def convert_aicity_to_spatialrgpt_format(aicity_json_path, output_json_path, type="train"):

    print(f"Loading AI City data from: {aicity_json_path}")
    with open(aicity_json_path, "r") as f:
        aicity_data = json.load(f)

    print(f"Found {len(aicity_data)} samples. Converting...")
    new_data = []

    for sample_idx, sample in tqdm(enumerate(aicity_data), desc="Converting ..."):
            new_sample = {}
            
            new_sample['id'] = sample['id']
            
            new_sample['image'] = sample['image']
            
            modified_conversations = preprocess_aicity_conversations_for_script(sample["conversations"])
            new_sample['conversations'] = modified_conversations
            
            new_sample['rle'] = sample['rle']
            
            if type != "test":
                # only test set does not have category, normalized_answer, freeform_answer
                new_sample['category'] = sample['category']

                new_sample['normalized_answer'] = sample['normalized_answer']
                
                new_sample['freeform_answer'] = sample['freeform_answer']
            
                # Extract region labels for training data
                region_labels = []
                for turn in sample['conversations']:
                    if turn.get('from') == 'human':
                        question = turn.get('value')

                        # get label of region
                        region_labels = assign_region_labels(question, CONTEXT_TO_LABEL_MAP)
                        if len(region_labels) != len(sample['rle']):
                            print("Warning: number of regions and labels is not match!!!")
                new_sample['region_labels'] = region_labels

            new_data.append(new_sample)
            
    with open(output_json_path, 'w') as f:
        json.dump(new_data, f, indent=2)

    print(f"Conversion complete for '{aicity_json_path}'\nOutput saved to: '{output_json_path}'\nTotal sample: {len(aicity_data)}")


if __name__ == "__main__":
    DEFAULT_IMAGE_TOKEN = "<image>"

    # Paths of original data
    base_raw_data_dir = "datasets/PhysicalAI-Spatial-Intelligence-Warehouse" 
    original_train_json = os.path.join(base_raw_data_dir, "train.json")
    original_val_json = os.path.join(base_raw_data_dir, "val.json")
    original_test_json = os.path.join(base_raw_data_dir, "test.json")

    # Paths for processed output data
    processed_data_dir = "datasets/PhysicalAI-Spatial-Intelligence-Warehouse/formatted_dataset" 
    os.makedirs(processed_data_dir, exist_ok=True)

    processed_train_jsonl = os.path.join(processed_data_dir, "train.json")
    processed_val_jsonl = os.path.join(processed_data_dir, "val.json")
    processed_test_jsonl = os.path.join(processed_data_dir, "test.json")

    print("Starting AI City Dataset Conversion for SpatialRGPT fine-tuning...")

    if os.path.exists(original_train_json):
        convert_aicity_to_spatialrgpt_format(original_train_json, processed_train_jsonl, type="train")
    else:
        print(f"ERROR: AI City train.json not found at {original_train_json}. Please check the path.")

    if os.path.exists(original_val_json):
        convert_aicity_to_spatialrgpt_format(original_val_json, processed_val_jsonl, type="val")
    else:
        print(f"ERROR: AI City val.json not found at {original_val_json}. Please check the path.")

    if os.path.exists(original_test_json):
        convert_aicity_to_spatialrgpt_format(original_test_json, processed_test_jsonl, type="test")
    else:
        print(f"ERROR: AI City test.json not found at {original_test_json}. Please check the path.")

    print("Dataset conversion script finished.")