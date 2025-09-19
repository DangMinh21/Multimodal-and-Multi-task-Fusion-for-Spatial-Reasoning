from typing import Optional, Dict, Any
import re
import json
from tqdm import tqdm
import argparse

from transformers import pipeline
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

str_to_int ={
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20
}

def parse_distance_output(text: str):
    match = re.search(r"(\d+\.\d+|\d+)\s*(?:meters?|m|meter)\b", text, re.IGNORECASE)
    if match:
        try: 
            return float(match.group(1)), True
        except (ValueError, IndexError):
            return 5.0, False
    return 5.0, False # Return 5.0, which is the median distance in the train dataset

def parse_count_output(text: str):
    pattern = r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|\d+)\s+(?:pallets?|pallet?|buffers?|buffer?|transporters?|boxes?)\b'
    matches = re.findall(pattern, text, re.IGNORECASE)
    if not matches:
        return 3, False # most frequency
    count_str = matches[0].lower()
    if count_str in str_to_int:
        return str_to_int[count_str], True
    try:
        return int(count_str), True
    except ValueError:
        return 3, False

def parse_mcq_output(text: str):
    match = re.search(r'\[Region (\d+)\]\s+is\s+(?:nearest|the nearest|the leftmost|the shortest|the closest|the rightmost)', text)
    if match:
        return int(match.group(1)), True
    return 0, False # 

def parse_left_right_output(text: str):
    text_lower = text.lower()
    is_negated = "not" in text_lower or "incorrect" in text_lower
    is_left, is_right = "left" in text_lower, "right" in text_lower
    if is_left and not is_right:
        return ("right", True) if is_negated else ("left", True)
    if is_right and not is_left:
        return ("left", True) if is_negated else ("right", True)
    return ("left", False)


def get_normalized_answer(model_freeform_text: str, question_category: str):
    """Dispatcher function to call the correct parser based on category of question."""
    parser_map = {
        "distance": parse_distance_output,
        "count": parse_count_output,
        "mcq": parse_mcq_output,
        "left_right": parse_left_right_output,
    }
    parser_func = parser_map.get(question_category)
    return parser_func(model_freeform_text)


def get_submission(prediction_path: str, submission_path: str, classifier_checkpoint: str):
    print(f"Loading category classifier: {classifier_checkpoint}")
    category_classifier = pipeline("text-classification", model=classifier_checkpoint, device=0)
    print("Category classifier pipeline loaded successfully.")

    try:
        with open(prediction_path, "r") as f:
            pred = json.load(f)
        print(f"Read {len(pred)} samples from {prediction_path}")
    except Exception as e:
        raise RuntimeError(f"Read from {prediction_path} fail!\n{e}")

    submissions = []
    for sample in tqdm(pred):
        question = sample["question"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
        model_answer = sample["model_answer"]
        
        # Use the classifier to predict the category of question
        classifier_output = category_classifier(question, top_k=1)
        predicted_category = classifier_output[0]["label"] if classifier_output else "distance"
        
        # Get the normalized answer based on predicted category
        normalized_answer, _ = get_normalized_answer(model_answer, predicted_category)
        submissions.append({
            "id": sample["id"],
            "normalized_answer": normalized_answer
        })
    
    try:
        with open(submission_path, 'w') as f:
            json.dump(submissions, f, indent=2)
        print(f"Write {len(submissions)} sample to {submission_path}")

    except Exception as e:
        raise RuntimeError(f"Write to {submission_path} failed!\n{e}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a submission file from model predictions.")
    
    parser.add_argument(
        "--prediction_path",
        type=str,
        default="datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/prediction_val_baseline_final.json",
        help="Path to the input JSON file containing model predictions."
    )
    
    parser.add_argument(
        "--submission_path",
        type=str,
        default="datasets/PhysicalAI-Spatial-Intelligence-Warehouse/outputs/submission_val_baseline.json",
        help="Path to save the output submission JSON file."
    )

    CATEGORY_CLASSIFIER_CHECKPOINT = "checkpoints/category_classifier_model"
    
    args = parser.parse_args()
    
    get_submission(
        prediction_path=args.prediction_path,
        submission_path=args.submission_path,
        classifier_checkpoint=CATEGORY_CLASSIFIER_CHECKPOINT
    )