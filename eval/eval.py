import os
import time
import argparse
import string
from pathlib import Path
import pandas as pd

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
)

from nii_preprocessor import (
    PreprocessConfig,
    Modality,
    SliceStrategy,
    CT_WINDOWS,
    WindowPreset,
    preprocess_nifti,
)

MODEL_PATH = "../weights/merged_full_model"
MAX_VISION_TOKENS = 256

class MedicalVQAModel:

    def __init__(
        self,
        model_path=MODEL_PATH,
        max_vision_tokens=MAX_VISION_TOKENS,
    ):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            capability = torch.cuda.get_device_capability()[0]

            if capability >= 8:
                # Ampere / Ada
                self.dtype = torch.bfloat16
            else:
                self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
        )

        image_processor = getattr(
            self.processor,
            "image_processor",
            None,
        )

        if image_processor is not None:

            patch_size = getattr(
                image_processor,
                "patch_size",
                14,
            )

            merge_size = getattr(
                image_processor,
                "merge_size",
                2,
            )

            pixels_per_token = (
                patch_size * merge_size
            ) ** 2

            min_pixels = 4 * pixels_per_token

            max_pixels = (
                max_vision_tokens *
                pixels_per_token
            )

            image_processor.min_pixels = min_pixels
            image_processor.max_pixels = max_pixels

            if isinstance(
                getattr(image_processor, "size", None),
                dict,
            ):
                image_processor.size = {
                    **image_processor.size,
                    "shortest_edge": min_pixels,
                    "longest_edge": max_pixels,
                }


        tokenizer = getattr(
            self.processor,
            "tokenizer",
            self.processor,
        )

        tokenizer.padding_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token


        self.letter_ids = {}

        for letter in "ABCD":

            ids = tokenizer.encode(
                letter,
                add_special_tokens=False,
            )

            if len(ids) == 0:
                raise RuntimeError(
                    f"Could not tokenize option {letter}"
                )

            self.letter_ids[letter] = ids[0]

        model = None

        for attention in (
            "flash_attention_2",
            "sdpa",
        ):

            try:

                model = AutoModelForImageTextToText.from_pretrained(
                    model_path,
                    dtype=self.dtype,
                    attn_implementation=attention,
                    device_map="auto"
                    if self.device == "cuda"
                    else None,
                    local_files_only=True,
                    trust_remote_code=True,
                )

                print(
                    f"[INFO] Attention: {attention}",
                    flush=True,
                )

                break

            except (
                ImportError,
                ValueError,
            ):

                print(
                    f"[INFO] {attention} unavailable",
                    flush=True,
                )

        if model is None:

            model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                dtype=self.dtype,
                device_map="auto"
                if self.device == "cuda"
                else None,
                local_files_only=True,
                trust_remote_code=True,
            )

        self.model = model

        self.model.eval()

        print(
            "[INFO] Model loaded.",
            flush=True,
        )


    def build_prompt(
        self,
        question,
        choices,
    ):

        letters = string.ascii_uppercase[
            :len(choices)
        ]

        option_text = "\n".join(
            f"{letter}. {choice}"
            for letter, choice
            in zip(letters, choices)
        )

        text = (
            f"{question}\n\n"
            f"Options:\n"
            f"{option_text}\n\n"
            f"Answer with only the letter "
            f"({', '.join(letters)})."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                    },
                    {
                        "type": "text",
                        "text": text,
                    },
                ],
            }
        ]

        prompt = (
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

        return prompt


    @torch.inference_mode()
    def predict_single(
        self,
        image,
        question,
        choices,
    ):

        prompt = self.build_prompt(
            question,
            choices,
        )


        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
        )


        moved = {}

        for key, value in inputs.items():

            if not torch.is_tensor(value):

                moved[key] = value

                continue

            if value.is_floating_point():

                moved[key] = value.to(
                    self.model.device,
                    dtype=self.dtype,
                )

            else:

                moved[key] = value.to(
                    self.model.device,
                )


        outputs = self.model(
            **moved
        )

        logits = outputs.logits


        next_logits = logits[:, -1, :].float()

        letters = "ABCD"[:len(choices)]

        token_ids = [
            self.letter_ids[letter]
            for letter in letters
        ]

        scores = next_logits[
            0,
            token_ids,
        ]

        best_index = int(
            torch.argmax(scores)
        )

        answer = letters[best_index]

        return answer


MODEL = MedicalVQAModel()



def predict(
    image,
    query,
    choices,
):

    answer = MODEL.predict_single(
        image=image,
        question=query,
        choices=choices,
    )

    # Safety check
    if answer not in {"A", "B", "C", "D"}:
        raise RuntimeError(
            f"Invalid prediction: {answer}"
        )

    return answer

from pathlib import Path
import pandas as pd


def get_choices(row):

    if "choice_A" in row.index:

        choices = []

        for letter in "ABCD":

            key = f"choice_{letter}"

            value = row.get(key)

            if (
                value is not None
                and not pd.isna(value)
                and str(value).strip()
            ):
                choices.append(str(value).strip())

        return choices


    raise ValueError(
        "Could not find choices in dataframe row"
    )


def resolve_image(row, input_dir):

    input_dir = Path(input_dir)

    image_value = None
    image_value = row["image"]

    if image_value is None:

        raise ValueError(
            "Could not find image path in dataframe row"
        )

    image_path = Path(str(image_value))

    candidate = input_dir / image_path

    if candidate.exists():
        return candidate

def nii_pipeline(
    nifti_path: str,
    modality: str = "auto",
    ct_window: str = "soft_tissue",
    num_slices: int = 5,
):
    
    config = PreprocessConfig(
        modality=Modality(modality),
        ct_window=ct_window,
        slice_strategy=SliceStrategy.INFORMATIVE,  # pick most informative slices
        num_slices=num_slices,
        output_size=(448, 448),
        output_channels="RGB",
    )
    img,info = preprocess_nifti(nifti_path, config, output_dir="./vlm_slices")
    return img

# ============================================================
# Main evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing evaluation queries/images",
    )

    args = parser.parse_args()

    input_dir = Path(
        args.input_dir
    )

    if not input_dir.exists():

        raise FileNotFoundError(
            f"Input directory does not exist: "
            f"{input_dir}"
        )


    query_file = input_dir/"dev_metadata.csv"

    print(
        f"[INFO] Query file: {query_file}",
        flush=True,
    )

    data=pd.read_csv(query_file , encoding="cp1252")


    predictions = []

    seen_ids = set()

    for index, row in data.iterrows():

        query_id = str(row["query_id"])

        if query_id in seen_ids:

            raise RuntimeError(
                f"Duplicate query_id: {query_id}"
            )

        seen_ids.add(query_id)


        question = row["question"]

        if question is None:

            raise ValueError(
                f"No question for query "
                f"{query_id}"
            )


        choices = get_choices(row)


        image_path = resolve_image(
            row,
            input_dir,
        )
        if ".nii" in row["image"]:
            nifti_path=image_path
            image = nii_pipeline(nifti_path)

        elif ".png" in row["image"] or ".jpg" in row["image"]:
            image = Image.open(
                image_path
            ).convert("RGB")

        else:
            if ".jpg" in os.listdir(image_path)[0] or ".png" in os.listdir(image_path)[0]:
                pass
            else:
                pass

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        # ----------------------------------------------------
        # Required prediction call
        # ----------------------------------------------------

        answer = predict(
            image=image,
            query=question,
            choices=choices,
        )

        # ----------------------------------------------------
        # Synchronize BEFORE stopping timer.
        # ----------------------------------------------------

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        # ----------------------------------------------------
        # Validate answer
        # ----------------------------------------------------

        if answer not in {
            "A",
            "B",
            "C",
            "D",
        }:

            raise RuntimeError(
                f"Invalid answer "
                f"{answer} for {query_id}"
            )

        predictions.append(
            {
                "query_id": query_id,
                "answer": answer,
                "inference_time": elapsed,
            }
        )


    output_path = Path(
        "predictions.csv"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        f.write(
            "query_id,answer,inference_time\n"
        )

        for prediction in predictions:

            f.write(
                f"{prediction['query_id']},"
                f"{prediction['answer']},"
                f"{prediction['inference_time']:.6f}\n"
            )

    print(
        f"[INFO] Wrote {len(predictions)} "
        f"predictions to {output_path}",
        flush=True,
    )

if __name__ == "__main__":
    main()
