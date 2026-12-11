
import os

# Dataset location
dataset_path = "Data"

# Emotion categories
emotions = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Check training and testing folders
for split in ["train", "test"]:

    print(f"\n========== {split.upper()} DATASET ==========")

    for emotion in emotions:

        folder_path = os.path.join(
            dataset_path,
            split,
            emotion
        )

        if os.path.exists(folder_path):

            images = [
                file for file in os.listdir(folder_path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            print(f"{emotion}: {len(images)} images")

        else:
            print(f"{emotion}: Folder not found!")

print("\nDataset checking completed!")
