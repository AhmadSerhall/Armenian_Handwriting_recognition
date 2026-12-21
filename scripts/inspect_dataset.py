# Ahmad Serhal and Melissa Karakouzian
from pathlib import Path
from PIL import Image

dataset_path = Path("data/compressed-dataset")

count = 0
total_images = 0
different_size_count = 0
corrupted_count = 0

# Step 1: Get all class folders in a fixed order
class_folders = sorted(
    folder for folder in dataset_path.iterdir()
    if folder.is_dir()
)

# Step 2: Create the class mapping
class_to_idx = {}

for index, folder in enumerate(class_folders):
    letter = folder.name.split("-")[0]

    if letter in class_to_idx:
        raise ValueError(f"Duplicate letter: {letter}")

    class_to_idx[letter] = index

# Step 3: Inspect the dataset
for folder in class_folders:
    count += 1

    images = list(folder.glob("*.png"))
    count_image = len(images)

    print(folder.name, ":", count_image, "images")

    total_images += count_image

    if len(images) > 0:
        try:
            with Image.open(images[0]) as img:
                print("Size:", img.size)
                print("Mode:", img.mode)
        except Exception as e:
            print("Error opening sample:", e)

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                if img.size != (64, 64):
                    different_size_count += 1
                    print("Different size:", image_path, img.size)

                img.verify()

        except Exception as e:
            corrupted_count += 1
            print("Corrupted:", image_path, e)

# Step 4: Display the results
print("Total classes:", count)
print("Total images:", total_images)
print("Images with different dimensions:", different_size_count)
print("Corrupted images:", corrupted_count)

# Step 5: Display the class mapping
print("Armenian Letter to Class Mapping:")

for letter, index in class_to_idx.items():
    print(letter, "->", index)

print("Total mapped classes:", len(class_to_idx))