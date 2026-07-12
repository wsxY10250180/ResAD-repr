import argparse
import os
import random
import shutil
from pathlib import Path


DEFAULT_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".gif",
)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("keep must be a positive integer.")
    return number


def normalize_extensions(extensions):
    normalized = []
    for extension in extensions:
        extension = extension.lower()
        if not extension.startswith("."):
            extension = "." + extension
        normalized.append(extension)
    return tuple(normalized)


def path_sort_key(path):
    return path.name.lower(), path.name


def iter_leaf_dirs(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        filenames.sort(key=str.lower)
        if not dirnames:
            yield Path(dirpath), filenames


def collect_leaf_images(root_dir, extensions):
    leaf_images = []
    for leaf_dir, filenames in iter_leaf_dirs(root_dir):
        images = [
            leaf_dir / filename
            for filename in filenames
            if (leaf_dir / filename).suffix.lower() in extensions
        ]
        leaf_images.append((leaf_dir, sorted(images, key=path_sort_key)))
    return leaf_images


def choose_images(images, keep, mode, rng):
    if len(images) <= keep:
        return images
    if mode == "random":
        return sorted(rng.sample(images, keep), key=path_sort_key)
    return images[:keep]


def ensure_valid_paths(input_dir, output_dir):
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    if output_dir == input_dir:
        raise ValueError("Output directory must be different from input directory.")
    try:
        output_dir.relative_to(input_dir)
    except ValueError:
        pass
    else:
        raise ValueError("Output directory must be outside the input directory.")

    return input_dir, output_dir


def ensure_empty_output_dir(output_dir):
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"Output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory already exists and is not empty: {output_dir}")
    else:
        output_dir.mkdir(parents=True)


def copy_selected_images(input_dir, output_dir, leaf_images, keep, mode, seed):
    rng = random.Random(seed)
    copied_count = 0
    leaf_count = 0
    empty_leaf_count = 0

    for leaf_dir, images in leaf_images:
        selected_images = choose_images(images, keep, mode, rng)
        relative_leaf = leaf_dir.relative_to(input_dir)
        target_leaf = output_dir / relative_leaf
        target_leaf.mkdir(parents=True, exist_ok=True)

        if not images:
            empty_leaf_count += 1

        for image_path in selected_images:
            shutil.copy2(image_path, target_leaf / image_path.name)
            copied_count += 1
        leaf_count += 1

    return leaf_count, empty_leaf_count, copied_count


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Copy up to N images from every leaf directory into a new output "
            "directory while preserving the relative directory structure."
        )
    )
    parser.add_argument("--input-dir", required=True, help="Source directory.")
    parser.add_argument("--output-dir", required=True, help="New output directory.")
    parser.add_argument("--keep", type=positive_int, required=True, help="Images to keep per leaf directory.")
    parser.add_argument(
        "--mode",
        choices=("first", "random"),
        default="first",
        help="Selection mode. 'first' uses filename order; 'random' samples images.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed used when --mode random.")
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=DEFAULT_IMAGE_EXTENSIONS,
        help="Image extensions to include, e.g. .jpg .png .bmp.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the summary without copying files.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir, output_dir = ensure_valid_paths(Path(args.input_dir), Path(args.output_dir))
    extensions = normalize_extensions(args.extensions)
    leaf_images = collect_leaf_images(input_dir, extensions)

    total_selected = sum(min(len(images), args.keep) for _, images in leaf_images)
    empty_leaf_count = sum(1 for _, images in leaf_images if not images)

    if args.dry_run:
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Leaf directories: {len(leaf_images)}")
        print(f"Leaf directories without images: {empty_leaf_count}")
        print(f"Images to copy: {total_selected}")
        return

    ensure_empty_output_dir(output_dir)
    leaf_count, empty_leaf_count, copied_count = copy_selected_images(
        input_dir=input_dir,
        output_dir=output_dir,
        leaf_images=leaf_images,
        keep=args.keep,
        mode=args.mode,
        seed=args.seed,
    )

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Leaf directories: {leaf_count}")
    print(f"Leaf directories without images: {empty_leaf_count}")
    print(f"Copied images: {copied_count}")


if __name__ == "__main__":
    main()
