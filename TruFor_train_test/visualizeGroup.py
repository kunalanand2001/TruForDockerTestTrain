import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import argparse
import os
import glob

def visualize_output(image_path, npz_path, output_viz_folder):
    """
    Generates and saves a visualization plot for a single image and its NPZ output.
    """
    try:
        # Load image
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)

        # Load NPZ data
        with np.load(npz_path) as data:
            localization_map = data['map']
            confidence_map = data.get('conf')  # Use .get for optional keys
            score = data.get('score')
            noiseprint = data.get('np++')      # Use .get for optional keys

        # Create plot
        num_subplots = 1 + (1 if confidence_map is not None else 0) + (1 if noiseprint is not None else 0) + 1 # Image + Loc + Conf + NP++

        fig, axes = plt.subplots(1, num_subplots, figsize=(5 * num_subplots, 5))
        axes = axes.flatten() # Flatten if only one row/column

        if score is not None:
            fig.suptitle(f'Score: {score:.3f}')

        current_subplot = 0

        # Plot Input Image
        axes[current_subplot].imshow(img_array)
        axes[current_subplot].set_title('Input Image')
        axes[current_subplot].axis('off')
        current_subplot += 1

        # Plot Localization Map
        axes[current_subplot].imshow(localization_map, cmap='jet')
        axes[current_subplot].set_title('Localization Map')
        axes[current_subplot].axis('off')
        current_subplot += 1

        # Plot Confidence Map
        if confidence_map is not None:
            axes[current_subplot].imshow(confidence_map, cmap='jet')
            axes[current_subplot].set_title('Confidence Map')
            axes[current_subplot].axis('off')
            current_subplot += 1

        # Plot Noiseprint++
        if noiseprint is not None:
            # Noiseprint++ is often grayscale, adjust colormap if needed
            axes[current_subplot].imshow(noiseprint, cmap='gray')
            axes[current_subplot].set_title('Noiseprint++')
            axes[current_subplot].axis('off')
            current_subplot += 1


        # Save the plot
        image_filename = os.path.basename(image_path)
        viz_filename = os.path.splitext(image_filename)[0] + '.png'
        viz_path = os.path.join(output_viz_folder, viz_filename)

        plt.tight_layout()
        plt.savefig(viz_path)
        plt.close(fig) # Close the figure to free memory

        print(f"Saved visualization for {image_filename} to {viz_path}")

    except FileNotFoundError:
        print(f"Error: Could not find image {image_path} or npz {npz_path}. Skipping.")
    except Exception as e:
        print(f"Error processing {image_path} and {npz_path}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize TruFor output for a group of images.')
    parser.add_argument('--image_folder', type=str, required=True, help='Folder containing input images.')
    parser.add_argument('--output_npz_folder', type=str, required=True, help='Folder containing output NPZ files.')
    parser.add_argument('--output_viz_folder', type=str, required=True, help='Folder to save visualization plots.')

    args = parser.parse_args()

    # Create output visualization folder if it doesn't exist
    os.makedirs(args.output_viz_folder, exist_ok=True)

    # Get list of image files
    # Consider adding support for different image extensions if needed
    image_files = glob.glob(os.path.join(args.image_folder, '*'))
    image_files = [f for f in image_files if os.path.isfile(f) and f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))]

    if not image_files:
        print(f"No image files found in {args.image_folder}")
    else:
        print(f"Found {len(image_files)} image files. Generating visualizations...")
        for image_path in image_files:
                image_filename = os.path.basename(image_path)
                npz_filename = image_filename + '.npz'
                npz_path = os.path.join(args.output_npz_folder, npz_filename)

                print(f"Looking for NPZ file at: {npz_path}") # Added print
                print(f"Does NPZ file exist? {os.path.exists(npz_path)}") # Added print

                if os.path.exists(npz_path):
                    visualize_output(image_path, npz_path, args.output_viz_folder)
                else:
                    print(f"Warning: Corresponding NPZ file not found for {image_filename}. Skipping.")

    print("Visualization process completed.")