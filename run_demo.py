import cv2 
import argparse
import ssl

# Workaround for SSL certificate verification issue
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

import datasets
import util.misc as utils
from models import build_model
import datasets.transforms as T

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--lr_backbone', default=1.00e-5, type=float)
    parser.add_argument('--batch_size', default=1, type=int, choices=[1])

    # * Backbone
    parser.add_argument('--backbone', default='resnet50', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--resume', default='checkpoints/intr_checkpoint_cub_detr_r50.pth',
                        help='resume from checkpoint')
    
    # * Transformer
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=200, type=int,
                        help="Number of query slots")
    parser.add_argument('--pre_norm', action='store_true')

    # # * Dataset parameters
    parser.add_argument('--dataset_name', default='cub') 

    # * Device parameters
    parser.add_argument('--device', default='cpu',
                        help='device to use for training / testing')
    
    return parser

data_mean_std = {
    "cub": (
        torch.tensor([0.485, 0.456, 0.406]),
        torch.tensor([0.229, 0.224, 0.225]),
    ),
}

class SingleImageDataset:
    def __init__(self, image_path, transform=None):
        self.image_path = image_path
        self.transform = transform

    def __getitem__(self, index):
        img = Image.open(self.image_path).convert('RGB')

        target = {}
        target["file_name"] = [str(self.image_path)]
        target["image_label"] = torch.tensor([0000], dtype=torch.int64)  # Set the target label as needed

        if self.transform is not None:
            img, target = self.transform(img, target)

        return img, target

    def __len__(self):
        return 1  

def make_transforms():
    mean, std = data_mean_std["cub"]

    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std)
    ])
    return T.Compose([
        T.RandomResize([800], max_size=1333),
        normalize,
    ])

def build_single_image_dataset(image_path):
    transform = make_transforms()
    dataset = SingleImageDataset(image_path=image_path, transform=transform)
    return dataset

def image_preprocessing(image_path, args):
    single_image_dataset = build_single_image_dataset(image_path)
    sampler_val = torch.utils.data.SequentialSampler(single_image_dataset)
    data_loader_val = DataLoader(single_image_dataset, args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=1) 
    return data_loader_val

def load_model(args, model):
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    return model

@torch.no_grad()
def predicted_class(output, topk=(1,)):
    query_logits = output['query_logits']
    batch_size = query_logits.size(0)
    
    maxk = min(max(topk), query_logits.size(1))
    _, pred = query_logits.topk(maxk, dim=1, largest=True, sorted=True)
    return pred

def get_class_name(number, filename="demo_image/classes.txt"):
    with open(filename, "r") as file:
        lines = file.readlines()
    for line in lines:
        parts = line.strip().split(" ", 1)
        if parts[0] == str(number):
            class_name = parts[1]
            break
    else:
        return f"No class found for number {number}"

    class_name_parts = class_name.split(".")
    modified_name = " ".join(part.capitalize() for part in class_name_parts[1].split("_"))

    return modified_name

def SuperImposeHeatmap(attention, input_image):
    alpha=0.5
    avg_heatmap_resized = cv2.resize(attention, (input_image.shape[1], input_image.shape[0]), interpolation=cv2.INTER_CUBIC)
    avg_normalized_heatmap = (avg_heatmap_resized - np.min(avg_heatmap_resized)) / (np.max(avg_heatmap_resized) - np.min(avg_heatmap_resized))
    heatmap = (avg_normalized_heatmap * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.medianBlur(heatmap,15)
    heatmap =  cv2.GaussianBlur(heatmap, (15, 15), 0)
    result = (input_image *alpha  + heatmap * (1-alpha)).astype(np.uint8)
    return result

def visualization(args, image_path, query_index, attention_scores, encoder_output):

    attention_score = attention_scores[5, :, :, :, :] # sixth layer of the decoder
    attention_score_pred_query = attention_score[:, :, query_index, :] # query corresponding to predicted class 

    # Load and resize the original image
    input_image = cv2.imread(image_path)
    input_image = cv2.resize(input_image, (0, 0), fx=0.8, fy=0.8)

    # Create a subplot grid for the original image and visualizations
    num_heads = attention_score_pred_query.shape[1] + 1  
    rows = 1
    cols = num_heads // rows

    # Plot the original image
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
    axes[0].imshow(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB))
    axes[0].axis('off')

    for head_index in range(attention_score_pred_query.shape[1]):
        heatmap_head = attention_score_pred_query[:, head_index, :].reshape(encoder_output.shape[2], encoder_output.shape[3]).detach().cpu().numpy()
        result = SuperImposeHeatmap(heatmap_head, input_image)

        if rows == 1 and cols == 1:
            ax = axes
        elif rows == 1:
            ax = axes[head_index + 1]
        elif cols == 1:
            ax = axes[head_index + 1]
        else:
            ax = axes[(head_index + 1) // cols, (head_index + 1) % cols]

        ax.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        ax.axis('off')

    plt.tight_layout()
    # Don't show, will save instead

def main(args):
    
    image_path = "demo_image/Painted_Bunting_0004_16641.jpg"
    
    test_image_loader=image_preprocessing(image_path, args)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model, _ = build_model(args)
    model.to(device)
    model=load_model(args, model)
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    for samples, targets in metric_logger.log_every(test_image_loader, 1, header):
        samples = samples.to(device)
    
        outputs, encoder_output, _, attention_scores, avg_attention_scores = model(samples)
        pred_class_index=predicted_class(outputs, topk=(1, 1))
        predicted_class_name = get_class_name(int(pred_class_index[0][0])+1)
        print("=" * 60)
        print("Species predicted by INTR is:", predicted_class_name)
        print("Predicted class index:", int(pred_class_index[0][0]))
        print("=" * 60)
        
        # Save prediction to file
        with open('prediction_result.txt', 'w') as f:
            f.write(f"Species predicted by INTR: {predicted_class_name}\n")
            f.write(f"Predicted class index: {int(pred_class_index[0][0])}\n")
        
        # Save visualization instead of showing
        visualization(args, image_path, int(pred_class_index[0][0]), attention_scores, encoder_output)
        plt.savefig('attention_visualization.png', dpi=150, bbox_inches='tight')
        print("Visualization saved to: attention_visualization.png")
        print("Prediction saved to: prediction_result.txt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser('INTR interpretation visualization script', parents=[get_args_parser()])
    args = parser.parse_args(args=[])
    main(args)

