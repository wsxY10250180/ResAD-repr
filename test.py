import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import timm
from torch.utils.data import DataLoader
from tqdm import tqdm

from classes import VISA_TO_MVTEC, MVTEC_TO_VISA, MVTEC_TO_BTAD, MVTEC_TO_MVTEC3D
from classes import MVTEC_TO_MPDD, MVTEC_TO_MVTECLOCO, MVTEC_TO_BRATS
from datasets.mvtec import MVTEC
from datasets.visa import VISA
from datasets.btad import BTAD
from datasets.mvtec_3d import MVTEC3D
from datasets.mpdd import MPDD
from datasets.mvtec_loco import MVTECLOCO
from datasets.brats import BRATS
from losses.utils import get_logp_a
from models.fc_flow import load_flow_model
from models.modules import MultiScaleConv, get_position_encoding
from models.utils import get_logp
from models.vq import MultiScaleVQ
from utils import append_csv_rows, applying_EFDM, calculate_metrics, get_matched_ref_features
from utils import get_residual_features, init_seeds, synchronize_if_cuda, write_csv_header
from validate import aggregate_anomaly_scores, convert_to_anomaly_scores


TOTAL_SHOT = 4
SETTINGS = {
    'visa_to_mvtec': VISA_TO_MVTEC,
    'mvtec_to_visa': MVTEC_TO_VISA,
    'mvtec_to_btad': MVTEC_TO_BTAD,
    'mvtec_to_mvtec3d': MVTEC_TO_MVTEC3D,
    'mvtec_to_mpdd': MVTEC_TO_MPDD,
    'mvtec_to_mvtecloco': MVTEC_TO_MVTECLOCO,
    'mvtec_to_brats': MVTEC_TO_BRATS,
}


def resolve_checkpoint_path(args):
    checkpoint_dir = Path(args.checkpoint_dir)
    if checkpoint_dir.is_file():
        return checkpoint_dir, checkpoint_dir.parent

    checkpoint_name = args.checkpoint_name or f'{args.setting}_checkpoints.pth'
    direct_checkpoint = checkpoint_dir / checkpoint_name
    if direct_checkpoint.exists():
        return direct_checkpoint, checkpoint_dir

    nested_dir = checkpoint_dir / args.setting / f'{args.train_ref_shot}shot'
    nested_checkpoint = nested_dir / checkpoint_name
    if nested_checkpoint.exists():
        return nested_checkpoint, nested_dir

    raise FileNotFoundError(
        f"Cannot find checkpoint '{checkpoint_name}' in {checkpoint_dir} "
        f"or {nested_dir}."
    )


def build_model(args):
    encoder = timm.create_model(
        'wide_resnet50_2',
        features_only=True,
        out_indices=(1, 2, 3),
        pretrained=True,
    ).eval()
    encoder = encoder.to(args.device)
    feat_dims = encoder.feature_info.channels()

    vq_ops = MultiScaleVQ(num_embeddings=args.num_embeddings, channels=feat_dims).to(args.device)
    constraintor = MultiScaleConv(feat_dims).to(args.device)
    estimators = [load_flow_model(args, feat_dim).to(args.device) for feat_dim in feat_dims]

    return encoder, vq_ops, constraintor, estimators


def load_checkpoint(checkpoint_path, vq_ops, constraintor, estimators, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    vq_ops.load_state_dict(checkpoint['vq_ops'])
    constraintor.load_state_dict(checkpoint['constraintor'])
    for estimator, estimator_state in zip(estimators, checkpoint['estimators']):
        estimator.load_state_dict(estimator_state)


def load_mc_reference_features(root_dir, class_names, device, num_shot=4):
    refs = {}
    for class_name in class_names:
        layer1_refs = np.load(os.path.join(root_dir, class_name, 'layer1.npy'))
        layer2_refs = np.load(os.path.join(root_dir, class_name, 'layer2.npy'))
        layer3_refs = np.load(os.path.join(root_dir, class_name, 'layer3.npy'))

        layer1_refs = torch.from_numpy(layer1_refs).to(device)
        layer2_refs = torch.from_numpy(layer2_refs).to(device)
        layer3_refs = torch.from_numpy(layer3_refs).to(device)

        k1 = (layer1_refs.shape[0] // TOTAL_SHOT) * num_shot
        k2 = (layer2_refs.shape[0] // TOTAL_SHOT) * num_shot
        k3 = (layer3_refs.shape[0] // TOTAL_SHOT) * num_shot
        refs[class_name] = (layer1_refs[:k1, :], layer2_refs[:k2, :], layer3_refs[:k3, :])

    return refs


def build_test_dataset(args, class_name):
    dataset_kwargs = dict(
        class_name=class_name,
        train=False,
        normalize='w50',
        img_size=224,
        crp_size=224,
        msk_size=224,
        msk_crp_size=224,
    )

    if class_name in MVTEC.CLASS_NAMES:
        return MVTEC(args.test_dataset_dir, **dataset_kwargs)
    if class_name in VISA.CLASS_NAMES:
        return VISA(args.test_dataset_dir, **dataset_kwargs)
    if class_name in BTAD.CLASS_NAMES:
        return BTAD(args.test_dataset_dir, **dataset_kwargs)
    if class_name in MVTEC3D.CLASS_NAMES:
        return MVTEC3D(args.test_dataset_dir, **dataset_kwargs)
    if class_name in MPDD.CLASS_NAMES:
        return MPDD(args.test_dataset_dir, **dataset_kwargs)
    if class_name in MVTECLOCO.CLASS_NAMES:
        return MVTECLOCO(args.test_dataset_dir, **dataset_kwargs)
    if class_name in BRATS.CLASS_NAMES:
        return BRATS(args.test_dataset_dir, **dataset_kwargs)
    raise ValueError(f'Unrecognized class name: {class_name}')


def write_tiff(path, score_map):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    score_map = np.asarray(score_map, dtype=np.float32)
    try:
        import tifffile as tiff
        tiff.imwrite(path, score_map)
    except ImportError:
        from PIL import Image
        Image.fromarray(score_map).save(path)


def normalize_score_map(score_map):
    score_map = np.asarray(score_map, dtype=np.float32)
    score_min = score_map.min()
    score_max = score_map.max()
    if score_max <= score_min:
        return np.zeros_like(score_map, dtype=np.float32)
    return (score_map - score_min) / (score_max - score_min)


def infer_anomaly_type(image_path, label):
    parts = Path(image_path).parts
    if 'test' in parts:
        test_index = parts.index('test')
        if test_index + 1 < len(parts):
            return parts[test_index + 1]
    return 'good' if int(label) == 0 else 'anomaly'


def save_score_maps(args, output_dir, class_name, dataset, labels, score_maps, suffix):
    image_paths = getattr(dataset, 'image_paths', [None] * len(score_maps))
    for index, score_map in enumerate(score_maps):
        image_path = image_paths[index]
        label = labels[index]
        anomaly_type = infer_anomaly_type(image_path, label) if image_path is not None else 'unknown'
        stem = Path(image_path).stem if image_path is not None else f'{index:06d}'
        save_map = normalize_score_map(score_map) if args.normalize_score_maps else score_map
        save_path = os.path.join(output_dir, class_name, 'test', anomaly_type, f'{stem}_{suffix}.tiff')
        write_tiff(save_path, save_map)


def evaluate_class(args, encoder, vq_ops, constraintor, estimators, test_loader, ref_features, class_name):
    vq_ops.eval()
    constraintor.eval()
    for estimator in estimators:
        estimator.eval()

    label_list, gt_mask_list = [], []
    inference_times = []
    logps1_list = [list() for _ in range(args.feature_levels)]
    logps2_list = [list() for _ in range(args.feature_levels)]

    progress_bar = tqdm(total=len(test_loader))
    progress_bar.set_description(f'Evaluating {class_name}')
    for sample_index, batch in enumerate(test_loader):
        progress_bar.update(1)
        image, label, mask, _ = batch
        label_list.append(label.cpu().numpy().astype(bool).ravel())
        gt_mask_list.append(mask.squeeze(1).cpu().numpy().astype(bool))

        image = image.to(args.device)
        size = image.shape[-1]

        synchronize_if_cuda(args.device)
        start_time = time.time()
        with torch.no_grad():
            features = encoder(image)
            matched_features = get_matched_ref_features(features, ref_features)
            residual_features = get_residual_features(features, matched_features, pos_flag=True)
            fdm_features = vq_ops(residual_features, train=False)
            residual_features = applying_EFDM(residual_features, fdm_features, alpha=args.fdm_alpha)
            residual_features = constraintor(*residual_features)

            for level in range(args.feature_levels):
                residual = residual_features[level]
                batch_size, dim, height, width = residual.size()
                residual = residual.permute(0, 2, 3, 1).reshape(-1, dim)

                pos_embed = get_position_encoding(args.pos_embed_dim, height, width)
                pos_embed = pos_embed.to(args.device).unsqueeze(0).repeat(batch_size, 1, 1, 1)
                pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(-1, args.pos_embed_dim)

                estimator = estimators[level]
                if args.flow_arch == 'flow_model':
                    z, log_jac_det = estimator(residual)
                else:
                    z, log_jac_det = estimator(residual, [pos_embed])

                logps = get_logp(dim, z, log_jac_det)
                logps = logps / dim
                logps1_list[level].append(logps.reshape(batch_size, height, width))

                logps_a = get_logp_a(dim, z, log_jac_det)
                logits = torch.stack([logps, logps_a], dim=-1)
                abnormal_score = torch.softmax(logits, dim=-1)[:, 1]
                logps2_list[level].append(abnormal_score.reshape(batch_size, height, width))

        synchronize_if_cuda(args.device)
        elapsed_time = time.time() - start_time
        inference_times.append([
            sample_index,
            image.shape[0],
            f'{elapsed_time:.5f}',
            f'{elapsed_time / image.shape[0]:.5f}',
        ])

    progress_bar.close()

    labels = np.concatenate(label_list)
    gt_masks = np.concatenate(gt_mask_list, axis=0)
    scores1 = convert_to_anomaly_scores(logps1_list, feature_levels=args.feature_levels, class_name=class_name, size=size)
    scores2 = aggregate_anomaly_scores(logps2_list, feature_levels=args.feature_levels, class_name=class_name, size=size)
    scores = (scores1 + scores2) / 2

    metrics = {
        'scores1': calculate_metrics(scores1, labels, gt_masks, pro=True, only_max_value=True),
        'scores2': calculate_metrics(scores2, labels, gt_masks, pro=True, only_max_value=True),
        'scores': calculate_metrics(scores, labels, gt_masks, pro=True, only_max_value=True),
        'labels': labels.astype(int),
        'inference_times': inference_times,
        'score_maps': {
            'logps': scores1,
            'bscores': scores2,
            'merged': scores,
        },
    }
    return metrics


def print_average_results(name, values):
    img_auc, img_ap, img_f1_score, pix_auc, pix_ap, pix_f1_score, pix_aupro = values
    print(f'({name}) Average Image AUC | AP | F1_Score: {img_auc:.3f} | {img_ap:.3f} | {img_f1_score:.3f}, '
          f'Average Pixel AUC | AP | F1_Score | AUPRO: {pix_auc:.3f} | {pix_ap:.3f} | {pix_f1_score:.3f} | {pix_aupro:.3f}')


def main(args):
    if args.setting not in SETTINGS:
        raise ValueError(f"Dataset setting must be in {SETTINGS.keys()}, but got {args.setting}.")

    checkpoint_path, checkpoint_dir = resolve_checkpoint_path(args)
    output_dir = args.output_dir or str(checkpoint_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f'Loading checkpoint: {checkpoint_path}')
    encoder, vq_ops, constraintor, estimators = build_model(args)
    load_checkpoint(checkpoint_path, vq_ops, constraintor, estimators, args.device)

    classes = SETTINGS[args.setting]
    test_ref_features = load_mc_reference_features(
        args.test_ref_feature_dir,
        classes['unseen'],
        args.device,
        args.num_ref_shot,
    )

    inference_time_file = os.path.join(output_dir, 'test_inference_time_measurements.csv')
    write_csv_header(inference_time_file, ['Class Name', 'Num Ref Shot', 'Sample Index', 'Batch Size', 'Time_s', 'Time Per Image_s'])

    score_map_dir = args.score_map_dir or os.path.join(output_dir, 'anomaly_maps', f'seed={args.seed}')
    s1_res, s2_res, s_res = [], [], []
    for class_name in classes['unseen']:
        test_dataset = build_test_dataset(args, class_name)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )
        metrics = evaluate_class(args, encoder, vq_ops, constraintor, estimators, test_loader, test_ref_features[class_name], class_name)
        append_csv_rows(inference_time_file, ([class_name, args.num_ref_shot] + row for row in metrics['inference_times']))

        img_auc, img_ap, img_f1_score, pix_auc, pix_ap, pix_f1_score, pix_aupro = metrics['scores']
        print("Class Name: {}, Image AUC | AP | F1_Score: {} | {} | {}, Pixel AUC | AP | F1_Score | AUPRO: {} | {} | {} | {}".format(
            class_name, img_auc, img_ap, img_f1_score, pix_auc, pix_ap, pix_f1_score, pix_aupro))

        if args.save_score_maps:
            map_names = ['merged'] if args.score_map_type != 'all' else ['logps', 'bscores', 'merged']
            if args.score_map_type in ('logps', 'bscores'):
                map_names = [args.score_map_type]
            for map_name in map_names:
                save_score_maps(args, score_map_dir, class_name, test_dataset, metrics['labels'], metrics['score_maps'][map_name], map_name)

        s1_res.append(metrics['scores1'])
        s2_res.append(metrics['scores2'])
        s_res.append(metrics['scores'])

    s1_res = np.array(s1_res)
    s2_res = np.array(s2_res)
    s_res = np.array(s_res)
    print_average_results('Logps', np.mean(s1_res, axis=0))
    print_average_results('BScores', np.mean(s2_res, axis=0))
    print_average_results('Merged', np.mean(s_res, axis=0))

    if args.save_score_maps:
        print(f'Anomaly score maps saved to: {score_map_dir}')
    print(f'Inference time measurements saved to: {inference_time_file}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', type=str, default='visa_to_mvtec')
    parser.add_argument('--test_dataset_dir', type=str, required=True)
    parser.add_argument('--test_ref_feature_dir', type=str, default='./ref_features/w50/mvtec_4shot')
    parser.add_argument('--checkpoint_dir', type=str, required=True,
                        help='Directory containing checkpoint, checkpoint file, or base checkpoints directory.')
    parser.add_argument('--checkpoint_name', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--backbone', type=str, default='wide_resnet50_2')
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--flow_arch', type=str, default='conditional_flow_model')
    parser.add_argument('--feature_levels', default=3, type=int)
    parser.add_argument('--coupling_layers', type=int, default=10)
    parser.add_argument('--clamp_alpha', type=float, default=1.9)
    parser.add_argument('--pos_embed_dim', type=int, default=256)
    parser.add_argument('--pos_beta', type=float, default=0.05)
    parser.add_argument('--margin_tau', type=float, default=0.1)
    parser.add_argument('--bgspp_lambda', type=float, default=1)

    parser.add_argument('--fdm_alpha', type=float, default=0.4)
    parser.add_argument('--num_embeddings', type=int, default=1536)
    parser.add_argument('--train_ref_shot', type=int, default=4)
    parser.add_argument('--num_ref_shot', type=int, default=4)

    parser.add_argument('--save_score_maps', action='store_true')
    parser.add_argument('--score_map_dir', type=str, default=None)
    parser.add_argument('--score_map_type', choices=('merged', 'logps', 'bscores', 'all'), default='merged')
    parser.add_argument('--normalize_score_maps', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    init_seeds(args.seed)
    main(args)
